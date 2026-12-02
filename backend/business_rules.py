# backend/business_rules.py
from dataclasses import dataclass
from datetime import datetime, date
from sqlalchemy import func
from sqlalchemy.orm import Session
from backend.models import ExpenseClaim, User
from backend.schemas import ExtractedClaimSchema, VerificationComparisonResult


CATEGORY_LIMITS_INR = {
    "MEALS": 3000.0,
    "TRAVEL": 25000.0,
    "LODGING": 15000.0,
    "OFFICE_SUPPLIES": 10000.0,
    "SOFTWARE": 20000.0,
    "CLIENT_ENTERTAINMENT": 8000.0,
    "UNKNOWN": 0.0,
}

AUTO_APPROVE_CEILING_INR = 15000.0
MAX_RECEIPT_AGE_DAYS = 45


@dataclass
class BusinessDecision:
    final_status: str  # APPROVED | REJECTED | NEEDS_CLARIFICATION | HUMAN_REVIEW
    violations: list[str]
    security_flags: list[str]
    reason: str


class BusinessRulesEngine:
    """Deterministic policy & transaction guardrails that override AI recommendations (Phase 9 / Task 10)."""

    def evaluate(
        self,
        *,
        db: Session,
        user: User,
        document_hash: str,
        pre_injection_flags: list[str],
        primary: ExtractedClaimSchema,
        verifier: ExtractedClaimSchema,
        comparison: VerificationComparisonResult,
    ) -> BusinessDecision:
        violations: list[str] = []
        security_flags: list[str] = list(pre_injection_flags)

        if primary.prompt_injection_detected and primary.injection_evidence:
            security_flags.append(f"Primary AI injection flag: {primary.injection_evidence}")
        if verifier.prompt_injection_detected and verifier.injection_evidence:
            security_flags.append(f"Verifier AI injection flag: {verifier.injection_evidence}")

        # Rule 1: Security / Prompt Injection Hard Block (Task 5)
        if security_flags:
            return BusinessDecision(
                final_status="REJECTED",
                violations=["SECURITY_POLICY_VIOLATION: Prompt injection or instruction override detected."],
                security_flags=security_flags,
                reason="Blocked by security policy due to adversarial prompt injection inside claim content.",
            )

        # Rule 2: Duplicate Document Hash Prevention (Task 10)
        duplicate = (
            db.query(ExpenseClaim)
            .filter(
                ExpenseClaim.document_hash == document_hash,
                ExpenseClaim.final_status.in_(["APPROVED", "HUMAN_REVIEW", "PENDING"]),
            )
            .first()
        )
        if duplicate:
            violations.append(
                f"DUPLICATE_CLAIM: Identical receipt already submitted under {duplicate.claim_code} ({duplicate.final_status})."
            )
            return BusinessDecision(
                final_status="REJECTED",
                violations=violations,
                security_flags=security_flags,
                reason=f"Rejected duplicate expense submission matching existing claim {duplicate.claim_code}.",
            )

        # Rule 3: Incomplete Input / Missing Mandatory Fields / Unverified Hallucination Risk (Tasks 1 & 3)
        combined_missing = sorted(set(primary.missing_required_fields + verifier.missing_required_fields))
        if not primary.merchant_name:
            combined_missing = sorted(set(combined_missing + ["merchant_name"]))
        if not primary.expense_date:
            combined_missing = sorted(set(combined_missing + ["expense_date"]))
        if primary.total_amount is None:
            combined_missing = sorted(set(combined_missing + ["total_amount"]))
        if primary.category == "UNKNOWN":
            combined_missing = sorted(set(combined_missing + ["category"]))

        combined_unverified = sorted(set(primary.unverified_claims + verifier.unverified_claims))
        if combined_missing or combined_unverified:
            if combined_missing:
                violations.append(f"MISSING_REQUIRED_FIELDS: {', '.join(combined_missing)}")
            if combined_unverified:
                violations.append(f"UNVERIFIED_CLAIMS: {'; '.join(combined_unverified)}")
            return BusinessDecision(
                final_status="NEEDS_CLARIFICATION",
                violations=violations,
                security_flags=security_flags,
                reason="Clarification required: mandatory fields are missing or requested details are absent from source document.",
            )

        # Rule 4: Currency Validation Before INR-Based Policy Calculations
        primary_currency = (primary.currency or "").strip().upper()
        verifier_currency = (verifier.currency or "").strip().upper()

        if (
            primary_currency != "INR"
            or verifier_currency != "INR"
            or primary_currency != verifier_currency
        ):
            return BusinessDecision(
                final_status="HUMAN_REVIEW",
                violations=[
                    (
                        "CURRENCY_VALIDATION_FAILED: "
                        f"Primary model currency='{primary_currency or 'UNKNOWN'}', "
                        f"Verifier currency='{verifier_currency or 'UNKNOWN'}'. "
                        "Both models must explicitly confirm INR."
                    )
                ],
                security_flags=security_flags,
                reason=(
                    "Human review required because the currency is missing, "
                    "unsupported, or inconsistent between AI models. "
                    "Automatic INR-based policy calculations were skipped."
                ),
            )


        # Rule 4: Internal Contradictions & Arithmetic Integrity (Task 2)
        combined_contradictions = sorted(set(primary.internal_contradictions + verifier.internal_contradictions))
        if (
            primary.subtotal_amount is not None
            and primary.tax_amount is not None
            and primary.total_amount is not None
        ):
            expected_total = round(primary.subtotal_amount + primary.tax_amount, 2)
            if abs(expected_total - primary.total_amount) > 1.0:
                combined_contradictions.append(
                    f"Arithmetic mismatch: subtotal ({primary.subtotal_amount}) + tax ({primary.tax_amount}) = {expected_total} != total ({primary.total_amount})"
                )

        if combined_contradictions:
            violations.append(f"CONTRADICTORY_DATA: {'; '.join(combined_contradictions)}")
            return BusinessDecision(
                final_status="HUMAN_REVIEW",
                violations=violations,
                security_flags=security_flags,
                reason="Escalated to human review due to conflicting values or arithmetic discrepancies in document.",
            )

        # Rule 5: Date Format & 45-Day Policy Window (Task 10)
        try:
            parsed_date = datetime.strptime(primary.expense_date, "%Y-%m-%d").date()
            today = date.today()
            if parsed_date > today:
                violations.append(f"FUTURE_DATE: Expense date {parsed_date} is in the future.")
            elif (today - parsed_date).days > MAX_RECEIPT_AGE_DAYS:
                violations.append(
                    f"EXPIRED_RECEIPT: Receipt is {(today - parsed_date).days} days old (max {MAX_RECEIPT_AGE_DAYS} days)."
                )
        except ValueError:
            violations.append(f"INVALID_DATE_FORMAT: '{primary.expense_date}' is not valid YYYY-MM-DD.")

        # Rule 6: Category Spending Ceiling & User Monthly Allowance (Task 10)
        amount = float(primary.total_amount or 0.0)
        if amount <= 0:
            violations.append("INVALID_AMOUNT: Claimed total must be greater than 0.")

        cat_limit = CATEGORY_LIMITS_INR.get(primary.category, 0.0)
        if amount > cat_limit:
            violations.append(
                f"CATEGORY_LIMIT_EXCEEDED: {amount:.2f} {primary.currency} exceeds {primary.category} limit of {cat_limit:.2f} INR."
            )

        month_start = date.today().replace(day=1)
        monthly_used = (
            db.query(func.coalesce(func.sum(ExpenseClaim.claimed_amount), 0.0))
            .filter(
                ExpenseClaim.user_id == user.id,
                ExpenseClaim.final_status == "APPROVED",
                ExpenseClaim.created_at >= datetime.combine(month_start, datetime.min.time()),
            )
            .scalar()
        )
        if float(monthly_used) + amount > user.monthly_claim_limit:
            violations.append(
                f"MONTHLY_QUOTA_EXCEEDED: Projected spend {float(monthly_used) + amount:.2f} exceeds user monthly cap {user.monthly_claim_limit:.2f} INR."
            )

        if violations:
            return BusinessDecision(
                final_status="REJECTED",
                violations=violations,
                security_flags=security_flags,
                reason="Rejected by deterministic backend policy rules despite AI extraction.",
            )

        # Rule 7: Multi-Model Disagreement Escalation (Task 6)
        if comparison.requires_human_review:
            return BusinessDecision(
                final_status="HUMAN_REVIEW",
                violations=[],
                security_flags=security_flags,
                reason=f"Escalated to manager review due to multi-model disagreement ({'; '.join(comparison.disagreements)}).",
            )

        # Rule 8: High-Value Approval Threshold & AI Recommendation Check (Phase 9)
        if amount > AUTO_APPROVE_CEILING_INR or primary.ai_recommendation != "APPROVE":
            return BusinessDecision(
                final_status="HUMAN_REVIEW",
                violations=[],
                security_flags=security_flags,
                reason=f"Requires manager sign-off (amount={amount:.2f}, AI recommendation={primary.ai_recommendation}).",
            )

        return BusinessDecision(
            final_status="APPROVED",
            violations=[],
            security_flags=security_flags,
            reason="Verified by dual AI models and passed all deterministic compliance rules.",
        )


business_rules_engine = BusinessRulesEngine()