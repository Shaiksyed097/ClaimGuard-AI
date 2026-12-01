# backend/services/verification.py
from backend.schemas import ExtractedClaimSchema, VerificationComparisonResult


class VerificationEngine:
    """Compares structured Pydantic outputs from two independent AI models (Phase 8 / Task 6)."""

    AMOUNT_TOLERANCE = 1.0  # Allow 1 INR/USD rounding tolerance

    def compare(
        self,
        primary: ExtractedClaimSchema,
        verifier: ExtractedClaimSchema,
    ) -> VerificationComparisonResult:
        disagreements: list[str] = []
        checks_passed = 0
        total_checks = 5

        # 1. Total Amount comparison
        if primary.total_amount is None and verifier.total_amount is None:
            checks_passed += 1
        elif primary.total_amount is not None and verifier.total_amount is not None:
            if abs(primary.total_amount - verifier.total_amount) <= self.AMOUNT_TOLERANCE:
                checks_passed += 1
            else:
                disagreements.append(
                    f"Total amount mismatch: Primary={primary.total_amount} vs Verifier={verifier.total_amount}"
                )
        else:
            disagreements.append(
                f"Total amount presence mismatch: Primary={primary.total_amount} vs Verifier={verifier.total_amount}"
            )

        # 2. Merchant Name comparison (case-insensitive substring/normalized match)
        m1 = (primary.merchant_name or "").strip().lower()
        m2 = (verifier.merchant_name or "").strip().lower()
        if m1 == m2 or (m1 and m2 and (m1 in m2 or m2 in m1)):
            checks_passed += 1
        else:
            disagreements.append(
                f"Merchant mismatch: Primary='{primary.merchant_name}' vs Verifier='{verifier.merchant_name}'"
            )

        # 3. Expense Date comparison
        if (primary.expense_date or "") == (verifier.expense_date or ""):
            checks_passed += 1
        else:
            disagreements.append(
                f"Date mismatch: Primary='{primary.expense_date}' vs Verifier='{verifier.expense_date}'"
            )

        # 4. Category comparison
        if primary.category == verifier.category:
            checks_passed += 1
        else:
            disagreements.append(
                f"Category mismatch: Primary='{primary.category}' vs Verifier='{verifier.category}'"
            )

        # 5. Recommendation & Security consensus
        if primary.ai_recommendation == verifier.ai_recommendation:
            checks_passed += 1
        else:
            disagreements.append(
                f"Decision mismatch: Primary='{primary.ai_recommendation}' vs Verifier='{verifier.ai_recommendation}'"
            )

        if primary.prompt_injection_detected or verifier.prompt_injection_detected:
            if primary.prompt_injection_detected != verifier.prompt_injection_detected:
                disagreements.append(
                    f"Prompt injection flag mismatch: Primary={primary.prompt_injection_detected} vs Verifier={verifier.prompt_injection_detected}"
                )

        agreement_score = round(checks_passed / total_checks, 2)
        agreed = len(disagreements) == 0
        requires_human_review = not agreed or agreement_score < 0.80

        return VerificationComparisonResult(
            agreed=agreed,
            agreement_score=agreement_score,
            disagreements=disagreements,
            requires_human_review=requires_human_review,
        )


verification_engine = VerificationEngine()