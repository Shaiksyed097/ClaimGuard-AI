
# backend/routers/claims.py

import uuid
from typing import List

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session

from backend.audit import log_audit_event
from backend.auth import get_current_user, require_roles
from backend.business_rules import business_rules_engine
from backend.chunk_orchestrator import chunk_orchestrator
from backend.database import get_db
from backend.models import AuditLog, ExpenseClaim, User
from backend.schemas import ClaimResponse, ClaimSubmitRequest, ManagerDecisionRequest
from backend.services.ai_service import ai_service, StructuredOutputFailure
from backend.services.cost_manager import cost_manager, BudgetExceededError
from backend.services.document_processor import document_processor
from backend.services.model_router import model_router
from backend.services.verification import verification_engine



router = APIRouter(prefix="/api/claims", tags=["Claims Pipeline"])


def _serialize_claim(claim: ExpenseClaim, db: Session) -> ClaimResponse:
    logs = (
        db.query(AuditLog)
        .filter(AuditLog.claim_id == claim.id)
        .order_by(AuditLog.id.asc())
        .all()
    )

    trace = [
        {
            "stage": log.stage,
            "provider": log.provider,
            "model": log.model_name,
            "status": log.status,
            "latency_ms": log.latency_ms,
            "details": log.details,
        }
        for log in logs
    ]

    return ClaimResponse(
        id=claim.id,
        claim_code=claim.claim_code,
        final_status=claim.final_status,
        ai_recommendation=claim.ai_recommendation,
        ai_confidence=claim.ai_confidence,
        agreement_score=claim.agreement_score,
        merchant_name=claim.merchant_name,
        expense_date=claim.expense_date,
        category=claim.category,
        currency=claim.currency,
        claimed_amount=claim.claimed_amount,
        primary_model=claim.primary_model,
        verifier_model=claim.verifier_model,
        disagreement_notes=claim.disagreement_notes or [],
        rule_violations=claim.rule_violations or [],
        security_flags=claim.security_flags or [],
        decision_reason=claim.decision_reason,
        workflow_trace=trace,
    )


def _execute_claim_pipeline(
    *,
    db: Session,
    current_user: User,
    raw_text: str,
    source_filename: str | None = None,
    force_provider: str | None = None,
    simulate_malformed_json: bool = False,
) -> ClaimResponse:

    claim_code = f"CLM-{uuid.uuid4().hex[:8].upper()}"

    # STEP 1: PREPROCESS DOCUMENT
    processed = document_processor.process(raw_text)

    # STEP 2: CREATE CLAIM
    claim = ExpenseClaim(
        claim_code=claim_code,
        user_id=current_user.id,
        raw_input_text=raw_text,
        document_hash=processed.document_hash,
        source_filename=source_filename,
        final_status="PROCESSING",
    )

    db.add(claim)
    db.commit()
    db.refresh(claim)

    # STEP 3: SAVE PREPROCESS AUDIT LOG
    audit_record = log_audit_event(
        db,
        claim_id=claim.id,
        user_id=current_user.id,
        stage="PREPROCESS",
        status="FLAGGED" if processed.injection_flags else "SUCCESS",
        details={
            "estimated_tokens": processed.estimated_tokens,
            "was_chunked": processed.was_chunked,
            "chunk_count": processed.chunk_count,
            "injection_flags": processed.injection_flags,
        },
    )


    # STEP 4: GET CURRENT SPENDING
    spend_summary = cost_manager.get_spend_summary(
        db,
        user_id=current_user.id,
    )

    # STEP 5: SELECT AI MODELS
    routing = model_router.select_models(
        estimated_tokens=processed.estimated_tokens,
        remaining_budget_usd=min(
            spend_summary["daily_remaining_usd"],
            spend_summary["user_remaining_usd"],
        ),
        forced_primary=force_provider,
    )

    log_audit_event(
        db,
        claim_id=claim.id,
        user_id=current_user.id,
        stage="MODEL_ROUTER",
        provider=routing.primary_provider,
        model_name=routing.primary_model,
        status="SUCCESS",
        details={
            "rationale": routing.rationale,
            "verifier": (
                f"{routing.verifier_provider}:"
                f"{routing.verifier_model}"
            ),
            "fallbacks": [
                f"{provider}:{model}"
                for provider, model in routing.fallback_chain
            ],
        },
    )

    # STEP 6: CHECK COMPLETE PIPELINE BUDGET
    try:
        # Include primary, verifier, and fallback models.
        # Remove duplicate model names.
        budget_model_names = list(dict.fromkeys(
            [
                routing.primary_model,
                routing.verifier_model,
            ]
            + [
                model
                for _, model in routing.fallback_chain
            ]
        ))

        # Estimate average input tokens per chunk.
        estimated_tokens_per_chunk = max(
            1,
            (
                processed.estimated_tokens
                + processed.chunk_count - 1
            ) // processed.chunk_count,
        )

        spend_summary = cost_manager.check_pipeline_budget(
            db,
            user_id=current_user.id,
            model_names=budget_model_names,
            estimated_input_tokens=estimated_tokens_per_chunk,
            chunk_count=processed.chunk_count,
            stages=2,
            max_output_tokens=1400,
        )

        log_audit_event(
            db,
            claim_id=claim.id,
            user_id=current_user.id,
            stage="BUDGET_GUARD",
            status="SUCCESS",
            details={
                "estimated_pipeline_cost_usd": (
                    spend_summary["projected_pipeline_cost_usd"]
                ),
                "estimated_pipeline_calls": (
                    spend_summary["estimated_pipeline_calls"]
                ),
                "estimated_chunks": processed.chunk_count,
                "estimated_stages": 2,
                "models_considered": budget_model_names,
            },
        )

    except BudgetExceededError as budget_err:
        claim.final_status = "REJECTED"
        claim.decision_reason = str(budget_err)
        claim.rule_violations = ["AI_BUDGET_EXCEEDED"]

        db.commit()

        log_audit_event(
            db,
            claim_id=claim.id,
            user_id=current_user.id,
            stage="BUDGET_GUARD",
            status="BLOCKED",
            details={
                "error": str(budget_err),
            },
        )

        return _serialize_claim(claim, db)


    # STEP 7: PRIMARY AI EXTRACTION

    def save_ai_traces(traces, chunk_index=None):
        for tr in traces:
            details = tr.get("details") or {}

            if not isinstance(details, dict):
                details = {"message": str(details)}

            if chunk_index is not None:
                details["chunk_index"] = chunk_index
                details["total_chunks"] = processed.chunk_count

            log_audit_event(
                db,
                claim_id=claim.id,
                user_id=current_user.id,
                stage=tr.get("stage", "AI_PROCESSING"),
                provider=tr.get("provider"),
                model_name=tr.get("model"),
                status=tr.get("status", "UNKNOWN"),
                latency_ms=tr.get("latency_ms"),
                details=details,
            )

    try:
        primary_provider_models = set()

        if processed.chunk_count == 1:
            # Preserve the existing single-chunk evaluation path.
            (
                primary_schema,
                used_prim_prov,
                used_prim_model,
                prim_traces,
            ) = ai_service.run_validated_stage(
                db=db,
                user_id=current_user.id,
                claim_id=claim.id,
                stage="EXTRACTION",
                clean_text=processed.clean_text,
                primary_provider=routing.primary_provider,
                primary_model=routing.primary_model,
                fallback_chain=routing.fallback_chain,
                simulate_malformed_json=simulate_malformed_json,
            )

            primary_provider_models.add(
                (used_prim_prov, used_prim_model)
            )

            save_ai_traces(prim_traces)

        else:
            # Process every receipt chunk independently.
            primary_partial_results = []

            for chunk_index, chunk_text in enumerate(
                processed.chunks,
                start=1,
            ):
                (
                    partial_result,
                    actual_provider,
                    actual_model,
                    chunk_traces,
                ) = ai_service.run_validated_partial_stage(
                    db=db,
                    user_id=current_user.id,
                    claim_id=claim.id,
                    stage="EXTRACTION",
                    clean_text=chunk_text,
                    primary_provider=routing.primary_provider,
                    primary_model=routing.primary_model,
                    fallback_chain=routing.fallback_chain,
                )

                primary_partial_results.append(partial_result)

                primary_provider_models.add(
                    (actual_provider, actual_model)
                )

                save_ai_traces(
                    chunk_traces,
                    chunk_index=chunk_index,
                )

            # Merge all validated chunk results.
            primary_schema = chunk_orchestrator.merge_chunks(
                primary_partial_results
            )

            used_prim_prov = ", ".join(
                sorted({provider for provider, _ in primary_provider_models})
            )

            used_prim_model = ", ".join(
                sorted({model for _, model in primary_provider_models})
            )

        primary_provider_set = {
            provider for provider, _ in primary_provider_models
        }

    except StructuredOutputFailure as fail_err:
        save_ai_traces(getattr(fail_err, "traces", []))

        claim.final_status = "FAILED_VALIDATION"
        claim.decision_reason = str(fail_err)
        db.commit()

        log_audit_event(
            db,
            claim_id=claim.id,
            user_id=current_user.id,
            stage="EXTRACTION",
            status="ERROR",
            details={"error": str(fail_err)},
        )

        return _serialize_claim(claim, db)

    # STEP 8: SELECT AN INDEPENDENT VERIFIER

    effective_verifier_prov = routing.verifier_provider
    effective_verifier_model = routing.verifier_model

    # The verifier must not be a provider used for primary extraction.
    if effective_verifier_prov in primary_provider_set:
        alternative_verifiers = [
            (provider, model)
            for provider, model in routing.fallback_chain
            if provider not in primary_provider_set
        ]

        if alternative_verifiers:
            (
                effective_verifier_prov,
                effective_verifier_model,
            ) = alternative_verifiers[0]

    # Never claim independent verification using the same provider.
    if effective_verifier_prov in primary_provider_set:
        claim.final_status = "HUMAN_REVIEW"
        claim.decision_reason = (
            "No independent AI verifier is available. "
            "Escalated to human review."
        )

        db.commit()

        log_audit_event(
            db,
            claim_id=claim.id,
            user_id=current_user.id,
            stage="VERIFICATION",
            status="BLOCKED",
            details={
                "reason": "No independent verifier provider available.",
                "primary_providers": sorted(primary_provider_set),
            },
        )

        return _serialize_claim(claim, db)

    verifier_fallbacks = [
        (provider, model)
        for provider, model in routing.fallback_chain
        if provider not in primary_provider_set
        and provider != effective_verifier_prov
    ]

    # STEP 8: INDEPENDENT VERIFICATION

    try:
        verifier_provider_models = set()

        if processed.chunk_count == 1:
            # Preserve the existing single-chunk verification path.
            (
                verifier_schema,
                used_ver_prov,
                used_ver_model,
                ver_traces,
            ) = ai_service.run_validated_stage(
                db=db,
                user_id=current_user.id,
                claim_id=claim.id,
                stage="VERIFICATION",
                clean_text=processed.clean_text,
                primary_provider=effective_verifier_prov,
                primary_model=effective_verifier_model,
                fallback_chain=verifier_fallbacks,
                simulate_malformed_json=False,
            )

            verifier_provider_models.add(
                (used_ver_prov, used_ver_model)
            )

            save_ai_traces(ver_traces)

        else:
            # Verify each original chunk independently.
            # The verifier does not receive primary model answers.
            verifier_partial_results = []

            for chunk_index, chunk_text in enumerate(
                processed.chunks,
                start=1,
            ):
                (
                    partial_result,
                    actual_provider,
                    actual_model,
                    chunk_traces,
                ) = ai_service.run_validated_partial_stage(
                    db=db,
                    user_id=current_user.id,
                    claim_id=claim.id,
                    stage="VERIFICATION",
                    clean_text=chunk_text,
                    primary_provider=effective_verifier_prov,
                    primary_model=effective_verifier_model,
                    fallback_chain=verifier_fallbacks,
                )

                verifier_partial_results.append(partial_result)

                verifier_provider_models.add(
                    (actual_provider, actual_model)
                )

                save_ai_traces(
                    chunk_traces,
                    chunk_index=chunk_index,
                )

            # Merge independent verifier results.
            verifier_schema = chunk_orchestrator.merge_chunks(
                verifier_partial_results
            )

            used_ver_prov = ", ".join(
                sorted({provider for provider, _ in verifier_provider_models})
            )

            used_ver_model = ", ".join(
                sorted({model for _, model in verifier_provider_models})
            )

    except StructuredOutputFailure as ver_err:
        save_ai_traces(getattr(ver_err, "traces", []))

        claim.final_status = "HUMAN_REVIEW"
        claim.decision_reason = (
            f"Independent verifier unavailable ({ver_err}); "
            "escalated to human review."
        )

        db.commit()

        return _serialize_claim(claim, db)

    # FINAL SAFETY CHECK: VERIFY ACTUAL PROVIDER INDEPENDENCE
    actual_verifier_providers = {
        provider for provider, _ in verifier_provider_models
    }

    overlapping_providers = (
        actual_verifier_providers & primary_provider_set
    )

    if overlapping_providers:
        claim.final_status = "HUMAN_REVIEW"
        claim.decision_reason = (
            "Independent verification could not be guaranteed because "
            "the verifier used a provider already used for primary extraction. "
            "Escalated to human review."
        )

        db.commit()

        log_audit_event(
            db,
            claim_id=claim.id,
            user_id=current_user.id,
            stage="VERIFICATION",
            status="BLOCKED",
            details={
                "reason": "Verifier provider overlaps with primary extraction providers.",
                "primary_providers": sorted(primary_provider_set),
                "verifier_providers": sorted(actual_verifier_providers),
                "overlapping_providers": sorted(overlapping_providers),
            },
        )

        return _serialize_claim(claim, db)

    # STEP 9: CROSS-MODEL COMPARISON
    comparison = verification_engine.compare(
        primary_schema,
        verifier_schema,
    )

    log_audit_event(
        db,
        claim_id=claim.id,
        user_id=current_user.id,
        stage="CROSS_MODEL_CHECK",
        provider=f"{used_prim_prov} vs {used_ver_prov}",
        model_name=f"{used_prim_model} | {used_ver_model}",
        status="AGREED" if comparison.agreed else "DISAGREEMENT",
        details={
            "agreement_score": comparison.agreement_score,
            "disagreements": comparison.disagreements,
        },
    )

    # STEP 10: BUSINESS RULES EVALUATION
    decision = business_rules_engine.evaluate(
        db=db,
        user=current_user,
        document_hash=processed.document_hash,
        pre_injection_flags=processed.injection_flags,
        primary=primary_schema,
        verifier=verifier_schema,
        comparison=comparison,
    )

    # STEP 11: UPDATE CLAIM DETAILS
    claim.merchant_name = primary_schema.merchant_name
    claim.expense_date = primary_schema.expense_date
    claim.category = primary_schema.category
    claim.currency = primary_schema.currency
    claim.claimed_amount = primary_schema.total_amount
    claim.tax_amount = primary_schema.tax_amount
    claim.invoice_number = primary_schema.invoice_number

    claim.primary_model = f"{used_prim_prov}:{used_prim_model}"
    claim.verifier_model = f"{used_ver_prov}:{used_ver_model}"

    claim.primary_extraction_json = primary_schema.model_dump()
    claim.verifier_extraction_json = verifier_schema.model_dump()

    claim.ai_recommendation = primary_schema.ai_recommendation
    claim.ai_confidence = primary_schema.confidence_score
    claim.agreement_score = comparison.agreement_score

    claim.disagreement_notes = comparison.disagreements
    claim.rule_violations = decision.violations
    claim.security_flags = decision.security_flags

    claim.final_status = decision.final_status
    claim.decision_reason = decision.reason

    db.commit()
    db.refresh(claim)

    # STEP 12: FINAL DECISION AUDIT
    log_audit_event(
        db,
        claim_id=claim.id,
        user_id=current_user.id,
        stage="FINAL_DECISION",
        status=decision.final_status,
        details={
            "ai_recommendation": primary_schema.ai_recommendation,
            "final_status": decision.final_status,
            "violations": decision.violations,
            "reason": decision.reason,
        },
    )

    return _serialize_claim(claim, db)


# TEXT CLAIM SUBMISSION
@router.post("/submit", response_model=ClaimResponse)
def submit_text_claim(
    payload: ClaimSubmitRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return _execute_claim_pipeline(
        db=db,
        current_user=current_user,
        raw_text=payload.claim_text,
        source_filename=payload.source_filename or "manual_entry.txt",
        force_provider=payload.force_provider,
        simulate_malformed_json=payload.simulate_malformed_json,
    )


# PDF CLAIM SUBMISSION
@router.post("/upload-pdf", response_model=ClaimResponse)
async def submit_pdf_claim(
    file: UploadFile = File(...),
    force_provider: str | None = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted on this endpoint.",
        )

    raw_bytes = await file.read()
    extracted_text = document_processor.extract_text_from_pdf(raw_bytes)

    if not extracted_text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract readable text from uploaded PDF.",
        )

    return _execute_claim_pipeline(
        db=db,
        current_user=current_user,
        raw_text=extracted_text,
        source_filename=file.filename,
        force_provider=force_provider,
    )


# LIST CLAIMS
@router.get("/", response_model=List[ClaimResponse])
def list_claims(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(ExpenseClaim).order_by(ExpenseClaim.id.desc())

    if current_user.role == "employee":
        query = query.filter(ExpenseClaim.user_id == current_user.id)

    claims = query.limit(100).all()

    return [_serialize_claim(c, db) for c in claims]


# MANAGER REVIEW
@router.post("/{claim_id}/review", response_model=ClaimResponse)
def manager_review_claim(
    claim_id: int,
    decision: ManagerDecisionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("manager", "admin")),
):
    claim = (
        db.query(ExpenseClaim)
        .filter(ExpenseClaim.id == claim_id)
        .first()
    )

    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")

    claim.final_status = decision.action
    claim.reviewed_by = current_user.id
    claim.decision_reason = (
        f"Human decision ({current_user.username}): {decision.comment}"
    )

    db.commit()
    db.refresh(claim)

    log_audit_event(
        db,
        claim_id=claim.id,
        user_id=current_user.id,
        stage="HUMAN_OVERRIDE",
        status=decision.action,
        details={
            "reviewer": current_user.username,
            "comment": decision.comment,
        },
    )

    return _serialize_claim(claim, db)
