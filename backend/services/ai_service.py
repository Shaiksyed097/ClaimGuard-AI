# backend/services/ai_service.py
import hashlib
import json
import re
from typing import Tuple, List, Dict, Any
from pydantic import ValidationError
from sqlalchemy.orm import Session

from backend.config import settings
from backend.schemas import ExtractedClaimSchema, PartialClaimSchema
from backend.services.ai_gateway import ai_gateway, AIProviderError, GatewayResponse
from backend.services.cost_manager import cost_manager
from prompts.expense_extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    build_extraction_user_prompt,
    PARTIAL_EXTRACTION_SYSTEM_PROMPT,
    build_partial_extraction_user_prompt,
)

from prompts.verification import (
    VERIFIER_SYSTEM_PROMPT,
    build_verifier_user_prompt,
    PARTIAL_VERIFIER_SYSTEM_PROMPT,
    build_partial_verifier_user_prompt,
)

POLICY_SUMMARY = """
1. Eligible categories: TRAVEL, MEALS, LODGING, OFFICE_SUPPLIES, SOFTWARE, CLIENT_ENTERTAINMENT.
2. Receipts must contain merchant_name, expense_date (YYYY-MM-DD), total_amount, and category.
3. Alcohol, personal entertainment, or unitemized luxury gifts are non-compliant.
4. Single-claim auto-approval ceiling is 15,000 INR; higher claims require manager review.
5. Claims older than 45 days are policy violations.
""".strip()



class StructuredOutputFailure(Exception):
    """Raised when an LLM fails schema validation across all bounded retries."""

    def __init__(self, message: str, traces=None):
        super().__init__(message)
        self.traces = traces or []


class AIService:
    def __init__(self):
        # Simple deterministic in-memory cache keyed by SHA-256(stage + provider + model + text)
        self._response_cache: Dict[
    str,
    Tuple[ExtractedClaimSchema | PartialClaimSchema, str, str]
] = {}

    @staticmethod
    def _strip_markdown_fences(raw_text: str) -> str:
        cleaned = raw_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    def run_validated_stage(
        self,
        *,
        db: Session,
        user_id: int,
        claim_id: int | None,
        stage: str,  # "EXTRACTION" or "VERIFICATION"
        clean_text: str,
        primary_provider: str,
        primary_model: str,
        fallback_chain: List[Tuple[str, str]],
        simulate_malformed_json: bool = False,
    ) -> Tuple[ExtractedClaimSchema, str, str, List[Dict[str, Any]]]:
        """
        Executes LLM call with:
        1) Response caching (FinOps optimization)
        2) Bounded schema-validation retries (Phase 6 / Task 4)
        3) Automatic provider fallback chain on outage/timeout/auth failure (Phase 4 / Task 7)
        """
        trace_events: List[Dict[str, Any]] = []
        cache_key = hashlib.sha256(f"{stage}:{primary_provider}:{primary_model}:{clean_text}".encode()).hexdigest()

        if not simulate_malformed_json and cache_key in self._response_cache:
            cached, cached_provider, cached_model = self._response_cache[cache_key]
            cost_manager.record_usage(
                db,
                claim_id=claim_id,
                user_id=user_id,
                provider=cached_provider,
                model_name=cached_model,
                stage=stage,
                input_tokens=0,
                output_tokens=0,
                cache_hit=True,
            )
            trace_events.append(
                {
                    "stage": stage,
                    "provider": cached_provider,
                    "model": cached_model,
                    "status": "CACHE_HIT",
                    "details": {"message": "Returned cached validated schema; $0.00 cost."},
                }
            )
            return cached, cached_provider, cached_model, trace_events

        schema_json = json.dumps(ExtractedClaimSchema.model_json_schema(), indent=2)
        if stage == "EXTRACTION":
            sys_prompt = EXTRACTION_SYSTEM_PROMPT
            base_user_prompt = build_extraction_user_prompt(clean_text, POLICY_SUMMARY, schema_json)
        else:
            sys_prompt = VERIFIER_SYSTEM_PROMPT
            base_user_prompt = build_verifier_user_prompt(clean_text, POLICY_SUMMARY, schema_json)

        candidates = [(primary_provider, primary_model)] + fallback_chain

        for idx, (provider, model_name) in enumerate(candidates):
            current_prompt = base_user_prompt

            for attempt in range(1, settings.MAX_SCHEMA_RETRIES + 2):
                try:
                    if simulate_malformed_json and attempt == 1:
                        # Controlled Task 4 simulation: force malformed JSON on first attempt
                        gw_resp = GatewayResponse(
                            provider=provider,
                            model_name=model_name,
                            raw_text='{"merchant_name": "Demo Cafe", "total_amount": "NOT_A_NUMBER"',
                            input_tokens=120,
                            output_tokens=25,
                            latency_ms=15,
                        )
                    else:
                        gw_resp = ai_gateway.generate_json(
                            provider=provider,
                            model_name=model_name,
                            system_prompt=sys_prompt,
                            user_prompt=current_prompt,
                            temperature=0.1,
                            max_tokens=1400,
                        )

                    cost_manager.record_usage(
                        db,
                        claim_id=claim_id,
                        user_id=user_id,
                        provider=gw_resp.provider,
                        model_name=gw_resp.model_name,
                        stage=stage,
                        input_tokens=gw_resp.input_tokens,
                        output_tokens=gw_resp.output_tokens,
                        cache_hit=False,
                    )

                    cleaned_json = self._strip_markdown_fences(gw_resp.raw_text)
                    parsed_dict = json.loads(cleaned_json)
                    validated = ExtractedClaimSchema.model_validate(parsed_dict)

                    self._response_cache[cache_key] = (validated, gw_resp.provider, gw_resp.model_name)
                    trace_events.append(
                        {
                            "stage": stage,
                            "provider": gw_resp.provider,
                            "model": gw_resp.model_name,
                            "status": "SUCCESS",
                            "latency_ms": gw_resp.latency_ms,
                            "details": {
                                "attempt": attempt,
                                "input_tokens": gw_resp.input_tokens,
                                "output_tokens": gw_resp.output_tokens,
                            },
                        }
                    )
                    return validated, gw_resp.provider, gw_resp.model_name, trace_events

                except (json.JSONDecodeError, ValidationError) as val_err:
                    trace_events.append(
                        {
                            "stage": stage,
                            "provider": provider,
                            "model": model_name,
                            "status": "RETRY",
                            "details": {
                                "attempt": attempt,
                                "reason": f"Schema/JSON validation failed: {str(val_err)[:240]}",
                            },
                        }
                    )
                    if attempt <= settings.MAX_SCHEMA_RETRIES:
                        current_prompt = (
                            f"{base_user_prompt}\n\n"
                            f"PREVIOUS OUTPUT FAILED STRICT SCHEMA VALIDATION WITH ERROR:\n{str(val_err)}\n"
                            f"Fix the JSON structure and field types. Return ONLY valid JSON."
                        )
                        # Turn off simulation on retry if live API key exists, or keep failing if testing exhaustion
                        if simulate_malformed_json and not ai_gateway.available_providers():
                            continue
                        simulate_malformed_json = False
                    else:
                        break  # Exhausted retries on this provider; fall back to next provider

                except AIProviderError as prov_err:
                    trace_events.append(
                        {
                            "stage": stage,
                            "provider": provider,
                            "model": model_name,
                            "status": "FALLBACK" if idx < len(candidates) - 1 else "ERROR",
                            "details": {"error": str(prov_err)},
                        }
                    )
                    break  # Move immediately to next provider in fallback_chain

        raise StructuredOutputFailure(
            f"Stage '{stage}' failed after exhausting all schema retries and fallback providers.",
            traces=trace_events,
        )



    def run_validated_partial_stage(
        self,
        *,
        db: Session,
        user_id: int,
        claim_id: int | None,
        stage: str,
        clean_text: str,
        primary_provider: str,
        primary_model: str,
        fallback_chain: List[Tuple[str, str]],
    ) -> Tuple[PartialClaimSchema, str, str, List[Dict[str, Any]]]:

        if stage not in ("EXTRACTION", "VERIFICATION"):
            raise ValueError("Invalid partial processing stage.")

        trace_events: List[Dict[str, Any]] = []

        cache_key = hashlib.sha256(
            f"PARTIAL:{stage}:{primary_provider}:{primary_model}:{clean_text}".encode()
        ).hexdigest()

        if cache_key in self._response_cache:
            cached, cached_provider, cached_model = self._response_cache[cache_key]
            cost_manager.record_usage(
                db,
                claim_id=claim_id,
                user_id=user_id,
                provider=cached_provider,
                model_name=cached_model,
                stage=f"{stage}_CHUNK",
                input_tokens=0,
                output_tokens=0,
                cache_hit=True,
            )

            trace_events.append({
                "stage": f"{stage}_CHUNK",
                "provider": cached_provider,
                "model": cached_model,
                "status": "CACHE_HIT",
                "details": {"message": "Cached partial result."},
            })

            return cached, cached_provider, cached_model, trace_events

        schema_json = json.dumps(
            PartialClaimSchema.model_json_schema(),
            indent=2,
        )

        if stage == "EXTRACTION":
            system_prompt = PARTIAL_EXTRACTION_SYSTEM_PROMPT
            user_prompt = build_partial_extraction_user_prompt(
                clean_text, POLICY_SUMMARY, schema_json
            )
        else:
            system_prompt = PARTIAL_VERIFIER_SYSTEM_PROMPT
            user_prompt = build_partial_verifier_user_prompt(
                clean_text, POLICY_SUMMARY, schema_json
            )

        candidates = [(primary_provider, primary_model)] + fallback_chain

        for idx, (provider, model_name) in enumerate(candidates):
            current_prompt = user_prompt

            for attempt in range(1, settings.MAX_SCHEMA_RETRIES + 2):
                try:
                    response = ai_gateway.generate_json(
                        provider=provider,
                        model_name=model_name,
                        system_prompt=system_prompt,
                        user_prompt=current_prompt,
                        temperature=0.1,
                        max_tokens=1400,
                    )

                    cost_manager.record_usage(
                        db,
                        claim_id=claim_id,
                        user_id=user_id,
                        provider=response.provider,
                        model_name=response.model_name,
                        stage=f"{stage}_CHUNK",
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        cache_hit=False,
                    )

                    cleaned_json = self._strip_markdown_fences(
                        response.raw_text
                    )

                    parsed_dict = json.loads(cleaned_json)

                    validated = PartialClaimSchema.model_validate(
                        parsed_dict
                    )
                    self._response_cache[cache_key] = (
                        validated,
                        response.provider,
                        response.model_name,
                    )

                    trace_events.append({
                        "stage": f"{stage}_CHUNK",
                        "provider": response.provider,
                        "model": response.model_name,
                        "status": "SUCCESS",
                        "latency_ms": response.latency_ms,
                        "details": {
                            "attempt": attempt,
                            "input_tokens": response.input_tokens,
                            "output_tokens": response.output_tokens,
                        },
                    })

                    return (
                        validated,
                        response.provider,
                        response.model_name,
                        trace_events,
                    )

                except (json.JSONDecodeError, ValidationError) as error:
                    trace_events.append({
                        "stage": f"{stage}_CHUNK",
                        "provider": provider,
                        "model": model_name,
                        "status": "RETRY",
                        "details": {
                            "attempt": attempt,
                            "reason": str(error)[:240],
                        },
                    })

                    if attempt <= settings.MAX_SCHEMA_RETRIES:
                        current_prompt = (
                            f"{user_prompt}\n\n"
                            f"PREVIOUS OUTPUT FAILED VALIDATION:\n"
                            f"{str(error)[:1000]}\n"
                            "Correct the JSON and return only valid JSON."
                        )
                    else:
                        break

                except AIProviderError as error:
                    trace_events.append({
                        "stage": f"{stage}_CHUNK",
                        "provider": provider,
                        "model": model_name,
                        "status": (
                            "FALLBACK"
                            if idx < len(candidates) - 1
                            else "ERROR"
                        ),
                        "details": {"error": str(error)},
                    })
                    break

        raise StructuredOutputFailure(
            f"Partial stage '{stage}' failed after all retries and fallbacks.",
            traces=trace_events,
        )

ai_service = AIService()
