
# backend/services/cost_manager.py

from datetime import datetime, timezone

import tiktoken
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config import settings, MODEL_PRICING_PER_1M
from backend.models import TokenUsageLog


class BudgetExceededError(Exception):
    """Raised when a user or system daily AI spend cap would be exceeded."""


class CostManager:

    def __init__(self):
        try:
            self._encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoder = None

    # --------------------------------------------------
    # TOKEN ESTIMATION
    # --------------------------------------------------

    def estimate_tokens(self, text: str) -> int:
        if not text:
            return 0

        if self._encoder:
            return len(self._encoder.encode(text))

        return max(1, len(text) // 4)

    # --------------------------------------------------
    # MODEL PRICING
    # --------------------------------------------------

    def _get_model_pricing(self, model_name: str) -> dict:
        """
        Return configured model pricing.

        Unknown models use the highest input/output rates
        in the pricing catalog to avoid underestimating costs.
        """

        pricing = MODEL_PRICING_PER_1M.get(model_name)

        if pricing is not None:
            return pricing

        if not MODEL_PRICING_PER_1M:
            raise ValueError("Model pricing catalog is empty.")

        return {
            "input": max(
                item["input"]
                for item in MODEL_PRICING_PER_1M.values()
            ),
            "output": max(
                item["output"]
                for item in MODEL_PRICING_PER_1M.values()
            ),
        }

    def calculate_cost_usd(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:

        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts cannot be negative.")

        pricing = self._get_model_pricing(model_name)

        cost = (
            (input_tokens / 1_000_000) * pricing["input"]
            + (output_tokens / 1_000_000) * pricing["output"]
        )

        return round(cost, 6)

    # --------------------------------------------------
    # DAILY SPENDING SUMMARY
    # --------------------------------------------------

    def get_spend_summary(
        self,
        db: Session,
        user_id: int | None = None,
    ) -> dict:

        today_start = (
            datetime.now(timezone.utc)
            .replace(
                hour=0,
                minute=0,
                second=0,
                microsecond=0,
            )
        )

        daily_spend = (
            db.query(
                func.coalesce(
                    func.sum(TokenUsageLog.estimated_cost_usd),
                    0.0,
                )
            )
            .filter(TokenUsageLog.created_at >= today_start)
            .scalar()
        )

        user_spend = 0.0

        if user_id is not None:
            user_spend = (
                db.query(
                    func.coalesce(
                        func.sum(TokenUsageLog.estimated_cost_usd),
                        0.0,
                    )
                )
                .filter(
                    TokenUsageLog.user_id == user_id,
                    TokenUsageLog.created_at >= today_start,
                )
                .scalar()
            )

        daily_spend = float(daily_spend)
        user_spend = float(user_spend)

        return {
            "daily_spend_usd": round(daily_spend, 6),
            "daily_budget_usd": settings.DAILY_BUDGET_USD,
            "daily_remaining_usd": round(
                max(
                    0.0,
                    settings.DAILY_BUDGET_USD - daily_spend,
                ),
                6,
            ),
            "user_spend_usd": round(user_spend, 6),
            "user_budget_usd": settings.USER_BUDGET_USD,
            "user_remaining_usd": round(
                max(
                    0.0,
                    settings.USER_BUDGET_USD - user_spend,
                ),
                6,
            ),
        }

    # --------------------------------------------------
    # EXISTING SINGLE-CALL BUDGET CHECK
    # --------------------------------------------------

    def check_budget_before_call(
        self,
        db: Session,
        user_id: int,
        model_name: str,
        estimated_input_tokens: int,
    ) -> dict:

        summary = self.get_spend_summary(
            db,
            user_id=user_id,
        )

        projected_cost = self.calculate_cost_usd(
            model_name,
            estimated_input_tokens,
            600,
        )

        if (
            summary["daily_spend_usd"] + projected_cost
            > settings.DAILY_BUDGET_USD
        ):
            raise BudgetExceededError(
                f"System daily AI budget exceeded "
                f"(${summary['daily_spend_usd']:.4f} / "
                f"${settings.DAILY_BUDGET_USD:.2f})."
            )

        if (
            summary["user_spend_usd"] + projected_cost
            > settings.USER_BUDGET_USD
        ):
            raise BudgetExceededError(
                f"User daily AI budget exceeded "
                f"(${summary['user_spend_usd']:.4f} / "
                f"${settings.USER_BUDGET_USD:.2f})."
            )

        return summary

    # --------------------------------------------------
    # MULTI-CHUNK PIPELINE BUDGET PREFLIGHT
    # --------------------------------------------------

    def check_pipeline_budget(
        self,
        db: Session,
        user_id: int,
        model_names: list[str],
        estimated_input_tokens: int,
        chunk_count: int,
        stages: int = 2,
        max_output_tokens: int = 1400,
    ) -> dict:
        """
        Conservatively estimates the maximum pipeline cost.

        Assumptions:
        - Every configured candidate may be attempted.
        - Each candidate may use all schema retries.
        - Every chunk is processed by each requested stage.
        - Every call may generate max_output_tokens.
        - Input includes an additional prompt-overhead allowance.

        This is a preflight estimate, not a reservation.
        """

        if not model_names:
            raise ValueError(
                "At least one model is required for budget estimation."
            )

        if estimated_input_tokens < 0:
            raise ValueError(
                "Estimated input tokens cannot be negative."
            )

        if chunk_count < 1:
            raise ValueError(
                "Chunk count must be at least one."
            )

        if stages < 1:
            raise ValueError(
                "Stage count must be at least one."
            )

        if max_output_tokens < 0:
            raise ValueError(
                "Maximum output tokens cannot be negative."
            )

        # Each provider may be attempted once plus schema retries.
        attempts_per_provider = settings.MAX_SCHEMA_RETRIES + 1

        # Account for system instructions, policy summary,
        # schema, and other prompt content.
        prompt_overhead_tokens = 1500

        estimated_cost = 0.0
        estimated_calls = 0

        # Each candidate is conservatively assumed to receive
        # the full chunk and prompt overhead on every attempt.
        input_tokens_per_call = (
            estimated_input_tokens + prompt_overhead_tokens
        )

        for model_name in model_names:

            one_call_cost = self.calculate_cost_usd(
                model_name=model_name,
                input_tokens=input_tokens_per_call,
                output_tokens=max_output_tokens,
            )

            provider_attempts = (
                chunk_count
                * stages
                * attempts_per_provider
            )

            estimated_cost += (
                one_call_cost * provider_attempts
            )

            estimated_calls += provider_attempts

        estimated_cost = round(estimated_cost, 6)

        summary = self.get_spend_summary(
            db,
            user_id=user_id,
        )

        summary["projected_pipeline_cost_usd"] = estimated_cost
        summary["estimated_pipeline_calls"] = estimated_calls
        summary["estimated_chunks"] = chunk_count
        summary["estimated_stages"] = stages

        if (
            summary["daily_spend_usd"] + estimated_cost
            > settings.DAILY_BUDGET_USD
        ):
            raise BudgetExceededError(
                "System daily AI budget is insufficient for "
                f"the estimated pipeline cost "
                f"(${estimated_cost:.4f}). "
                f"Current spend: ${summary['daily_spend_usd']:.4f}; "
                f"daily limit: ${settings.DAILY_BUDGET_USD:.2f}."
            )

        if (
            summary["user_spend_usd"] + estimated_cost
            > settings.USER_BUDGET_USD
        ):
            raise BudgetExceededError(
                "User daily AI budget is insufficient for "
                f"the estimated pipeline cost "
                f"(${estimated_cost:.4f}). "
                f"Current spend: ${summary['user_spend_usd']:.4f}; "
                f"user limit: ${settings.USER_BUDGET_USD:.2f}."
            )

        return summary

    # --------------------------------------------------
    # ACTUAL TOKEN USAGE RECORDING
    # --------------------------------------------------

    def record_usage(
        self,
        db: Session,
        *,
        claim_id: int | None,
        user_id: int,
        provider: str,
        model_name: str,
        stage: str,
        input_tokens: int,
        output_tokens: int,
        cache_hit: bool = False,
    ) -> TokenUsageLog:

        cost = (
            0.0
            if cache_hit
            else self.calculate_cost_usd(
                model_name,
                input_tokens,
                output_tokens,
            )
        )

        entry = TokenUsageLog(
            claim_id=claim_id,
            user_id=user_id,
            provider=provider,
            model_name=model_name,
            stage=stage,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
            cache_hit=cache_hit,
        )

        db.add(entry)
        db.commit()
        db.refresh(entry)

        return entry


cost_manager = CostManager()
