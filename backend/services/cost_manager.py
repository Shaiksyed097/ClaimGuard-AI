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

    def estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder:
            return len(self._encoder.encode(text))
        return max(1, len(text) // 4)

    def calculate_cost_usd(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        pricing = MODEL_PRICING_PER_1M.get(model_name, {"input": 0.25, "output": 0.75})
        cost = (input_tokens / 1_000_000) * pricing["input"] + (output_tokens / 1_000_000) * pricing["output"]
        return round(cost, 6)

    def get_spend_summary(self, db: Session, user_id: int | None = None) -> dict:
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

        daily_spend = (
            db.query(func.coalesce(func.sum(TokenUsageLog.estimated_cost_usd), 0.0))
            .filter(TokenUsageLog.created_at >= today_start)
            .scalar()
        )
        user_spend = 0.0
        if user_id is not None:
            user_spend = (
                db.query(func.coalesce(func.sum(TokenUsageLog.estimated_cost_usd), 0.0))
                .filter(TokenUsageLog.user_id == user_id, TokenUsageLog.created_at >= today_start)
                .scalar()
            )

        return {
            "daily_spend_usd": round(float(daily_spend), 6),
            "daily_budget_usd": settings.DAILY_BUDGET_USD,
            "daily_remaining_usd": round(max(0.0, settings.DAILY_BUDGET_USD - float(daily_spend)), 6),
            "user_spend_usd": round(float(user_spend), 6),
            "user_budget_usd": settings.USER_BUDGET_USD,
            "user_remaining_usd": round(max(0.0, settings.USER_BUDGET_USD - float(user_spend)), 6),
        }

    def check_budget_before_call(
        self, db: Session, user_id: int, model_name: str, estimated_input_tokens: int
    ) -> dict:
        summary = self.get_spend_summary(db, user_id=user_id)
        projected_cost = self.calculate_cost_usd(model_name, estimated_input_tokens, 600)

        if summary["daily_spend_usd"] + projected_cost > settings.DAILY_BUDGET_USD:
            raise BudgetExceededError(
                f"System daily AI budget exceeded (${summary['daily_spend_usd']:.4f} / ${settings.DAILY_BUDGET_USD:.2f})."
            )
        if summary["user_spend_usd"] + projected_cost > settings.USER_BUDGET_USD:
            raise BudgetExceededError(
                f"User daily AI budget exceeded (${summary['user_spend_usd']:.4f} / ${settings.USER_BUDGET_USD:.2f})."
            )
        return summary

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
        cost = 0.0 if cache_hit else self.calculate_cost_usd(model_name, input_tokens, output_tokens)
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