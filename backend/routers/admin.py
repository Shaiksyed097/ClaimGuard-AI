# backend/routers/admin.py
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.auth import get_current_user, require_roles
from backend.config import settings
from backend.database import get_db
from backend.models import AuditLog, ExpenseClaim, TokenUsageLog, User
from backend.services.ai_gateway import ai_gateway
from backend.services.cost_manager import cost_manager

router = APIRouter(prefix="/api/admin", tags=["Admin & FinOps"])


class BudgetUpdateRequest(BaseModel):
    daily_budget_usd: float = Field(..., ge=0.0, le=100.0)
    user_budget_usd: float = Field(..., ge=0.0, le=50.0)


@router.get("/metrics")
def get_system_metrics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    spend = cost_manager.get_spend_summary(db, user_id=current_user.id)

    total_claims = db.query(func.count(ExpenseClaim.id)).scalar() or 0
    status_rows = (
        db.query(ExpenseClaim.final_status, func.count(ExpenseClaim.id))
        .group_by(ExpenseClaim.final_status)
        .all()
    )
    status_breakdown = {status: count for status, count in status_rows}

    model_rows = (
        db.query(
            TokenUsageLog.provider,
            TokenUsageLog.model_name,
            func.count(TokenUsageLog.id),
            func.coalesce(func.sum(TokenUsageLog.input_tokens), 0),
            func.coalesce(func.sum(TokenUsageLog.output_tokens), 0),
            func.coalesce(func.sum(TokenUsageLog.estimated_cost_usd), 0.0),
        )
        .group_by(TokenUsageLog.provider, TokenUsageLog.model_name)
        .all()
    )
    model_usage = [
        {
            "provider": r[0],
            "model": r[1],
            "calls": r[2],
            "input_tokens": int(r[3]),
            "output_tokens": int(r[4]),
            "cost_usd": round(float(r[5]), 6),
        }
        for r in model_rows
    ]

    return {
        "configured_providers": ai_gateway.available_providers(),
        "spend_summary": spend,
        "total_claims": total_claims,
        "status_breakdown": status_breakdown,
        "model_usage": model_usage,
    }


@router.post("/budget")
def update_budget_limits(
    payload: BudgetUpdateRequest,
    current_user: User = Depends(require_roles("admin")),
):
    settings.DAILY_BUDGET_USD = payload.daily_budget_usd
    settings.USER_BUDGET_USD = payload.user_budget_usd
    return {
        "message": "Runtime AI budget caps updated.",
        "daily_budget_usd": settings.DAILY_BUDGET_USD,
        "user_budget_usd": settings.USER_BUDGET_USD,
    }


@router.get("/audit-logs")
def get_recent_audit_logs(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("manager", "admin")),
):
    logs = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(100).all()
    return [
        {
            "id": log.id,
            "claim_id": log.claim_id,
            "user_id": log.user_id,
            "stage": log.stage,
            "provider": log.provider,
            "model_name": log.model_name,
            "status": log.status,
            "latency_ms": log.latency_ms,
            "details": log.details,
            "created_at": log.created_at.isoformat() if log.created_at else None,
        }
        for log in logs
    ]