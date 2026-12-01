# backend/audit.py
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session
from backend.models import AuditLog


def log_audit_event(
    db: Session,
    *,
    claim_id: Optional[int],
    user_id: Optional[int],
    stage: str,
    status: str,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    latency_ms: Optional[int] = None,
) -> AuditLog:
    record = AuditLog(
        claim_id=claim_id,
        user_id=user_id,
        stage=stage,
        provider=provider,
        model_name=model_name,
        status=status,
        details=details or {},
        latency_ms=latency_ms,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record