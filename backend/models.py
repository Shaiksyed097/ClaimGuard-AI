# backend/models.py
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text,
    DateTime,
    Boolean,
    ForeignKey,
    JSON,
)
from sqlalchemy.orm import relationship
from backend.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    full_name = Column(String(120), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="employee")  # employee | manager | admin
    department = Column(String(64), nullable=False, default="Engineering")
    monthly_claim_limit = Column(Float, nullable=False, default=50000.0)  # INR
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utcnow)

    claims = relationship("ExpenseClaim", back_populates="submitter", foreign_keys="ExpenseClaim.user_id")


class ExpenseClaim(Base):
    __tablename__ = "expense_claims"

    id = Column(Integer, primary_key=True, index=True)
    claim_code = Column(String(32), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # Raw input & duplicate protection
    raw_input_text = Column(Text, nullable=False)
    document_hash = Column(String(64), index=True, nullable=False)
    source_filename = Column(String(255), nullable=True)

    # Extracted structured fields
    merchant_name = Column(String(160), nullable=True)
    expense_date = Column(String(32), nullable=True)
    category = Column(String(50), nullable=True)
    currency = Column(String(10), default="INR")
    claimed_amount = Column(Float, nullable=True)
    tax_amount = Column(Float, nullable=True)
    invoice_number = Column(String(80), nullable=True)

    # AI Pipeline & Verification State
    primary_model = Column(String(80), nullable=True)
    verifier_model = Column(String(80), nullable=True)
    primary_extraction_json = Column(JSON, nullable=True)
    verifier_extraction_json = Column(JSON, nullable=True)

    ai_recommendation = Column(String(32), nullable=True)  # APPROVE | REJECT | NEEDS_CLARIFICATION | HUMAN_REVIEW
    ai_confidence = Column(Float, nullable=True)
    agreement_score = Column(Float, nullable=True)
    disagreement_notes = Column(JSON, nullable=True)

    # Deterministic Business Rules & Final Status
    rule_violations = Column(JSON, nullable=True)
    security_flags = Column(JSON, nullable=True)
    final_status = Column(
        String(32),
        nullable=False,
        default="PENDING",
    )  # APPROVED | REJECTED | NEEDS_CLARIFICATION | HUMAN_REVIEW | FAILED_VALIDATION
    decision_reason = Column(Text, nullable=True)

    reviewed_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    submitter = relationship("User", back_populates="claims", foreign_keys=[user_id])
    audit_logs = relationship("AuditLog", back_populates="claim", cascade="all, delete-orphan")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    claim_id = Column(Integer, ForeignKey("expense_claims.id"), nullable=True, index=True)
    user_id = Column(Integer, nullable=True)
    stage = Column(String(64), nullable=False)  # PREPROCESS | ROUTER | EXTRACTION | VERIFICATION | RULES | ACTION
    provider = Column(String(64), nullable=True)
    model_name = Column(String(80), nullable=True)
    status = Column(String(32), nullable=False)  # SUCCESS | RETRY | FALLBACK | BLOCKED | ERROR
    details = Column(JSON, nullable=True)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=utcnow)

    claim = relationship("ExpenseClaim", back_populates="audit_logs")


class TokenUsageLog(Base):
    __tablename__ = "token_usage_logs"

    id = Column(Integer, primary_key=True, index=True)
    claim_id = Column(Integer, ForeignKey("expense_claims.id"), nullable=True)
    user_id = Column(Integer, nullable=False, index=True)
    provider = Column(String(64), nullable=False)
    model_name = Column(String(80), nullable=False)
    stage = Column(String(64), nullable=False)
    input_tokens = Column(Integer, nullable=False, default=0)
    output_tokens = Column(Integer, nullable=False, default=0)
    estimated_cost_usd = Column(Float, nullable=False, default=0.0)
    cache_hit = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)