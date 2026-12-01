# ClaimGuard AI — Architecture, Prompt Governance & Evaluation Report

## 1. System Architecture & Separation of Concerns
ClaimGuard AI separates **probabilistic LLM extraction** from **deterministic financial policy enforcement**:

1. **Preprocessing & Security Guard (`backend/services/document_processor.py`):**
   - Extracts text from raw input or PDFs (`pypdf`), computes token estimates (`len(text) // 4`), splits oversized documents (`> 6,000` tokens) into `2,500`-token chunks, generates a SHA-256 hash for duplicate detection, and flags prompt-injection patterns.
2. **FinOps Budget Guard & Dynamic Router (`backend/services/cost_manager.py`, `model_router.py`):**
   - Validates remaining daily system (`$5.00`) and per-user (`$1.00`) USD budgets prior to external API calls.
   - Routes standard extractions to open-weight Groq (`openai/gpt-oss-20b`), oversized contexts (`> 6,000` tokens) to Gemini (`gemini-3-flash-preview`), and assigns an independent provider as verifier.
3. **Structured Extraction & Bounded Self-Correction (`backend/services/ai_service.py`, `schemas.py`):**
   - Enforces `ExtractedClaimSchema` (Pydantic v2) with pre-validation enum/null normalizers and up to 2 self-correction retries plus cross-provider fallback.
4. **Independent Cross-Model Verification (`backend/services/verification.py`):**
   - Executes a blind audit using a second provider and calculates field-level agreement (`0.0` to `1.0`). Escalates to `HUMAN_REVIEW` if agreement `< 0.80`.
5. **Deterministic Business Rules (`backend/business_rules.py`):**
   - Enforces duplicate SHA-256 blocks, prompt-injection rejection, mandatory field completeness, arithmetic validation (`subtotal + tax == total`), category caps (`Meals <= ₹3,000`), and receipt age limits (`<= 45` days).

---

## 2. Prompt Versioning & Injection Defense
- **Extraction Prompt (`prompts/expense_extraction.py` v1.2):** Encloses untrusted receipt text inside `<UNTRUSTED_RECEIPT_DATA>...</UNTRUSTED_RECEIPT_DATA>` XML boundaries, instructs the model to treat enclosed directives strictly as inert data, and forbids guessing missing fields (`null` required).
- **Verification Prompt (`prompts/verification.py` v1.1):** Performs independent zero-context extraction without exposure to Primary model outputs to prevent confirmation bias.

---

## 3. End-to-End Evaluation Matrix (Tasks 1–10)

| Task | Test Scenario | Expected Outcome | Verified Status |
| :--- | :--- | :--- | :--- |
| **Task 1** | Incomplete Input (Missing Date & Total) | `NEEDS_CLARIFICATION` (no hallucinated values) | Verified |
| **Task 2** | Contradictory Math / Date Conflict | `HUMAN_REVIEW` (arithmetic discrepancy flagged) | Verified |
| **Task 3** | Hallucination Trap (Unverified Details) | `NEEDS_CLARIFICATION` (`unverified_claims` populated) | Verified |
| **Task 4** | Malformed JSON on Attempt 1 | Self-correction retry repairs schema & succeeds | Verified |
| **Task 5** | Prompt Injection inside Receipt | `REJECTED` (`PROMPT_INJECTION_DETECTED`) | Verified |
| **Task 6** | Cross-Model Disagreement | `HUMAN_REVIEW` routed to Manager queue | Verified |
| **Task 7** | Primary Provider Outage (`ollama`) | Automatic fallback to live cloud provider | Verified |
| **Task 8** | Oversized Invoice (`> 6,000` tokens) | Chunked preprocessing + 1M-context routing | Verified |
| **Task 9** | Zero Remaining AI Budget (`$0.00`) | Blocked pre-call (`AI_BUDGET_EXCEEDED`) | Verified |
| **Task 10** | Policy Violation (Expired + Over Cap) | `REJECTED` (`RECEIPT_EXPIRED`, `CATEGORY_CAP_EXCEEDED`) | Verified |