# backend/services/model_router.py
from dataclasses import dataclass
from backend.config import settings
from backend.services.ai_gateway import ai_gateway


@dataclass
class RoutingDecision:
    primary_provider: str
    primary_model: str
    verifier_provider: str
    verifier_model: str
    fallback_chain: list[tuple[str, str]]
    rationale: str


class ModelRouter:
    """Selects primary, verifier, and fallback models based on context size, cost, and availability."""

    PROVIDER_MAP = {
        "gemini": settings.GEMINI_MODEL,
        "groq": settings.GROQ_MODEL,
        "openrouter": settings.OPENAI_COMPAT_MODEL,
        "ollama": settings.OLLAMA_MODEL,
    }

    def select_models(
        self,
        *,
        estimated_tokens: int,
        remaining_budget_usd: float,
        forced_primary: str | None = None,
    ) -> RoutingDecision:
        configured = ai_gateway.available_providers()
        if not configured:
            configured = ["gemini", "groq", "openrouter"]

        # Cost-aware routing: switch to lowest-cost open-weight model if remaining budget is tight (< $0.05)
        low_budget_mode = remaining_budget_usd < 0.05

        if forced_primary and forced_primary.lower() in self.PROVIDER_MAP:
            primary_prov = forced_primary.lower()
            rationale = f"Explicit provider override requested: '{primary_prov}'."
        elif low_budget_mode and "openrouter" in configured:
            primary_prov = "openrouter"
            rationale = "Low remaining budget (<$0.05): routed to low-cost open-weight Mistral tier."
        elif estimated_tokens > 3000 and "gemini" in configured:
            primary_prov = "gemini"
            rationale = f"Large input ({estimated_tokens} tokens): routed to Gemini for high-context accuracy."
        elif "gemini" in configured:
            primary_prov = "gemini"
            rationale = "Standard extraction task: routed to Gemini 2.5 Flash primary tier."
        else:
            primary_prov = configured[0]
            rationale = f"Defaulted to first configured provider '{primary_prov}'."

        # Select an independent second provider for cross-model verification (Phase 8)
        verifier_candidates = [p for p in ["groq", "openrouter", "gemini", "ollama"] if p != primary_prov and p in configured]
        if verifier_candidates:
            verifier_prov = verifier_candidates[0]
        else:
            verifier_prov = "groq" if primary_prov != "groq" else "openrouter"

        fallback_chain = [
            (p, self.PROVIDER_MAP[p])
            for p in ["gemini", "groq", "openrouter", "ollama"]
            if p != primary_prov and p in self.PROVIDER_MAP
        ]

        return RoutingDecision(
            primary_provider=primary_prov,
            primary_model=self.PROVIDER_MAP[primary_prov],
            verifier_provider=verifier_prov,
            verifier_model=self.PROVIDER_MAP[verifier_prov],
            fallback_chain=fallback_chain,
            rationale=rationale,
        )


model_router = ModelRouter()