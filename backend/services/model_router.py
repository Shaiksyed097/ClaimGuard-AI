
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
    """Selects available primary, verifier, and fallback AI providers."""

    PROVIDER_MAP = {
        "gemini": settings.GEMINI_MODEL,
        "groq": settings.GROQ_MODEL,
        "openrouter": settings.OPENAI_COMPAT_MODEL,
        "ollama": settings.OLLAMA_MODEL,
    }

    PROVIDER_PRIORITY = [
        "gemini",
        "groq",
        "openrouter",
        "ollama",
    ]

    VERIFIER_PRIORITY = [
        "groq",
        "openrouter",
        "gemini",
        "ollama",
    ]

    def select_models(
        self,
        *,
        estimated_tokens: int,
        remaining_budget_usd: float,
        forced_primary: str | None = None,
    ) -> RoutingDecision:

        configured = [
            provider
            for provider in ai_gateway.available_providers()
            if provider in self.PROVIDER_MAP
        ]

        configured = list(dict.fromkeys(configured))

        if not configured:
            raise ValueError(
                "No AI providers are configured. "
                "Configure at least one provider API key."
            )

        # Validate an explicitly requested provider.
        if forced_primary:
            requested = forced_primary.lower().strip()

            if requested not in self.PROVIDER_MAP:
                raise ValueError(
                    f"Unsupported AI provider: '{requested}'."
                )

            if requested not in configured:
                raise ValueError(
                    f"Requested provider '{requested}' is not configured."
                )

            primary_prov = requested
            rationale = (
                f"Explicit provider override requested: '{primary_prov}'."
            )

        else:
            # Cost-aware routing only uses providers that are configured.
            low_budget_mode = remaining_budget_usd < 0.05

            if (
                low_budget_mode
                and "openrouter" in configured
            ):
                primary_prov = "openrouter"
                rationale = (
                    "Low remaining budget: selected configured "
                    "OpenRouter provider."
                )

            elif (
                estimated_tokens > 3000
                and "gemini" in configured
            ):
                primary_prov = "gemini"
                rationale = (
                    f"Large input ({estimated_tokens} tokens): "
                    "selected Gemini for high-context processing."
                )

            elif "gemini" in configured:
                primary_prov = "gemini"
                rationale = (
                    "Standard extraction: selected Gemini primary tier."
                )

            else:
                primary_prov = next(
                    provider
                    for provider in self.PROVIDER_PRIORITY
                    if provider in configured
                )

                rationale = (
                    f"Selected first available provider '{primary_prov}'."
                )

        # Select an independent verifier where possible.
        verifier_candidates = [
            provider
            for provider in self.VERIFIER_PRIORITY
            if provider in configured and provider != primary_prov
        ]

        if verifier_candidates:
            verifier_prov = verifier_candidates[0]
        else:
            # No independent provider is currently available.
            # Keep a valid model identifier, but make the limitation explicit.
            verifier_prov = primary_prov
            rationale += (
                " Warning: no independent verifier provider is available."
            )

        # Only configured providers may appear in the fallback chain.
        fallback_chain = [
            (provider, self.PROVIDER_MAP[provider])
            for provider in self.PROVIDER_PRIORITY
            if provider in configured and provider != primary_prov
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
