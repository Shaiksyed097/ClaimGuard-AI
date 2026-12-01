# backend/services/ai_gateway.py
import time
from dataclasses import dataclass
from typing import Optional
from google import genai
from google.genai import types as genai_types
from groq import Groq
from openai import OpenAI
from backend.config import settings


class AIProviderError(Exception):
    """Unified exception for timeouts, rate limits, auth failures, or provider outages."""

    def __init__(self, provider: str, model: str, message: str, retryable: bool = True):
        self.provider = provider
        self.model = model
        self.retryable = retryable
        super().__init__(f"[{provider}:{model}] {message}")


@dataclass
class GatewayResponse:
    provider: str
    model_name: str
    raw_text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class AIGateway:
    """Backend-controlled gateway isolating all API keys and normalizing 4 AI providers."""

    def __init__(self):
        self._gemini_client = (
            genai.Client(api_key=settings.GEMINI_API_KEY) if settings.GEMINI_API_KEY else None
        )
        self._groq_client = (
            Groq(api_key=settings.GROQ_API_KEY, timeout=settings.API_TIMEOUT_SECONDS)
            if settings.GROQ_API_KEY
            else None
        )
        self._openrouter_client = (
            OpenAI(
                api_key=settings.OPENAI_COMPAT_API_KEY,
                base_url=settings.OPENAI_COMPAT_BASE_URL,
                timeout=settings.API_TIMEOUT_SECONDS,
            )
            if settings.OPENAI_COMPAT_API_KEY
            else None
        )
        self._ollama_client = OpenAI(
            api_key="ollama",
            base_url=settings.OLLAMA_BASE_URL,
            timeout=settings.API_TIMEOUT_SECONDS,
        )

    def available_providers(self) -> list[str]:
        providers = []
        if self._gemini_client:
            providers.append("gemini")
        if self._groq_client:
            providers.append("groq")
        if self._openrouter_client:
            providers.append("openrouter")
        return providers

    def generate_json(
        self,
        *,
        provider: str,
        model_name: Optional[str] = None,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1400,
        top_p: float = 0.9,
    ) -> GatewayResponse:
        provider = provider.lower().strip()
        start = time.perf_counter()

        try:
            if provider == "gemini":
                if not self._gemini_client:
                    raise AIProviderError("gemini", settings.GEMINI_MODEL, "GEMINI_API_KEY not configured", retryable=False)
                target_model = model_name or settings.GEMINI_MODEL
                resp = self._gemini_client.models.generate_content(
                    model=target_model,
                    contents=user_prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                        top_p=top_p,
                        response_mime_type="application/json",
                    ),
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                usage = getattr(resp, "usage_metadata", None)
                in_tok = getattr(usage, "prompt_token_count", 0) or max(1, len(user_prompt) // 4)
                out_tok = getattr(usage, "candidates_token_count", 0) or max(1, len(resp.text or "") // 4)
                return GatewayResponse(
                    provider="gemini",
                    model_name=target_model,
                    raw_text=resp.text or "",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                )

            if provider == "groq":
                if not self._groq_client:
                    raise AIProviderError("groq", settings.GROQ_MODEL, "GROQ_API_KEY not configured", retryable=False)
                target_model = model_name or settings.GROQ_MODEL
                resp = self._groq_client.chat.completions.create(
                    model=target_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    response_format={"type": "json_object"},
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                content = resp.choices[0].message.content or ""
                usage = resp.usage
                return GatewayResponse(
                    provider="groq",
                    model_name=target_model,
                    raw_text=content,
                    input_tokens=getattr(usage, "prompt_tokens", 0) or max(1, len(user_prompt) // 4),
                    output_tokens=getattr(usage, "completion_tokens", 0) or max(1, len(content) // 4),
                    latency_ms=latency_ms,
                )

            if provider in ("openrouter", "openai"):
                if not self._openrouter_client:
                    raise AIProviderError(
                        "openrouter", settings.OPENAI_COMPAT_MODEL, "OPENAI_COMPAT_API_KEY not configured", retryable=False
                    )
                target_model = model_name or settings.OPENAI_COMPAT_MODEL
                resp = self._openrouter_client.chat.completions.create(
                    model=target_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                content = resp.choices[0].message.content or ""
                usage = resp.usage
                return GatewayResponse(
                    provider="openrouter",
                    model_name=target_model,
                    raw_text=content,
                    input_tokens=getattr(usage, "prompt_tokens", 0) or max(1, len(user_prompt) // 4),
                    output_tokens=getattr(usage, "completion_tokens", 0) or max(1, len(content) // 4),
                    latency_ms=latency_ms,
                )

            if provider == "ollama":
                target_model = model_name or settings.OLLAMA_MODEL
                resp = self._ollama_client.chat.completions.create(
                    model=target_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                content = resp.choices[0].message.content or ""
                return GatewayResponse(
                    provider="ollama",
                    model_name=target_model,
                    raw_text=content,
                    input_tokens=max(1, len(user_prompt) // 4),
                    output_tokens=max(1, len(content) // 4),
                    latency_ms=latency_ms,
                )

            raise AIProviderError(provider, model_name or "unknown", f"Unsupported provider '{provider}'", retryable=False)

        except AIProviderError:
            raise
        except Exception as exc:
            err_msg = str(exc)
            non_retryable = any(k in err_msg.lower() for k in ["401", "invalid api key", "authentication", "permission"])
            raise AIProviderError(
                provider=provider,
                model=model_name or "default",
                message=err_msg,
                retryable=not non_retryable,
            ) from exc


ai_gateway = AIGateway()