"""Local Ollama LLM client and optional OpenAI-compatible free cloud fallback."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional
import requests

from core.config import RAGConfig


@dataclass
class ModelStatus:
    """Represents active LLM runtime readiness (Ollama primary, optional cloud fallback)."""

    ollama_online: bool
    model_available: bool
    model_name: str
    status_label: str
    detail: str
    provider: str = "ollama"
    cloud_ready: bool = False


@dataclass
class LLMResponse:
    """Structured response from an LLM backend."""

    text: str
    model: str
    latency_ms: float
    prompt_eval_count: int = 0
    eval_count: int = 0


class OllamaError(RuntimeError):
    """Raised when local Ollama inference fails or is unavailable."""


class CloudLLMError(RuntimeError):
    """Raised when optional OpenAI-compatible cloud fallback fails."""


class OllamaClient:
    """Lightweight HTTP client for local Ollama inference."""

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        self.config = config or RAGConfig()
        self.base_url = self.config.ollama_base_url.rstrip("/")

    def check_status(self, timeout: float = 2.5) -> ModelStatus:
        """Check whether Ollama is running and the configured model is pulled."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("name", "") for m in payload.get("models", [])]
            target = self.config.model_name
            target_base = target.split(":")[0]
            available = any(
                m == target or m.startswith(f"{target}:") or m.split(":")[0] == target_base
                for m in models
            )
            if available:
                return ModelStatus(
                    ollama_online=True,
                    model_available=True,
                    model_name=target,
                    status_label="Local AI online",
                    detail=f"Ollama ready ({target})",
                    provider="ollama",
                    cloud_ready=bool(self.config.cloud_api_key.strip()),
                )
            return ModelStatus(
                ollama_online=True,
                model_available=False,
                model_name=target,
                status_label="Model missing",
                detail=f"Ollama online, run: ollama pull {target}",
                provider="ollama",
                cloud_ready=bool(self.config.cloud_api_key.strip()),
            )
        except requests.RequestException as exc:
            cloud_ready = bool(self.config.cloud_api_key.strip())
            if cloud_ready:
                return ModelStatus(
                    ollama_online=False,
                    model_available=False,
                    model_name=self.config.cloud_model_name,
                    status_label="Cloud AI online",
                    detail=f"Cloud fallback active ({self.config.cloud_model_name})",
                    provider="cloud",
                    cloud_ready=True,
                )
            return ModelStatus(
                ollama_online=False,
                model_available=False,
                model_name=self.config.model_name,
                status_label="Local AI offline",
                detail=f"Ollama not reachable at {self.base_url} ({exc.__class__.__name__})",
                provider="extractive",
                cloud_ready=False,
            )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send a chat completion request to local Ollama."""
        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature if temperature is None else temperature,
                "num_ctx": self.config.num_ctx if num_ctx is None else num_ctx,
                "num_predict": self.config.max_tokens if max_tokens is None else max_tokens,
            },
        }
        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.config.request_timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise OllamaError(
                f"Failed to query local Ollama model '{self.config.model_name}' at {self.base_url}: {exc}"
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        content = (data.get("message") or {}).get("content", "").strip()
        if not content:
            raise OllamaError("Ollama returned an empty response.")

        return LLMResponse(
            text=content,
            model=data.get("model", self.config.model_name),
            latency_ms=elapsed_ms,
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            eval_count=int(data.get("eval_count") or 0),
        )


class OpenAICompatibleClient:
    """Optional free-tier OpenAI-compatible client (Groq / OpenRouter) when Ollama is offline."""

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        self.config = config or RAGConfig()
        self.base_url = self.config.cloud_api_base_url.rstrip("/")

    def is_configured(self) -> bool:
        return bool(self.config.cloud_api_key.strip())

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        if not self.is_configured():
            raise CloudLLMError("Cloud fallback API key is not configured.")

        headers = {
            "Authorization": f"Bearer {self.config.cloud_api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.cloud_model_name,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise CloudLLMError(
                f"Cloud LLM request failed for model '{self.config.cloud_model_name}': {exc.__class__.__name__}"
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not content:
            raise CloudLLMError("Cloud LLM returned an empty response.")

        return LLMResponse(
            text=content,
            model=data.get("model", self.config.cloud_model_name),
            latency_ms=elapsed_ms,
        )
