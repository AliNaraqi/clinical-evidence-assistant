"""LLM clients. Local Ollama is the default; nothing here requires an API key.

The plan keeps generation local on purpose: free API tiers change their limits
and data terms, and a clinical-evidence project should not depend on a vendor
quietly deciding that abstracts are training data.

``temperature=0`` everywhere. The pipeline is evaluated on citation precision
and abstention calibration, both of which need the same question to produce the
same answer across ablation rows; sampling would turn every comparison into
noise.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Protocol

import requests

log = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"


@dataclass
class Completion:
    text: str
    model: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Mean log-probability of the generated tokens, when the backend reports
    # it. Week 4's abstention gate uses this as a confidence feature.
    mean_logprob: float | None = None


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str, max_tokens: int = 400) -> Completion: ...


class OllamaLLM:
    """Chat completions from a local Ollama server."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_URL,
        timeout: float = 600.0,
        temperature: float = 0.0,
        num_ctx: int = 8192,
    ) -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        # Eight retrieved abstracts plus the instructions overflow the 2k
        # default context, and Ollama silently truncates the *start* of the
        # prompt -- which is where the sources are.
        self.num_ctx = num_ctx
        self.session = requests.Session()

    def available(self) -> bool:
        try:
            self.session.get(f"{self.base_url}/api/tags", timeout=5).raise_for_status()
            return True
        except requests.RequestException:
            return False

    def installed_models(self) -> list[str]:
        response = self.session.get(f"{self.base_url}/api/tags", timeout=10)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]

    def generate(self, system: str, user: str, max_tokens: int = 400) -> Completion:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        start = time.time()
        response = self.session.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        body = response.json()
        elapsed = time.time() - start

        if body.get("done_reason") == "length":
            log.warning(
                "model hit the %d-token limit; the final sentence may be cut off "
                "(and so may its citation)", max_tokens,
            )
        return Completion(
            text=(body.get("message") or {}).get("content", ""),
            model=self.model,
            seconds=elapsed,
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
        )


class EchoLLM:
    """Deterministic stub for tests: returns whatever it was constructed with."""

    name = "echo"

    def __init__(self, responses: list[str] | str) -> None:
        self._responses = [responses] if isinstance(responses, str) else list(responses)
        self._index = 0
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, max_tokens: int = 400) -> Completion:
        self.calls.append((system, user))
        text = self._responses[min(self._index, len(self._responses) - 1)]
        self._index += 1
        return Completion(text=text, model=self.name, seconds=0.0)


def build_llm(spec: str = DEFAULT_MODEL) -> LLM:
    """``build_llm("ollama:llama3.1:8b")`` or just ``build_llm("llama3.1:8b")``."""
    if spec.startswith("echo:"):
        return EchoLLM(spec.split(":", 1)[1])
    model = spec.split("ollama:", 1)[1] if spec.startswith("ollama:") else spec
    client = OllamaLLM(model=model)
    if not client.available():
        raise RuntimeError(
            f"Ollama is not reachable at {client.base_url}. Start it with `ollama serve` "
            f"and pull the model with `ollama pull {model}`."
        )
    installed = client.installed_models()
    if model not in installed:
        raise RuntimeError(f"model {model!r} is not installed; available: {installed}")
    return client
