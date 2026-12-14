"""Minimal client for any OpenAI-compatible /chat/completions endpoint.

Works with free / open-source backends, no vendor SDK required:
  Ollama (local)   base_url=http://localhost:11434/v1   model=qwen2.5:7b, llama3.1:8b
  vLLM / LM Studio base_url=http://localhost:8000/v1
  OpenRouter       base_url=https://openrouter.ai/api/v1 model=...:free
  Groq / DeepSeek  their OpenAI-compatible URLs + API key

Plus native providers (auto-detected from the model name, or set provider=...):
  Anthropic Claude  model=claude-sonnet-5-5 / claude-haiku-5-5    env ANTHROPIC_API_KEY
  OpenAI            model=<your OpenAI model>  provider="openai"  env OPENAI_API_KEY

Every call goes through LLMCache, so re-running a backtest is reproducible and free.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field

import requests
from pydantic import BaseModel, ValidationError

from .llm_cache import LLMCache

log = logging.getLogger("fbench.llm")
RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}
_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}


def _semaphore(provider: str, limit: int) -> threading.BoundedSemaphore:
    """One concurrency cap per provider, shared across all clients/threads in the process."""
    return _SEMAPHORES.setdefault(provider, threading.BoundedSemaphore(limit))


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0


PROVIDER_DEFAULTS = {
    # provider: (base_url, api-key env var)
    "local": ("http://localhost:11434/v1", "LLM_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
}


def detect_provider(model: str) -> str:
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith(("gpt-", "o1", "o3", "o4", "o5")):
        return "openai"
    return "local"


@dataclass
class LLMClient:
    model: str
    provider: str = ""                     # "" = auto-detect from model name
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    seed: int = 42
    price_per_mtok: tuple[float, float] = (0.0, 0.0)   # local models are free
    cache: LLMCache | None = None
    timeout: int = 120
    max_tokens: int = 2048
    # read when the client is created, not at import, so settings from .env apply
    effort: str = field(default_factory=lambda: os.getenv("ANTHROPIC_EFFORT", "low"))  # Claude only: thinking depth
    max_retries: int = 5
    max_concurrency: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_CONCURRENCY", "4")))

    def __post_init__(self):
        self.provider = self.provider or detect_provider(self.model)
        default_url, key_env = PROVIDER_DEFAULTS[self.provider]
        self.base_url = self.base_url or os.getenv("LLM_BASE_URL" if self.provider == "local" else "", "") or default_url
        self.api_key = self.api_key or os.getenv(key_env, "ollama" if self.provider == "local" else "")

    def chat(self, messages: list[dict], usage: Usage | None = None, json_mode: bool = False,
             sample_idx: int = 0) -> str:
        """sample_idx > 0 gives an independent sample (different seed + cache key) for ensembling."""
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "seed": self.seed + sample_idx}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        key = LLMCache.key(base=self.base_url, effort=self.effort if self.provider == "anthropic" else "", **body)
        if self.cache and (hit := self.cache.get(key)) is not None:
            return hit
        t0 = time.time()
        if self.provider == "anthropic":
            text, i, o = self._call_anthropic(messages)
        else:
            text, i, o = self._call_openai_compatible(body)
        if usage is not None:
            usage.input_tokens += i
            usage.output_tokens += o
            usage.calls += 1
            usage.latency_s += time.time() - t0
            usage.cost_usd += (i * self.price_per_mtok[0] + o * self.price_per_mtok[1]) / 1e6
        if self.cache:
            self.cache.put(key, text)
        return text

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        """POST with a per-provider concurrency cap and exponential backoff + jitter.

        Retries rate limits / overloads / transient 5xx and honours Retry-After.
        Non-retryable errors (400 bad request, 401 auth) fail fast.
        """
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                with _semaphore(self.provider, self.max_concurrency):
                    resp = requests.post(url, json=body, headers=headers, timeout=self.timeout)
                if resp.status_code not in RETRYABLE:
                    resp.raise_for_status()
                    return resp.json()
                wait = float(resp.headers.get("retry-after", delay))
                reason = f"HTTP {resp.status_code}"
            except (requests.ConnectionError, requests.Timeout) as e:
                wait, reason = delay, type(e).__name__
            if attempt == self.max_retries:
                raise RuntimeError(f"{self.provider} call failed after {attempt + 1} attempts: {reason}")
            log.warning("retrying %s in %.1fs (%s, attempt %d)", self.model, wait, reason, attempt + 1)
            time.sleep(wait + random.uniform(0, 0.5 * wait))
            delay = min(delay * 2, 30)
        raise AssertionError("unreachable")

    def _call_openai_compatible(self, body: dict) -> tuple[str, int, int]:
        data = self._post(f"{self.base_url.rstrip('/')}/chat/completions", body,
                          {"Authorization": f"Bearer {self.api_key}"})
        u = data.get("usage") or {}
        return (data["choices"][0]["message"]["content"] or "",
                int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)))

    def _call_anthropic(self, messages: list[dict]) -> tuple[str, int, int]:
        """Native Messages API: system prompt goes in its own field.

        Current Claude models reject non-default sampling parameters, so no temperature is sent;
        reruns are reproducible through the cache, not through a seed. They also think by default,
        and thinking shares `max_tokens` with the answer, so the limit leaves room for both.
        `effort` sets how much the model thinks, which is most of the output cost.
        """
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {"model": self.model, "max_tokens": max(self.max_tokens, 8000),
                "messages": [m for m in messages if m["role"] != "system"]}
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        if system:
            body["system"] = system
        data = self._post(f"{self.base_url.rstrip('/')}/messages", body,
                          {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        # A refusal or a cut-off answer is a failed call, never an answer to score. No fallback
        # model is configured on purpose: a benchmark has to know which model produced each number.
        stop = data.get("stop_reason")
        if stop == "refusal":
            raise RuntimeError(f"{self.model} declined the request (category: {(data.get('stop_details') or {}).get('category')})")
        if stop == "max_tokens":
            raise RuntimeError(f"{self.model} ran out of max_tokens before finishing its answer")
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))

    def structured(self, messages: list[dict], schema: type[BaseModel], usage: Usage | None = None,
                   retries: int = 2, sample_idx: int = 0) -> BaseModel:
        """Ask for JSON matching `schema`; on a parse error, feed the error back and retry.

        Small open models often wrap JSON in prose or code fences, so we extract and validate.
        """
        msgs = messages + [{"role": "user", "content":
                            "Reply with ONLY a JSON object matching this schema:\n"
                            + json.dumps(schema.model_json_schema())}]
        last_err = ""
        for _ in range(retries + 1):
            raw = self.chat(msgs, usage, json_mode=True, sample_idx=sample_idx)
            try:
                return schema.model_validate(extract_json(raw))
            except (ValidationError, ValueError) as e:
                last_err = str(e)[:500]
                msgs = msgs + [{"role": "assistant", "content": raw},
                               {"role": "user", "content": f"That was invalid: {last_err}\nReturn corrected JSON only."}]
        raise ValueError(f"structured output failed after retries: {last_err}")


def extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])
