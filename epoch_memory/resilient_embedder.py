"""Embedder client that can never break recall.

The memory store works without vectors (BM25 + entity PPR). When ``embed_url`` is configured the
embedder adds a dense signal, but any timeout/network/protocol error degrades to a zero vector
instantly and silently, and a circuit breaker keeps the following calls from paying the timeout again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Callable, List, Optional

from .guard import _NO_REDIRECT_OPENER, _ensure_url_suffix, _validate_http_url

logger = logging.getLogger(__name__)

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class ResilientEmbedder:
    """``embed(text)`` always returns a list: a unit vector, or a zero vector (``[]`` while the
    dimension is still unknown) when embeddings are disabled, down or slow."""

    def __init__(
        self,
        embed_url: str = "",
        *,
        model: str = "",
        api_key: str = "",
        live_timeout: float = 2.5,
        cooldown_sec: float = 30.0,
        cache_size: int = 512,
        max_chars: int = 700,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.embed_url = _validate_http_url(embed_url, name="embed_url")
        self.model = (model or os.environ.get("EPOCH_MEMORY_EMBED_MODEL", "")).strip()
        self.api_key = (api_key or os.environ.get("EPOCH_MEMORY_EMBED_API_KEY", "")).strip()
        self.live_timeout = float(live_timeout)
        self.cooldown_sec = float(cooldown_sec)
        self.cache_size = max(0, int(cache_size))
        self.max_chars = int(max_chars)
        self.dim = 0
        self._clock = clock
        self._cache: "OrderedDict[str, List[float]]" = OrderedDict()
        self._lock = threading.Lock()
        self._down_until = 0.0
        self._embed_key = "inputs"  # TEI uses "inputs"; auto-falls back to custom "texts" on HTTP 400/422
        self.stats = {"hits": 0, "live": 0, "failures": 0, "fallbacks": 0}

    @property
    def enabled(self) -> bool:
        return bool(self.embed_url)

    def _zero(self) -> List[float]:
        return [0.0] * self.dim

    def _key(self, text: str) -> str:
        return hashlib.sha256(text[: self.max_chars].encode("utf-8", "ignore")).hexdigest()

    def embed(self, text: str, *, timeout: Optional[float] = None) -> List[float]:
        """Vector for ``text``; ``timeout`` overrides ``live_timeout`` (prefetch passes a tighter one)."""
        text = (text or "").strip()
        if not self.enabled or not text:
            return self._zero()
        key = self._key(text)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.stats["hits"] += 1
                return list(cached)
            if self._clock() < self._down_until:
                self.stats["fallbacks"] += 1
                return self._zero()
        try:
            vec = self._post(text[: self.max_chars], self.live_timeout if timeout is None else float(timeout))
        except Exception as exc:  # noqa: BLE001 - every failure mode degrades identically
            with self._lock:
                if timeout is None or float(timeout) >= self.live_timeout:
                    self._down_until = self._clock() + self.cooldown_sec
                self.stats["failures"] += 1
                self.stats["fallbacks"] += 1
            logger.debug(
                "hippograph embedder unavailable (%s); BM25+PPR only for %.0fs",
                type(exc).__name__,
                self.cooldown_sec,
            )
            return self._zero()
        with self._lock:
            if self.dim and self.dim != len(vec):
                self._cache.clear()
            self.dim = len(vec)
            self.stats["live"] += 1
            if self.cache_size:
                self._cache[key] = vec
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return list(vec)

    def _send(self, url: str, body: dict, timeout: float):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers,
        )
        with _NO_REDIRECT_OPENER.open(request, timeout=timeout) as response:  # noqa: S310 - scheme validated, no redirects
            return json.loads(response.read(_MAX_RESPONSE_BYTES))

    def _post(self, text: str, timeout: float) -> List[float]:
        parts = urllib.parse.urlsplit(self.embed_url)
        path = parts.path.rstrip("/")
        url = self.embed_url
        if path.endswith("/v1"):
            url = _ensure_url_suffix(url, "/embeddings")
            path += "/embeddings"
        openai_style = path.endswith("/embeddings")
        if not openai_style and parts.path in ("", "/"):
            url = _ensure_url_suffix(url, "/embed")
        if openai_style:
            body: dict = {"input": [text]}
            if self.model:
                body["model"] = self.model
            payload = self._send(url, body, timeout)
        else:
            key = self._embed_key
            try:
                payload = self._send(url, {key: [text]}, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code not in (400, 422):
                    raise
                alt = "texts" if key == "inputs" else "inputs"
                payload = self._send(url, {alt: [text]}, timeout)
                self._embed_key = alt
        if isinstance(payload, list) and payload and isinstance(payload[0], list):
            raw = payload[0]  # TEI /embed returns [[float, ...]]
        elif isinstance(payload, dict) and "data" in payload:
            raw = payload["data"][0]["embedding"]  # OpenAI / Ollama / vLLM / SGLang
        elif isinstance(payload, dict) and "embeddings" in payload:
            raw = payload["embeddings"][0]
        else:
            raise ValueError("unrecognized embedding response schema")
        if not isinstance(raw, list) or not raw or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw
        ):
            raise ValueError("embedding payload must be a non-empty list of numbers")
        vec = [float(x) for x in raw]
        norm = math.sqrt(sum(x * x for x in vec))
        if not vec or norm <= 1e-9 or not math.isfinite(norm):
            raise ValueError("empty or degenerate embedding")
        return [x / norm for x in vec]
