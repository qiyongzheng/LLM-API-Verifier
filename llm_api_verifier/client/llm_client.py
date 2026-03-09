"""Unified async LLM client built on top of litellm.

Handles:
    * Async concurrency with configurable semaphore
    * Transparent per-sample caching (no temp=0 determinism assumption)
    * Batch queries across multiple probes
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import litellm

from .cache import ResponseCache
from .models import APIResponse, ProbeConfig

logger = logging.getLogger(__name__)


class UnifiedLLMClient:
    """Async wrapper around litellm with caching and concurrency control.

    Args:
        model: litellm model identifier, e.g. ``"openai/gpt-5.4"``.
        api_key: Provider API key.
        base_url: Optional custom API base URL.
        max_concurrency: Maximum number of concurrent in-flight API calls.
        cache_path: Path to the SQLite cache DB.  ``None`` disables caching.
        timeout: Per-call timeout in seconds.
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_concurrency: int = 20,
        cache_path: Optional[str] = "./cache/fingerprint_cache.db",
        timeout: float = 120.0,
    ):
        self.model = model
        self._api_key = api_key
        self._base_url = base_url
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._timeout = timeout
        self._cache: Optional[ResponseCache] = None
        self._cache_path = cache_path
        self._initialized = False

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        if self._cache_path:
            self._cache = ResponseCache(self._cache_path)
            await self._cache.initialize()
        self._initialized = True

    # ------------------------------------------------------------------
    # Low-level API call
    # ------------------------------------------------------------------

    async def _call_api_once(
        self, probe: ProbeConfig
    ) -> Tuple[str, Optional[Any], float]:
        """Fire a single API call.  Returns (text, logprobs, latency_ms)."""
        messages: List[Dict[str, str]] = []
        if probe.system_prompt:
            messages.append({"role": "system", "content": probe.system_prompt})
        messages.append({"role": "user", "content": probe.prompt})

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": probe.temperature,
            "max_tokens": probe.max_tokens,
            "top_p": probe.top_p,
            "timeout": self._timeout,
        }
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._base_url:
            kwargs["api_base"] = self._base_url
        if probe.stop:
            kwargs["stop"] = probe.stop
        if probe.logprobs is not None:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = probe.logprobs

        async with self._semaphore:
            t0 = time.perf_counter()
            response = await litellm.acompletion(**kwargs)
            elapsed = (time.perf_counter() - t0) * 1000

        text = response.choices[0].message.content or ""
        lp = None
        choice = response.choices[0]
        if hasattr(choice, "logprobs") and choice.logprobs:
            lp = choice.logprobs
        return text, lp, elapsed

    # ------------------------------------------------------------------
    # Public query interface
    # ------------------------------------------------------------------

    async def query(self, probe: ProbeConfig) -> APIResponse:
        """Query the target API, honouring ``probe.n_samples``.

        Cached samples are reused first; only the shortfall triggers new calls.
        Every temperature value (including 0.0) is treated identically — each
        API response is an independent sample stored separately in the cache.
        """
        await self._ensure_initialized()

        n_needed = probe.n_samples
        cache_key: Optional[str] = None
        texts: List[str] = []
        all_logprobs: List[Any] = []
        total_latency = 0.0

        # --- try cache ---
        if self._cache:
            cache_key = ResponseCache.make_cache_key(
                model=self.model,
                prompt=probe.prompt,
                system_prompt=probe.system_prompt,
                temperature=probe.temperature,
                max_tokens=probe.max_tokens,
                top_p=probe.top_p,
                stop=probe.stop,
                logprobs=probe.logprobs,
            )
            cached_count = await self._cache.get_cached_count(cache_key)
            take = min(cached_count, n_needed)
            if take > 0:
                rows = await self._cache.get_cached(cache_key, take)
                for resp_text, lp_json in rows:
                    texts.append(resp_text)
                    all_logprobs.append(
                        json.loads(lp_json) if lp_json else None
                    )
                logger.debug(
                    "Cache hit: %d/%d samples for probe %s",
                    take, n_needed, probe.probe_id,
                )

        # --- fetch remaining ---
        remaining = n_needed - len(texts)
        if remaining > 0:
            tasks = [self._call_api_once(probe) for _ in range(remaining)]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            cache_rows = []
            for r in results:
                if isinstance(r, BaseException):
                    logger.warning("API call failed for probe %s: %s", probe.probe_id, r)
                    texts.append(f"[ERROR] {r}")
                    all_logprobs.append(None)
                else:
                    text, lp, latency = r
                    texts.append(text)
                    all_logprobs.append(lp)
                    total_latency += latency
                    if cache_key:
                        cache_rows.append((
                            cache_key,
                            text,
                            json.dumps(lp) if lp else None,
                            None,
                        ))

            if self._cache and cache_rows:
                await self._cache.store_batch(cache_rows)

        has_any_lp = any(lp is not None for lp in all_logprobs)
        avg_latency = total_latency / max(remaining, 1)

        return APIResponse(
            probe_id=probe.probe_id,
            method_id=probe.method_id,
            texts=texts,
            logprobs=all_logprobs if has_any_lp else None,
            latency_ms=avg_latency,
            metadata=probe.metadata,
        )

    async def batch_query(
        self,
        probes: List[ProbeConfig],
        concurrency: Optional[int] = None,
    ) -> List[APIResponse]:
        """Query multiple probes concurrently.

        Args:
            probes: List of probe configurations.
            concurrency: Temporarily override max_concurrency for this batch.
        """
        await self._ensure_initialized()
        old_sem = None
        if concurrency is not None:
            old_sem = self._semaphore
            self._semaphore = asyncio.Semaphore(concurrency)

        try:
            tasks = [self.query(probe) for probe in probes]
            return list(await asyncio.gather(*tasks))
        finally:
            if old_sem is not None:
                self._semaphore = old_sem

    async def close(self) -> None:
        if self._cache:
            await self._cache.close()
