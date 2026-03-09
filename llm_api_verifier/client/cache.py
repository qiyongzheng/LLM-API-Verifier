"""Local SQLite response cache.

Design principle — NO determinism assumption:
    Regardless of temperature (including 0.0), every API call result is stored
    as an *independent sample*.  When a ProbeConfig requests ``n_samples``,
    the cache checks how many samples already exist for that
    (prompt, system_prompt, sampling_params) combination:

    * existing >= n_samples  →  return first n_samples rows
    * existing <  n_samples  →  caller must fetch the shortfall, store new rows

    This avoids the fragile assumption that temperature=0 implies identical
    responses across calls (which may not hold due to batching, quantisation,
    provider-side randomness, or API version drift).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import aiosqlite


class ResponseCache:
    """Async SQLite cache for LLM API responses."""

    def __init__(self, db_path: str = "./cache/fingerprint_cache.db"):
        self._db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self._db_path)), exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS responses (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                cache_key   TEXT    NOT NULL,
                response_text TEXT  NOT NULL,
                logprobs    TEXT,
                created_at  REAL   NOT NULL,
                metadata    TEXT
            )
            """
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_cache_key ON responses(cache_key)"
        )
        await self._db.commit()

    # ------------------------------------------------------------------
    # Cache key
    # ------------------------------------------------------------------

    @staticmethod
    def make_cache_key(
        model: str,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
        top_p: float,
        stop: Optional[List[str]] = None,
        logprobs: Optional[int] = None,
    ) -> str:
        """Deterministic hash of query configuration (excluding n_samples)."""
        raw = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "system_prompt": system_prompt or "",
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "stop": stop,
                "logprobs": logprobs,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_cached_count(self, cache_key: str) -> int:
        assert self._db is not None
        async with self._db.execute(
            "SELECT COUNT(*) FROM responses WHERE cache_key = ?", (cache_key,)
        ) as cursor:
            row = await cursor.fetchone()
            return row[0] if row else 0

    async def get_cached(
        self, cache_key: str, limit: int
    ) -> List[Tuple[str, Optional[str]]]:
        """Return up to *limit* cached ``(response_text, logprobs_json)`` rows."""
        assert self._db is not None
        async with self._db.execute(
            "SELECT response_text, logprobs FROM responses "
            "WHERE cache_key = ? ORDER BY id LIMIT ?",
            (cache_key, limit),
        ) as cursor:
            return await cursor.fetchall()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def store(
        self,
        cache_key: str,
        response_text: str,
        logprobs: Optional[str] = None,
        metadata: Optional[str] = None,
    ) -> None:
        assert self._db is not None
        await self._db.execute(
            "INSERT INTO responses "
            "(cache_key, response_text, logprobs, created_at, metadata) "
            "VALUES (?, ?, ?, ?, ?)",
            (cache_key, response_text, logprobs, time.time(), metadata),
        )
        await self._db.commit()

    async def store_batch(
        self,
        rows: List[Tuple[str, str, Optional[str], Optional[str]]],
    ) -> None:
        """Bulk insert: each tuple is (cache_key, response_text, logprobs, metadata)."""
        assert self._db is not None
        await self._db.executemany(
            "INSERT INTO responses "
            "(cache_key, response_text, logprobs, created_at, metadata) "
            "VALUES (?, ?, ?, ?, ?)",
            [(ck, rt, lp, time.time(), md) for ck, rt, lp, md in rows],
        )
        await self._db.commit()

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def clear(self, cache_key: Optional[str] = None) -> int:
        """Delete cached entries.  Returns number of rows deleted."""
        assert self._db is not None
        if cache_key:
            cursor = await self._db.execute(
                "DELETE FROM responses WHERE cache_key = ?", (cache_key,)
            )
        else:
            cursor = await self._db.execute("DELETE FROM responses")
        await self._db.commit()
        return cursor.rowcount

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None
