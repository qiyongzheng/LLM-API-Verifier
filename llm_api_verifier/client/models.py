"""Data models for the unified LLM client layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ProbeConfig:
    """Configuration for a single probe request sent to the target API.

    Attributes:
        prompt: The user-facing prompt text.
        system_prompt: Optional system prompt prepended to the conversation.
        temperature: Sampling temperature. NOTE: even at 0.0 we do NOT assume
            deterministic outputs — the cache treats every temperature uniformly
            and always stores individual samples.
        max_tokens: Maximum tokens to generate per sample.
        top_p: Nucleus sampling parameter.
        n_samples: Number of independent samples to collect for this probe.
            The client will issue n_samples separate API calls (or reuse cached
            samples up to this count) regardless of temperature.
        stop: Optional stop sequences.
        logprobs: If set, request top-k log-probabilities from the API.
        method_id: Which Method this probe belongs to (set by orchestrator).
        probe_id: Unique identifier for routing responses back to the method.
        metadata: Arbitrary key-value pairs carried through to APIResponse.
    """

    prompt: str
    system_prompt: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 256
    top_p: float = 1.0
    n_samples: int = 1
    stop: Optional[List[str]] = None
    logprobs: Optional[int] = None
    method_id: str = ""
    probe_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class APIResponse:
    """Response collected from the target API for one probe.

    Attributes:
        probe_id: Matches the originating ProbeConfig.probe_id.
        method_id: Matches the originating ProbeConfig.method_id.
        texts: All n_samples collected response texts.
        logprobs: Per-sample log-probability data (None if not requested).
        latency_ms: Average per-call latency in milliseconds.
        metadata: Carried over from ProbeConfig.metadata.
    """

    probe_id: str
    method_id: str
    texts: List[str]
    logprobs: Optional[List[Any]] = None
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Convenience: first sample text."""
        return self.texts[0] if self.texts else ""

    @property
    def n_samples(self) -> int:
        return len(self.texts)
