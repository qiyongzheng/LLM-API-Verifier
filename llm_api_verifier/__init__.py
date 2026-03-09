"""LLM Fingerprint — Black-box LLM Fingerprinting Framework.

A modular, extensible framework for detecting the true identity of
black-box LLM APIs. Detection methods are external plugins loaded
at runtime via adapter files.
"""

from .client import APIResponse, ProbeConfig, UnifiedLLMClient
from .core import (
    FingerprintOrchestrator,
    FusionStrategy,
    OrchestratorResult,
    WeightedAverageFusion,
)
from .methods import BaseMethod

from .utils.loader import load_adapter

__version__ = "0.2.0"

__all__ = [
    # Client
    "UnifiedLLMClient",
    "ProbeConfig",
    "APIResponse",
    # Core
    "FingerprintOrchestrator",
    "OrchestratorResult",
    "FusionStrategy",
    "WeightedAverageFusion",
    # Methods
    "BaseMethod",
    "load_adapter",
]
