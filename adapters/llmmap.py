"""LLMmap adapter — bridges the original LLMmap codebase to the fingerprinting framework.

Usage:
    python cli.py --method "adapters/llmmap.py" ...

This adapter loads the pre-trained LLMmap model, sends its behavioural
probes through the framework's unified API client, and converts the
inference output (distances or probabilities) into a normalised probability
distribution over all models known to the LLMmap checkpoint.
"""

from __future__ import annotations

import os
import sys
import uuid
from typing import Any, Dict, List

import numpy as np

# Ensure the LLMmap package is importable
_this_dir = os.path.dirname(os.path.abspath(__file__))
_code_dir = os.path.dirname(_this_dir)

# Find LLMmap external codebase in likely locations
_llmmap_paths = [
    os.environ.get("LLMMAP_PATH", ""),                   # 1. Custom ENV path
    os.path.join(_code_dir, "LLMmap"),                   # 2. Sub-directory (code/LLMmap)
    os.path.join(os.path.dirname(_code_dir), "LLMmap"),  # 3. Sibling directory (../LLMmap)
]

_llmmap_root = None
for path in _llmmap_paths:
    if path and os.path.isdir(path) and os.path.isfile(os.path.join(path, "LLMmap", "inference.py")):
        _llmmap_root = path
        break

if _llmmap_root is None:
    raise RuntimeError(
        "Could not find the external 'LLMmap' repository. "
        "Please clone it into the same directory as LLM-API-Verifier, "
        "or inside the LLM-API-Verifier directory, or set the LLMMAP_PATH environment variable."
    )

if _llmmap_root not in sys.path:
    sys.path.insert(0, _llmmap_root)

from llm_api_verifier.methods.base import BaseMethod
from llm_api_verifier.client.models import APIResponse, ProbeConfig

DEFAULT_MODEL_DIR = os.path.join(_llmmap_root, "data", "pretrained_models", "default")


class LLMmapMethod(BaseMethod):
    """Behavioural-trace fingerprinting using the real LLMmap model."""

    def __init__(
        self,
        model_dir: str = DEFAULT_MODEL_DIR,
        device: str = "cpu",
        max_tokens: int = 4096,
        softmax_temperature: float = 0.5,
        **kwargs: Any,
    ):
        super().__init__(name="llmmap")
        self._model_dir = model_dir
        self._device = device
        self._max_tokens = max_tokens
        self._softmax_temp = softmax_temperature

        self._inf = None
        self._conf = None
        self._queries: List[str] = []

    def _ensure_model_loaded(self) -> None:
        if self._inf is not None:
            return

        from LLMmap.inference import load_LLMmap
        import torch

        # Monkey-patch torch.load to enforce map_location for the pretrained model
        original_torch_load = torch.load
        
        def patched_torch_load(*args, **kwargs):
            if "map_location" not in kwargs:
                kwargs["map_location"] = self._device
            return original_torch_load(*args, **kwargs)
            
        torch.load = patched_torch_load
        try:
            self._conf, self._inf = load_LLMmap(self._model_dir, device=self._device)
        finally:
            torch.load = original_torch_load

        self._queries = self._conf.get("queries", [])

    async def get_probes(self) -> List[ProbeConfig]:
        self._ensure_model_loaded()

        probes: List[ProbeConfig] = []
        for i, q in enumerate(self._queries):
            probes.append(
                ProbeConfig(
                    prompt=q,
                    temperature=0.0,
                    max_tokens=self._max_tokens,
                    n_samples=1,
                    probe_id=f"llmmap_{i}_{uuid.uuid4().hex[:8]}",
                    metadata={"query_index": i},
                )
            )
        return probes

    async def evaluate(self, responses: List[APIResponse]) -> Dict[str, float]:
        self._ensure_model_loaded()

        sorted_responses = sorted(
            responses, key=lambda r: r.metadata.get("query_index", 0)
        )

        answers: List[str] = []
        for resp in sorted_responses:
            answers.append(" ".join(resp.texts))

        result = self._inf(answers)

        probabilities: Dict[str, float] = {}

        if self._conf.get("is_open", False):
            # Open-set: result is a distance array — convert via negative softmax
            distances = np.asarray(result, dtype=np.float64)
            neg = -distances / self._softmax_temp
            neg -= np.max(neg)
            exp_vals = np.exp(neg)
            probs = exp_vals / np.sum(exp_vals)

            for i, p in enumerate(probs):
                model_name = self._inf.label_map.get(i, f"unknown_{i}")
                probabilities[model_name] = float(p)
        else:
            # Closed-set: result is already a probability array
            for i, p in enumerate(result):
                model_name = self._inf.label_map.get(i, f"unknown_{i}")
                probabilities[model_name] = float(p)

        return probabilities


def create_method(**kwargs) -> BaseMethod:
    """Factory function called by the framework CLI."""
    return LLMmapMethod(**kwargs)
