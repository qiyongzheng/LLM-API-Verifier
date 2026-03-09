"""Fingerprint detection orchestrator — the central coordination engine.

Workflow
--------
1. Collect ``ProbeConfig`` lists from every registered ``BaseMethod``.
2. Batch-query the target API via ``UnifiedLLMClient``.
3. Route ``APIResponse`` objects back to their originating methods.
4. Run each method's ``evaluate()`` in parallel to obtain per-method
   probability distributions.
5. Fuse all distributions into a single global prediction using the
   configured ``FusionStrategy``.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..client.llm_client import UnifiedLLMClient
from ..client.models import APIResponse, ProbeConfig
from ..methods.base import BaseMethod
from .fusion import FusionStrategy

logger = logging.getLogger(__name__)


@dataclass
class OrchestratorResult:
    """Holds per-method and fused probability distributions."""

    per_method: Dict[str, Dict[str, float]]
    final: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def top_k(self, k: int = 5) -> List[Tuple[str, float]]:
        """Return the *k* most likely candidate models."""
        return sorted(self.final.items(), key=lambda x: x[1], reverse=True)[:k]

    def predicted_model(self) -> str:
        """Return the single most likely candidate model name."""
        return max(self.final, key=self.final.get)  # type: ignore[arg-type]

    def summary(self) -> str:
        lines = ["========== Fingerprint Detection Result =========="]
        lines.append(f"  Predicted model : {self.predicted_model()}")
        lines.append(
            f"  Confidence      : {self.final[self.predicted_model()]:.4f}"
        )
        lines.append("")
        lines.append("  --- Per-method distributions ---")
        for method_name, dist in self.per_method.items():
            top = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:3]
            top_str = ", ".join(f"{m}={p:.3f}" for m, p in top)
            lines.append(f"  [{method_name}] top-3: {top_str}")
        lines.append("")
        lines.append("  --- Fused distribution ---")
        for m, p in self.top_k(10):
            bar = "█" * int(p * 40)
            lines.append(f"  {m:30s} {p:.4f} {bar}")
        lines.append("=" * 50)
        return "\n".join(lines)


class FingerprintOrchestrator:
    """Central hub that coordinates methods, queries, and fusion.

    Args:
        client: Unified LLM client configured for the target API.
        fusion: Strategy for combining per-method distributions.
        method_weights: Optional ``{method_name: weight}`` for the fusion.
            Methods not listed default to weight 1.0.
    """

    def __init__(
        self,
        client: UnifiedLLMClient,
        fusion: FusionStrategy,
        method_weights: Optional[Dict[str, float]] = None,
    ):
        self._client = client
        self._fusion = fusion
        self._method_weights = method_weights or {}
        self._methods: List[BaseMethod] = []

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_method(self, method: BaseMethod) -> None:
        self._methods.append(method)
        logger.info("Registered method: %s", method.name)

    @property
    def methods(self) -> List[BaseMethod]:
        return list(self._methods)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def run(self) -> OrchestratorResult:
        """Execute the full fingerprinting pipeline.

        Returns:
            ``OrchestratorResult`` containing per-method and fused results.

        Raises:
            ValueError: If no methods have been registered.
        """
        if not self._methods:
            raise ValueError("No methods registered — call register_method() first")

        # Phase 1 — collect probes
        logger.info("Phase 1/4: Collecting probes from %d method(s)", len(self._methods))
        all_probes: List[ProbeConfig] = []
        for method in self._methods:
            probes = await method.get_probes()
            for p in probes:
                p.method_id = method.name
            all_probes.extend(probes)
            logger.info("  [%s] %d probe(s)", method.name, len(probes))
        logger.info("  Total probes: %d", len(all_probes))

        # Phase 2 — batch query
        logger.info("Phase 2/4: Querying target API")
        all_responses: List[APIResponse] = await self._client.batch_query(all_probes)
        logger.info("  Received %d response(s)", len(all_responses))

        # Phase 3 — route and evaluate
        logger.info("Phase 3/4: Evaluating responses")
        grouped: Dict[str, List[APIResponse]] = defaultdict(list)
        for resp in all_responses:
            grouped[resp.method_id].append(resp)

        eval_tasks = [
            method.evaluate(grouped[method.name]) for method in self._methods
        ]
        method_results: List[Dict[str, float]] = list(
            await asyncio.gather(*eval_tasks)
        )

        per_method: Dict[str, Dict[str, float]] = {}
        for method, result in zip(self._methods, method_results):
            per_method[method.name] = result
            top3 = sorted(result.items(), key=lambda x: x[1], reverse=True)[:3]
            logger.info(
                "  [%s] top-3: %s",
                method.name,
                ", ".join(f"{m}={p:.3f}" for m, p in top3),
            )

        # Phase 4 — fuse
        logger.info("Phase 4/4: Fusing %d distribution(s)", len(method_results))
        weights = [
            self._method_weights.get(m.name, 1.0) for m in self._methods
        ]
        final = self._fusion.fuse(method_results, weights)

        result = OrchestratorResult(per_method=per_method, final=final)
        logger.info("Prediction: %s (p=%.4f)",
                     result.predicted_model(),
                     result.final[result.predicted_model()])
        return result
