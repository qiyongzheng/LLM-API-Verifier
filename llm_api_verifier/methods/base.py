"""Abstract base class for all fingerprinting methods (adapter protocol).

Writing an adapter for a new detection method
==============================================

1. Create an ``adapter.py`` in your method's code directory.

2. Define a class that inherits from ``BaseMethod``.

3. Implement ``get_probes()`` -- return a list of ``ProbeConfig`` objects
   describing what queries to send to the target API.

4. Implement ``evaluate(responses)`` -- receive the API responses, perform
   local computation, and return a ``Dict[str, float]`` mapping model names
   to probabilities (should sum to ~1.0).

5. Expose a factory function at module level::

       def create_method(**kwargs) -> BaseMethod:
           return MyMethod(**kwargs)

6. Users invoke the framework with ``--method path/to/adapter.py``.

Lazy-loading guideline
----------------------
If your method depends on heavy local models (e.g. PyTorch, sentence-
transformers), do NOT load them in ``__init__``.  Store paths and load on
first call to ``evaluate()`` using a guard flag.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from ..client.models import APIResponse, ProbeConfig


class BaseMethod(ABC):
    """Abstract base for a fingerprinting detection method.

    Attributes:
        name: Unique identifier used for probe routing and result reporting.
    """

    def __init__(self, name: str, **kwargs: Any):
        self.name = name

    @abstractmethod
    async def get_probes(self) -> List[ProbeConfig]:
        """Return probe configurations to be sent to the target API.

        Each ``ProbeConfig`` may specify its own temperature, n_samples, etc.
        The orchestrator's client layer will execute all probes asynchronously.
        """

    @abstractmethod
    async def evaluate(self, responses: List[APIResponse]) -> Dict[str, float]:
        """Evaluate API responses and return a probability distribution.

        Args:
            responses: API responses matched by ``probe_id`` / ``method_id``.

        Returns:
            A dictionary ``{model_name: probability}`` that sums to ~1.0.
            The set of model names is determined entirely by the method itself
            (e.g. from its pre-trained model's label map).
        """
