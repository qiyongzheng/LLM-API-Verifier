"""Utility for dynamically loading external adapter plugins."""

import importlib.util
import os
import sys
from pathlib import Path

from ..methods.base import BaseMethod


def load_adapter(adapter_path: str, **kwargs) -> BaseMethod:
    """Dynamically load an adapter.py and call its create_method()."""
    path = Path(adapter_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Adapter not found: {path}")

    # Add both parent and grandparent to sys.path.
    # Parent allows sibling-file imports; grandparent allows package imports
    for ancestor in [str(path.parent), str(path.parent.parent)]:
        if ancestor not in sys.path:
            sys.path.insert(0, ancestor)

    module_name = f"_adapter_{path.stem}_{id(path)}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "create_method"):
        raise AttributeError(
            f"Adapter {path.name} must expose a 'create_method(**kwargs) -> BaseMethod' function"
        )

    method = module.create_method(**kwargs)
    if not isinstance(method, BaseMethod):
        raise TypeError(
            f"create_method() in {path.name} must return a BaseMethod instance, got {type(method)}"
        )
    return method
