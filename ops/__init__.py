"""Registry for target LLM decode operations."""

import importlib

AVAILABLE_OPS = ("rmsnorm", "swiglu", "w4a16")


def get_op(name: str):
    """Lazily import and return an op specification module by name."""
    if name not in AVAILABLE_OPS:
        raise ValueError(f"Unknown op '{name}'. Expected one of: {AVAILABLE_OPS}")
    return importlib.import_module(f"ops.{name}")
