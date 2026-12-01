"""Benchmark adapter registry."""
from __future__ import annotations

from .base import BenchmarkAdapter


def get_adapter(name: str) -> BenchmarkAdapter:
    if name in ("tau2", "tau2_bench"):
        from .tau2.adapter import Tau2Adapter
        return Tau2Adapter()
    if name == "bfcl":
        from .bfcl.adapter import BfclAdapter
        return BfclAdapter()
    if name == "appworld":
        from .appworld.adapter import AppWorldAdapter
        return AppWorldAdapter()
    raise ValueError(f"unknown benchmark {name!r}; registered: tau2_bench, bfcl, appworld")
