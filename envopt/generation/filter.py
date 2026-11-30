"""Post-processing: which tasks are worth keeping, and which of their traces.

Two decisions, both explicit and both on the ledger. This layer can be evolved
-- what broke before was not that it changed, it was that nobody could see how
much it cut.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from generation.core import Trace


class Filter:
    WHY = ""
    name = ""

    def __init__(self, cfg):
        self.cfg = cfg

    def band(self, won: int, k: int) -> str:
        """The one definition of the difficulty band. Filters classify against it,
        so the ledger and the filter cannot disagree about what a task was."""
        if won <= self.cfg.dead:
            return "dead"
        if won >= k - self.cfg.mastered:
            return "mastered"
        return "learn"

    def keep_task(self, won: int, k: int) -> bool:
        raise NotImplementedError

    def keep_traces(self, won: list[Trace], task) -> list[Trace]:
        raise NotImplementedError


class Band(Filter):
    """Pass rate inside the band, and one trace per distinct call sequence."""

    WHY = "0 of k is unharvestable, k of k has no gradient; the middle is what teaches"
    name = "band"

    def keep_task(self, won, k):
        return self.band(won, k) == "learn"

    def keep_traces(self, won, task):
        """One trace per distinct call sequence -- the shortest one.

        The sequence is what the episode *did*; the length is how much talking
        it took to get there. Keeping the first arrival of each sequence kept
        those two confounded, and the student is a 4B model whose successful
        rollouts wander: measured on the telecom corpus, 42% of its speaking
        turns produced no action from the person -- asking permission before a
        diagnostic step, narrating menus the person has no screen for,
        announcing the problem fixed before it was. Sorting by length first
        changes nothing about which sequences are represented and drops the
        detours around them.
        """
        seen, out = set(), []
        for t in sorted(won, key=lambda t: len(t.messages)):
            if (key := t.key()) not in seen:
                seen.add(key)
                out.append(t)
        return out


class All(Filter):
    """Everything that was solved. The baseline to measure the others against."""

    WHY = "no selection at all"
    name = "all"

    def keep_task(self, won, k):
        return won > 0

    def keep_traces(self, won, task):
        return won


def load(name: str, cfg, root: str | Path | None = None) -> Filter:
    for cls in (Band, All):
        if cls.name == name:
            return cls(cfg)
    path = Path(root or Path(__file__).parent / "filters") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"filter_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for obj in vars(mod).values():
        if isinstance(obj, type) and issubclass(obj, Filter) and obj.__module__ == mod.__name__:
            obj.name = name
            return obj(cfg)
    raise KeyError(f"no filter {name!r}")
