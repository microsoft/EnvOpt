"""Minimal benchmark adapter contract shared by every evaluation backend."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class EvalCase:
    """One evaluated case with a lossless structured trajectory.

    ``messages`` and ``tools`` are the pair the run gave the model, and the
    same pair a `TrainingSample` carries: what a chat template renders, with
    the tools in the leading system block.

    ``tools`` contains deduplicated actually presented definitions, not proof
    that all tools were available at every step. Recorded changes may be stored
    under ``bench_specific``. None means unrecorded; [] means genuinely empty.
    """

    case_id: str
    benchmark: str
    category: str
    reward: float
    termination: str
    trajectory: str
    n_messages: int = 0
    user_request: str = ""
    bench_specific: dict = field(default_factory=dict)
    passed: Optional[bool] = None
    messages: list = field(default_factory=list)
    tools: Optional[list] = None
    stats: dict = field(default_factory=dict)
    repeat_index: Optional[int] = None
    record_id: str = ""

    @property
    def failed(self) -> bool:
        if self.passed is not None:
            return not self.passed
        return self.reward < 1.0 - 1e-6

    def to_dict(self) -> dict:
        row = asdict(self)
        for message in row['messages']:
            if isinstance(message, dict) and message.get('role') == 'assistant':
                message.pop('reasoning_content', None)
                message.pop('reasoning', None)
        return {**row, "tools_recorded": self.tools is not None}

    def to_failure_dict(self) -> dict:
        """Legacy failed-case sidecar shape, kept as a stable projection."""
        return {
            "case_id": self.case_id,
            "benchmark": self.benchmark,
            "category": self.category,
            "reward": self.reward,
            "termination": self.termination,
            "trajectory": self.trajectory,
            "n_messages": self.n_messages,
            "user_request": self.user_request,
            "bench_specific": self.bench_specific,
        }

    def to_analyzer_case(self) -> dict:
        """Shape consumed by ``evolution.failure_analyzer``."""
        return {
            "id": self.case_id,
            "domain": self.category,
            "task_id": self.case_id.split(":", 1)[-1],
            "reward": self.reward,
            "termination": self.termination,
            "trajectory": self.trajectory,
            "n_messages": self.n_messages,
        }


@dataclass
class EvalResult:
    """Normalized result of one complete benchmark evaluation."""

    metrics: dict
    totals: dict = field(default_factory=dict)
    cases: list[EvalCase] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def failed_cases(self) -> list[EvalCase]:
        return [case for case in self.cases if case.failed]

    def to_dict(self) -> dict:
        """Serialize normalized data while retaining native summary extras."""
        return {
            "metrics": self.metrics,
            "totals": self.totals,
            "cases": [case.to_dict() for case in self.cases],
            "failed_cases": [case.to_failure_dict() for case in self.failed_cases],
            **({
                key: value for key, value in self.raw.items()
                if key not in ("metrics", "totals", "cases", "failed_cases")
            }),
        }


class BenchmarkAdapter(ABC):
    """Run one benchmark and normalize its native artifacts."""

    name: str = "benchmark"

    @abstractmethod
    def run_eval(self, server, checkpoint: Path, eval_dir: Path,
                 log_dir: Path, cfg: dict,
                 task_ids: Optional[dict] = None) -> EvalResult:
        raise NotImplementedError

    @abstractmethod
    def load_or_create_split(self, splits_dir: Path, cfg: dict,
                             seed: int) -> tuple[dict, dict]:
        """Return deterministic ``(eval_split, test_split)`` mappings."""
        raise NotImplementedError

    def private_paths(self, cfg: dict) -> list[Path]:
        """Controller-only native inputs that must not enter Evolver workspace."""
        return []

    def with_private_paths(self, cfg: dict, paths: list[Path]) -> dict:
        """Return adapter config bound to staged controller-private inputs."""
        if paths:
            raise ValueError(f"{self.name} does not accept private input paths")
        return dict(cfg)


CASES_SIDECAR_NAME = "eval_cases.json"


def write_eval_cases(eval_dir: Path, cases: list[EvalCase | dict]) -> Path:
    """Persist the all-case fact source for downstream consumers."""
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows = [case.to_dict() if isinstance(case, EvalCase) else case
            for case in cases]
    path = eval_dir / CASES_SIDECAR_NAME
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
    return path


def read_eval_cases(eval_dir: Path) -> Optional[list[dict]]:
    """Read normalized all-case records, or ``None`` when absent/invalid."""
    path = Path(eval_dir) / CASES_SIDECAR_NAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, list) else None
