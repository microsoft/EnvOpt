"""Every knob, in one place.

Anything that changes what a run produces lives here and nowhere else. A
constant sitting in a module is a knob nobody knows exists.

Not here on purpose: a scene's own constants (`late_tool.APPEARS_AT`,
`confirm_before_write.WORDS`). A scene that reveals the tool on turn 2 is a
different scene from one that reveals it on turn 5 -- editing that file is the
unit of change, and pulling it out would hide that.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    model:    str = "gpt-6.1-terra"  # Responses via the local compatibility adapter
    student:  str = ""                # the model being trained; "" = same as model
    user_model: str = "gpt-6.1-terra"  # independent user simulator
    judge_model: str = "gpt-6.1-terra" # optional semantic task scoring
    judge_temperature: float = 0.0
    judge_reasoning: str = "none"
    user_base_url: str = ""           # "" = same hosts as the proposer
    base_url: str = ""                # "" = $ENVOPT_BASE_URL / local adapter :8812
    api_key:  str = ""                # several hosts may be given comma-separated
    api_version: str = ""             # legacy config field; proxy owns API versions
    student_base_url: str = ""        # "" = same endpoint as the proposer
    student_api_key:  str = ""

    k:       int = 8                  # rollouts per task; the band is measured over these
    budget:  int = 150                # proposals per scene before giving up on the order
    workers: int = 8                  # concurrent rollouts
    batch:   int = 6                  # proposals written and vetted at once
    scene_parameters: dict = field(default_factory=dict)

    max_turns: int = 24               # an agent turn or a person turn, both count
    stop_on_output_limit: bool = False

    hint:     bool = False            # brief the student once on the tasks it drew blank on
    dead:     int = 0                 # won <= dead      -> unharvestable
    mastered: int = 1                 # won >= k-mastered -> already known

    longest_solve: int = 14           # a reference longer than this is not a task
    retries: int = 2                  # the reference gets the same recovery the student gets
    recover: bool = True              # the goal must imply the change an independent reader predicts

    rows_shown:   int = 8             # rows per table the proposer sees of the live state

    temperature:      float = 1.0
    user_temperature: float = 0.0
    user_reasoning: str = "none"
    timeout:          int   = 180
    tries:            int   = 3       # transport attempts; also bounds empty user replies; other 4xx stop
    max_tokens: int = 16384           # output budget, including behind a proxy
    output_budget_protocol: str = 'legacy'
    user_end_protocol: str = 'legacy'
    reasoning:  str = "medium"        # reasoning-model proposer; independent of user

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if not path:
            return cls()
        text = Path(path).read_text()
        if str(path).endswith((".yaml", ".yml")):
            import yaml
            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise KeyError(f"unknown config key(s): {sorted(unknown)}")
        return cls(**raw)

    def merge(self, **overrides) -> "Config":
        """Command-line wins over the file, and only where it was given."""
        given = {k: v for k, v in overrides.items() if v is not None and v != ""}
        return Config(**{**asdict(self), **given})

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))
