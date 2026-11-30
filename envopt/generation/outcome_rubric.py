"""Outcome-dependent semantic credit; legacy Rubric remains unchanged."""
from copy import deepcopy
from dataclasses import dataclass, field

from .rubric import Rubric, PLANNED, validate_plan as legacy_plan, validate_contract as legacy_contract
from .scoring import Score

PROTOCOL = 'outcome_rubric_v1'


def validate_plan(value, protocol=PLANNED):
    if protocol == PLANNED:
        return legacy_plan(value)
    if protocol != PROTOCOL or not isinstance(value, dict) or set(value) != {'criteria', 'guards', 'requires'}:
        raise ValueError('Outcome rubric needs criteria, guards and requires mappings')
    legacy_plan({k: value[k] for k in ('criteria', 'guards')})
    requires = value['requires']
    if not isinstance(requires, dict) or set(requires) != set(value['criteria']):
        raise ValueError('Each auxiliary criterion needs its programmatic outcome dependencies in requires')
    for dependencies in requires.values():
        if (not isinstance(dependencies, list) or not dependencies or len(dependencies) > 8
                or any(not isinstance(k, str) or not k.strip() for k in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise ValueError('requires values must be nonempty lists of distinct programmatic component names')
    return value


def validate_contract(task, score):
    if task.sampling.get('scoring_mode') != PROTOCOL:
        return legacy_contract(task, score)
    plan = validate_plan(task.sampling.get('rubric'), PROTOCOL)
    if not isinstance(score, OutcomeRubric):
        raise ValueError('Outcome-dependent Task must return OutcomeRubric')
    semantic_guards = {k: v for k, v in score.guards.items() if isinstance(v, str)}
    if (score.criteria != plan['criteria'] or semantic_guards != plan['guards']
            or score.requires != plan['requires']):
        raise ValueError('Runtime outcome dependencies/semantic requirements differ from the Planner contract')


@dataclass(frozen=True)
class OutcomeRubric(Rubric):
    requires: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        validate_plan({'criteria': self.criteria,
                       'guards': {k: v for k, v in self.guards.items() if isinstance(v, str)},
                       'requires': self.requires}, PROTOCOL)
        if not self.components:
            raise ValueError('OutcomeRubric needs an actual programmatic result/deliverable check')
        if any(k not in self.components for values in self.requires.values() for k in values):
            raise ValueError('Auxiliary dependencies must name actual programmatic components, not other language items')

    def eligible(self):
        return {k for k, dependencies in self.requires.items()
                if all(self.components[name] == 1 for name in dependencies)}

    def resolve(self, judge, trace):
        eligible = self.eligible()
        blocked = set(self.criteria) - eligible
        active = {k: v for k, v in self.criteria.items() if k in eligible}
        components = {**self.components, **{k: False for k in blocked}}
        references = {k: v for k, v in self.references.items() if k not in blocked}
        if blocked:
            trace.setdefault('grading', []).append({'protocol': PROTOCOL,
                'skipped_criteria': sorted(blocked), 'requires': deepcopy(self.requires),
                'reason': 'Required programmatic outcome is incomplete; no auxiliary credit or judge call for these items.'})
        delegate = judge
        if judge is not None:
            class ScopedJudge:
                config = judge.config

                def json(self, purpose, instructions, context):
                    return judge.json(purpose, instructions + ' Preserve temporal and conditional scope: '
                        'a statement that no problem occurred after recovery does not deny the earlier problem. '
                        'Assess only the named deliverable or constraint; incidental commentary is not an extra criterion. '
                        'Programmatically confirmed effects remain facts; do not regrade them from narrative wording.', context)
            delegate = ScopedJudge()
        return Rubric(components=components, criteria=active, guards=self.guards,
                      weights=self.weights, references=references).resolve(delegate, trace)

    def written(self):
        return {**super().written(), 'requires': deepcopy(self.requires)}

    def bounds(self):
        eligible = self.eligible()
        def possible(value):
            return Score({**self.components, **{k: value and k in eligible for k in self.criteria}},
                         guards={k: value if isinstance(v, str) else v for k, v in self.guards.items()},
                         weights=self.weights)
        return possible(False), possible(True)
