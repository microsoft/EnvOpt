import json
from pathlib import Path

METHODS = {
    'envopt': dict(merge_analysis=True, linked_feedback=True, iterative_refine=True),
    'vanilla': dict(merge_analysis=False, linked_feedback=False, iterative_refine=False),
}
DEFAULTS = METHODS['envopt']
LINKED_VIEWS = ('capability_view.json', 'capability_summary.json',
                'previous_review.json', 'coverage_execution.json')


def method(profile):
    value = profile.get('evolver', {}).get('method', 'envopt')
    if value not in METHODS:
        raise ValueError('Unknown method: ' + str(value))
    return value


def resolve(value=None):
    if value is None:
        return dict(DEFAULTS)
    if value not in METHODS.values():
        raise ValueError('Unknown component setting')
    return dict(value)


def from_profile(profile):
    return dict(METHODS[method(profile)])


def profile_for(root):
    path = Path(root) / '.service/experiment_config.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def for_run(root):
    return from_profile(profile_for(root))


def native(root):
    return method(profile_for(root)) == 'vanilla'


def linked_contract(root):
    return for_run(root)['linked_feedback']
