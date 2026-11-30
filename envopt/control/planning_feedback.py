"""Small output contracts for traceable decisions and maintained experience."""
import re
import json
from pathlib import Path


def previous_plan(root, iteration):
    directory = Path(root) / 'evolve_context/iterations' / f'{iteration:03d}'
    plan = json.loads((directory / 'plan.json').read_text())
    items = {item['environment']: item for item in plan['items']}
    for path in sorted((directory / 'refills').glob('*/plan.json')):
        for item in json.loads(path.read_text())['items']:
            previous = items.get(item['environment'], {})
            items[item['environment']] = {**item, **({'expected_effect': previous['expected_effect']}
                if previous.get('expected_effect') and not item.get('expected_effect') else {})}
    return {**plan, 'items': list(items.values())}


def validate(plan, previous):
    for item in plan['items']:
        expectation = item.get('expected_effect')
        if item['action'] in ('create', 'revise') or expectation is not None:
            if not isinstance(expectation, str) or not expectation.strip() or len(expectation) > 1500:
                raise ValueError(f"{item['environment']}: expected_effect must be a concise observable hypothesis")
    reviews = plan.get('review_previous')
    if not isinstance(reviews, list):
        raise ValueError('review_previous must be a list; use [] before the first completed intervention')
    expected = {item['environment'] for item in (previous or {}).get('items', []) if item.get('expected_effect')}
    reviewed = []
    for review in reviews:
        if not isinstance(review, dict) or set(review) != {'environments', 'finding', 'next_step'}:
            raise ValueError('Each review_previous item needs only environments, finding and next_step')
        names = review['environments']
        if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
            raise ValueError('Review actual environment IDs; related interventions may share one review')
        if any(not isinstance(review[k], str) or not review[k].strip() or len(review[k]) > 1800
               for k in ('finding', 'next_step')):
            raise ValueError('Previous-intervention finding and next_step must be concise nonempty statements')
        reviewed.extend(names)
    if set(reviewed) != expected or len(reviewed) != len(set(reviewed)):
        raise ValueError('Review each previous expected_effect environment exactly once, including interventions that did not land')


def validate_experience(text, max_words=1500):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('experience.md must contain a maintained summary, not be empty')
    if len(text.split()) > max_words or len(text) > max_words * 8:
        raise ValueError(f'experience.md exceeds its summary budget ({max_words} words/{max_words*8} characters); merge redundant lessons and remove stale detail, preserving important conditions')
    if re.search(r'\b[0-9a-fA-F]{64}\b', text):
        raise ValueError('Keep code/config hashes out of experience.md; cite short iteration/case references instead')
