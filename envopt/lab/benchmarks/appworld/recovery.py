"""Retain official completed verdicts, including policy failures, within one repeat."""
import hashlib
import json
from pathlib import Path


def fingerprint(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CaseCache:
    def __init__(self, directory, binding):
        self.root = Path(directory).resolve()
        self.path = self.root / 'appworld_completed_cases.json'
        self.value = {'binding': binding, 'cases': {}}
        if self.path.exists():
            self.value = json.loads(self.path.read_text())
            if self.value['binding'] != binding:
                raise ValueError('AppWorld case reuse requires the identical checkpoint, repeat and protocol')
        else:
            self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.value, indent=2))
        temporary.replace(self.path)

    def begin(self, output):
        """Bind a native attempt before spawning workers, including crash remnants."""
        path = Path(output) / 'cache_binding.json'
        if not path.resolve().is_relative_to(self.root):
            raise ValueError('Native attempt must belong to this evaluation repeat')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.value['binding'], indent=2))
        temporary.replace(path)

    def recover(self, tasks):
        """Adopt completed records even if the parent died before cache commit."""
        allowed = {t['id']: t['split'] for t in tasks}
        for binding in sorted(self.root.glob('**/appworld/attempt_*/cache_binding.json')):
            if json.loads(binding.read_text()) != self.value['binding']:
                raise ValueError('Native attempt binding differs from the retained repeat')
            attempted = json.loads((binding.parent / 'tasks.json').read_text())
            if any(allowed.get(t['id']) != t['split'] for t in attempted):
                raise ValueError('Native attempt includes tasks outside this repeat')
            self.collect(binding.parent, attempted)
        return self.records(tasks)

    def records(self, tasks):
        from .adapter import normalize_case
        allowed = {t['id']: t['split'] for t in tasks}
        records = {}
        for identity, receipt in self.value['cases'].items():
            path = Path(receipt['path'])
            if (identity not in allowed or not path.resolve().is_relative_to(self.root)
                    or path.is_symlink() or fingerprint(path) != receipt['sha256']):
                raise ValueError('Retained AppWorld case identity/content changed')
            row = json.loads(path.read_text())
            if row.get('id') != identity or row.get('category') != allowed[identity]:
                raise ValueError('Retained AppWorld task differs from the selected split')
            normalize_case(row)  # Complete official verdict, never infrastructure zero.
            records[identity] = path
        return records

    def collect(self, output, tasks):
        from .adapter import normalize_case
        for task in tasks:
            path = Path(output) / 'cases' / task['id'] / 'record.json'
            if not path.is_file():
                continue
            row = json.loads(path.read_text())
            if row.get('state') != 'done':
                continue
            if row.get('id') != task['id'] or row.get('category') != task['split']:
                raise ValueError('AppWorld native output changed task identity')
            normalize_case(row)
            receipt = {'path': str(path.resolve()), 'sha256': fingerprint(path)}
            previous = self.value['cases'].get(task['id'])
            if previous is not None and previous != receipt:
                raise ValueError('Ambiguous/changed completed AppWorld task; never choose a favorable resample')
            self.value['cases'][task['id']] = receipt
        self._save()
