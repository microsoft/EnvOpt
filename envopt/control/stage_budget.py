"""Persist operational stage limits across service retries and controller restarts."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import threading
import time

from .workspace import now, write_json


class StageBudgetExhausted(TimeoutError):
    """Terminal for automatic recovery; retained evidence needs operator diagnosis."""


def fixed(run):
    path = run.root / '.service/service_retry_policy.json'
    policy = json.loads(path.read_text()) if path.is_file() else {}
    return policy.get('construction_deadline_policy') == 'fixed_v1'


def path(run, stage):
    index = run.meta['evolution']['completed']
    return run.root / '.service/stage_budgets' / f'{index:03d}-{stage}.json'


def saved(run, stage):
    source = path(run, stage)
    return json.loads(source.read_text()) if source.is_file() else None


def deadline(run, stage, seconds):
    """Called under the controller lock. Never renew a previously opened stage."""
    source = path(run, stage)
    record = saved(run, stage)
    if record is None:
        record = {'protocol': 'fixed_stage_budget_v1', 'stage': stage,
                  'iteration': run.meta['evolution']['completed'], 'at': now(),
                  'seconds': seconds, 'deadline_epoch': time.time() + seconds}
        write_json(source, record)
    value = record['deadline_epoch']
    if (record.get('protocol') != 'fixed_stage_budget_v1' or record.get('stage') != stage
            or record.get('iteration') != run.meta['evolution']['completed']
            or not isinstance(value, (int, float)) or not math.isfinite(value)):
        raise ValueError('Invalid persisted stage budget')
    remaining(value, stage)
    return value


def remaining(end, stage):
    seconds = end - time.time()
    if seconds <= 0:
        raise StageBudgetExhausted(f'{stage} deadline exhausted; no automatic renewal')
    return seconds


def check_lab_queue(run, job_id):
    """Bound lease admission, using the durable lease receipt rather than lagging job state."""
    if not job_id.isalnum():
        raise ValueError('Unsafe job identity')
    source = run.root / '.service/jobs' / f'{job_id}.json'
    job = json.loads(source.read_text())
    output = Path(job['out']).resolve()
    if job.get('id') != job_id or job.get('run') != str(run.root) or not output.is_relative_to(run.root.resolve()):
        raise ValueError('Queue observation must belong to this exact run/job')
    if job.get('state') in ('done', 'failed'):
        return
    lease = output / 'lease_acquired.json'
    if lease.is_file():
        if json.loads(lease.read_text()).get('job_id') != job_id:
            raise ValueError('Lease admission receipt belongs to a different job')
        return
    try:
        deadline(run, f'lab_queue-{job_id}', 1800)
    except StageBudgetExhausted:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'cancel.request').touch()
        raise


def evaluation_admission(run, job_id):
    """The evaluate-only recovery has no Lab polling loop to bound its queue."""
    if not fixed(run):
        return None
    if not job_id.isalnum():
        raise ValueError('Unsafe job identity')
    end = deadline(run, f'eval_queue-{job_id}', 1800)
    def cancelled():
        remaining(end, 'evaluation_lease_admission')
        return False
    return cancelled


@contextmanager
def api_scope(api, end, stage):
    """Cancel outstanding HTTP connections as well as future retries at expiry."""
    from lab.rl.execution import RequestScope
    scope = RequestScope()
    scope.begin(remaining(end, stage))
    previous = getattr(api, 'request_scope', None)
    api.request_scope = scope
    timer = threading.Timer(remaining(end, stage), scope.cancel)
    timer.daemon = True
    timer.start()
    try:
        yield scope
        remaining(end, stage)
    except Exception:
        remaining(end, stage)  # Promote expiry to the non-retryable stage error.
        raise
    finally:
        timer.cancel()
        scope.cancel()
        api.request_scope = previous
