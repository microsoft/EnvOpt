"""CPU-only validation/construction; generated code never runs on the host."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import uuid

from .workspace import write_json
from .container_transport import rootless, remove_exited


def container_user():
    return '0:0' if rootless() else f'{os.getuid()}:{os.getgid()}'


class ConstructionUnavailable(RuntimeError):
    """No validator verdict was produced; this is not a proved semantic defect."""


def _run_validator(command, output, timeout):
    """Observe execution separately from bounded Docker metadata removal."""
    output = Path(output)
    owner = uuid.uuid4().hex
    name = 'envopt-cpu-' + owner
    command = list(command)
    command.remove('--rm')
    command[2:2] = ['--name', name, '--label', 'envopt.cpu_validation=' + owner]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout + 120)
    except BaseException as error:
        receipt = {'container': name, 'error_type': type(error).__name__,
                   'validation_timeout_seconds': timeout, 'client_timeout_seconds': timeout + 120}
        try:
            inspected = subprocess.run(['docker', 'inspect', name], capture_output=True,
                                       text=True, timeout=5)
            if inspected.returncode == 0:
                container = json.loads(inspected.stdout)[0]
                owned = (container.get('Config', {}).get('Labels') or {}).get('envopt.cpu_validation') == owner
                receipt.update(ownership_verified=owned, container_state=container['State'])
                if owned and container['State']['Running']:
                    stopped = subprocess.run(['docker', 'stop', '--time', '10', name],
                                             capture_output=True, text=True, timeout=20)
                    receipt['stop_returncode'] = stopped.returncode
            else:
                receipt['inspection_returncode'] = inspected.returncode
        except (OSError, ValueError, subprocess.TimeoutExpired) as cleanup_error:
            receipt['cancellation_error_type'] = type(cleanup_error).__name__
        write_json(output / 'container_interruption.json', receipt)
        if isinstance(error, subprocess.TimeoutExpired):
            def decoded(value):
                return value.decode(errors='replace') if isinstance(value, bytes) else (value or '')
            (output / 'execution.log').write_text(decoded(error.stdout) + decoded(error.stderr))
            raise ConstructionUnavailable(f'CPU validator client timed out; preserved evidence: {output}') from None
        raise
    finally:
        remove_exited(name, output / 'container_cleanup')


def produce(root: Path, plan: list[dict], output: Path, *, seed: int, timeout=600, bank: Path | None = None,
            programmatic_only=False, concurrency=32, interaction_checks=False, mechanical_only=False) -> dict:
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("Task construction concurrency must be positive")
    root, output = Path(root).resolve(), Path(output).resolve()
    bank = Path(bank).resolve() if bank is not None else root / "env/bank"
    if not bank.is_relative_to(root) or not bank.is_dir():
        raise ValueError("Construction bank must belong to this experiment")
    if not output.is_relative_to(root) or output == root:
        raise ValueError("Construction output must belong to this experiment")
    relative = output.relative_to(root)
    if relative.parts[0] not in ("out", "rounds"):
        raise ValueError("Construction cannot overwrite code, environments or service state")
    if output.exists():
        raise ValueError("Use a fresh candidate output directory")
    for path in (root / "code", bank):
        if not path.is_dir() or any(p.is_symlink() for p in (path, *path.rglob("*"))):
            raise ValueError("Construction inputs must be ordinary run-local files")
    output.mkdir(parents=True)
    request = root / "out/requests" / f"construct-{uuid.uuid4().hex}.json"
    write_json(request, plan)
    command = ["docker", "run", "--rm", "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=64", "--memory=2g", "--cpus=2",
        "--user", container_user(), "--workdir=/experiment",
        "--env", "PYTHONPATH=/experiment/code", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--mount", f"type=bind,src={root / 'code'},dst=/experiment/code,readonly",
        "--mount", f"type=bind,src={bank},dst=/experiment/env/bank,readonly",
        "--mount", f"type=bind,src={request},dst=/input/plan.json,readonly",
        "--mount", f"type=bind,src={output},dst=/output",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m",
        os.environ.get("ENVOPT_CPU_IMAGE", "envopt-evolver:py311"),
        "timeout", "--signal=TERM", "--kill-after=10s", str(timeout),
        "python", "-m", "generation.validate_environment",
        "--bank", "/experiment/env/bank", "--plan", "/input/plan.json",
        "--out", "/output/generated", "--seed", str(seed), "--concurrency", str(concurrency)]
    if programmatic_only:
        command.append("--programmatic-only")
    if mechanical_only:
        command.append('--mechanical-only')
    if interaction_checks:
        command.append('--interaction-checks')
        if '--user-end-protocol' in (root / 'code/generation/validate_environment.py').read_text():
            config = root / '.service/experiment_config.json'
            protocol = json.loads(config.read_text()).get('rl', {}).get('user_end_protocol', 'legacy') if config.exists() else 'legacy'
            command.extend(['--user-end-protocol', protocol])
    result = _run_validator(command, output, timeout)
    (output / "execution.log").write_text(result.stdout + result.stderr)
    report_path = output / "generated/quality.json"
    if not report_path.exists():
        raise ConstructionUnavailable(f'Construction produced no verdict (exit={result.returncode}); '
                                      f'see {output / "execution.log"}: {(result.stderr or result.stdout)[-1200:]}')
    report = json.loads(report_path.read_text())
    if result.returncode and report.get("state") == "ready":
        raise RuntimeError("Construction process failed after claiming readiness")
    return report


def verify_dataset(root, tasks, output, *, timeout=120, mechanical_only=False):
    root, tasks, output = map(lambda p: Path(p).resolve(), (root, tasks, output))
    if any(not p.is_relative_to(root / 'out') for p in (tasks, output)) or output.exists():
        raise ValueError('Final verification needs run-owned Tasks and a fresh out/ directory')
    for directory in (root / 'code', root / 'env'):
        if directory.is_symlink() or any(p.is_symlink() for p in directory.rglob('*')):
            raise ValueError('Final code/environment snapshots cannot contain symlinks')
    output.mkdir(parents=True)
    command = ['docker', 'run', '--rm', '--network=none', '--read-only', '--cap-drop=ALL',
        '--security-opt=no-new-privileges', '--pids-limit=64', '--memory=2g', '--cpus=2',
        '--user', container_user(), '--workdir=/experiment',
        '--env', 'PYTHONPATH=/experiment/code', '--env', 'PYTHONDONTWRITEBYTECODE=1',
        '--mount', f'type=bind,src={root / "code"},dst=/experiment/code,readonly',
        '--mount', f'type=bind,src={root / "env"},dst=/experiment/env,readonly',
        '--mount', f'type=bind,src={tasks},dst=/input/tasks.jsonl,readonly',
        '--mount', f'type=bind,src={output},dst=/output', '--tmpfs', '/tmp:rw,nosuid,nodev,size=256m',
        os.environ.get('ENVOPT_CPU_IMAGE', 'envopt-evolver:py311'), 'timeout', '--signal=TERM', '--kill-after=10s',
        str(timeout), 'python', '-m', 'generation.validate_environment', '--bank', '/experiment/env/bank',
        '--tasks', '/input/tasks.jsonl', '--out', '/output']
    if mechanical_only:
        command.append('--mechanical-only')
    result = _run_validator(command, output, timeout)
    (output / 'execution.log').write_text(result.stdout+result.stderr)
    if result.returncode or not (output / 'quality.json').is_file():
        raise RuntimeError(f'Frozen Task reconstruction failed; see {output / "execution.log"}')
    return json.loads((output / 'quality.json').read_text())
