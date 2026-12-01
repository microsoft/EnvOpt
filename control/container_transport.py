"""Private loopback transport for isolated Docker author sessions.

Each session receives only Unix sockets for its API and callback endpoints.
No host network, credentials, Docker socket or public listener is exposed.
This file also runs as the container-side TCP-to-Unix relay.
"""
from contextlib import contextmanager
from functools import lru_cache
import http.client
import json
import os
from pathlib import Path
import select
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from urllib.parse import urlparse


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        target = self.server.target
        family = socket.AF_UNIX if isinstance(target, str) else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as peer:
            peer.settimeout(30)
            peer.connect(target)
            peer.settimeout(None)
            active = [self.request, peer]
            while active and not self.server.stopping.is_set():
                ready, _, _ = select.select(active, [], [], 1)
                for source in ready:
                    destination = peer if source is self.request else self.request
                    block = source.recv(65536)
                    if block:
                        destination.sendall(block)
                    else:
                        active.remove(source)
                        try:
                            destination.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass


@contextmanager
def listening(server, target):
    server.target = target
    server.stopping = threading.Event()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.stopping.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class _DockerUnixConnection(http.client.HTTPConnection):
    def __init__(self, path, *, timeout):
        super().__init__('localhost', timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def _docker_security_options():
    endpoint = os.environ.get('DOCKER_HOST', '')
    if endpoint.startswith('unix://') and not os.environ.get('DOCKER_CONTEXT'):
        connection = _DockerUnixConnection(endpoint[7:], timeout=15)
        try:
            connection.request('GET', '/info')
            response = connection.getresponse()
            payload = response.read(1024 * 1024 + 1)
            if response.status != 200 or len(payload) > 1024 * 1024:
                raise ValueError('Docker capability query returned an invalid response')
            options = json.loads(payload).get('SecurityOptions')
        finally:
            connection.close()
    else:
        result = subprocess.run(['docker', 'info', '--format', '{{json .SecurityOptions}}'],
                                capture_output=True, text=True, check=True, timeout=15)
        options = json.loads(result.stdout)
    if not isinstance(options, list) or any(not isinstance(value, str) for value in options):
        raise ValueError('Docker capability query requires a SecurityOptions list')
    return options


@lru_cache(maxsize=1)
def rootless():
    for attempt in range(3):
        try:
            return 'name=rootless' in _docker_security_options()
        except (subprocess.TimeoutExpired, TimeoutError, OSError, http.client.HTTPException):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def remove_exited(name, directory):
    """Bound cleanup of one owned stopped container; preserve any pending removal."""
    receipt = {'container': name, 'checked_epoch': time.time()}
    try:
        inspected = subprocess.run(['docker', 'inspect', '--format', '{{json .State}}', name],
                                   capture_output=True, text=True, timeout=5)
        if inspected.returncode:
            receipt['state'] = 'absent' if 'No such' in inspected.stderr else 'inspection_failed'
        else:
            state = json.loads(inspected.stdout)
            receipt['container_state'] = state
            if state['Running'] or state['Pid']:
                receipt['state'] = 'retained_running'
            else:
                removed = subprocess.run(['docker', 'rm', name], capture_output=True,
                                         text=True, timeout=15)
                receipt.update(state='removed' if removed.returncode == 0 else 'removal_pending',
                               removal_returncode=removed.returncode)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        receipt.update(state='cleanup_pending', error_type=type(error).__name__)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    (directory / (name + '.json')).write_text(json.dumps(receipt, indent=2))
    if receipt['state'] not in ('removed', 'absent'):
        print(f"Container cleanup retained for inspection: {name} ({receipt['state']})", file=sys.stderr)


@contextmanager
def isolated_transport(args, urls, *, cleanup_dir=None):
    """Keep bridge lifetime equal to the owning container's execution lifetime."""
    from contextlib import ExitStack
    ports = set()
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or not parsed.port:
            raise ValueError('Container transport requires an explicit loopback HTTP endpoint')
        ports.add(parsed.port)
    args = list(args)
    with tempfile.TemporaryDirectory(prefix='envopt-sockets-') as directory, ExitStack() as stack:
        for port in sorted(ports):
            server = UnixServer(str(Path(directory) / str(port)), Relay)
            Path(server.server_address).chmod(0o600)
            stack.enter_context(listening(server, ('127.0.0.1', port)))
        args[args.index('--network=host')] = '--network=none'
        seccomp = '--security-opt=seccomp=' + str(Path(__file__).with_name('codex-seccomp.json').resolve())
        deferred_removal = rootless()
        if deferred_removal:
            args[args.index('--user') + 1] = '0:0'
            args[2:2] = ['--cap-add=SETFCAP', seccomp]
            args = [arg.split(',uid=')[0] if arg.startswith('/home/evolver/.codex/tmp:') else arg
                    for arg in args]
            if '--rm' in args:
                args.remove('--rm')
            if '--name' not in args:
                args[2:2] = ['--name', 'envopt-session-' + uuid.uuid4().hex[:16]]
        else:
            args[2:2] = [seccomp, *(['--cap-add=SETFCAP'] if os.getuid() == 0 else [])]
        name = args[args.index('--name') + 1] if deferred_removal else None
        values = {'--name', '--user', '--tmpfs', '--mount', '--env'}
        image_index = 2
        while args[image_index].startswith('--'):
            image_index += 2 if args[image_index] in values else 1
        args[image_index:image_index] = [
            '--mount', f'type=bind,src={directory},dst=/transport,readonly',
            '--mount', f'type=bind,src={Path(__file__).resolve()},dst=/container_transport.py,readonly']
        image_index += 4
        args[image_index + 1:image_index + 1] = [
            'python3', '/container_transport.py', ','.join(map(str, sorted(ports))), '--']
        try:
            yield args
        finally:
            if deferred_removal:
                remove_exited(name, cleanup_dir or (Path(tempfile.gettempdir()) /
                    ('envopt-container-cleanup-' + str(os.getuid()))))


def main():
    from contextlib import ExitStack
    with ExitStack() as stack:
        for port in map(int, sys.argv[1].split(',')):
            stack.enter_context(listening(Server(('127.0.0.1', port), Relay), '/transport/' + str(port)))
        process = subprocess.Popen(sys.argv[3:])
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda number, frame: process.send_signal(number))
        raise SystemExit(process.wait())


if __name__ == '__main__':
    main()
