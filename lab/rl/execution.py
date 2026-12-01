"""Bounded episode execution with an admission-independent, cancellable deadline."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import contextvars
import http.client
import socket
import threading
import time
import urllib.request
import weakref


class EpisodeCleanupError(RuntimeError):
    """A worker could not stop; it must not silently overlap a later update."""


class EpisodeBudgetExceeded(TimeoutError):
    """Interaction budget exhausted, not an infrastructure or verifier failure."""


class RequestScope:
    def __init__(self, *, budgeted=False, grading_seconds=90):
        self.deadline = None
        self.budgeted = budgeted
        self.exhausted = False
        self.interaction_seconds = None
        self.grading_seconds = grading_seconds
        self.grading = RequestScope() if budgeted else None
        self.cancelled = threading.Event()
        self._sockets = weakref.WeakSet()
        self._lock = threading.Lock()

    def begin(self, seconds):
        self.started = time.monotonic()
        self.deadline = time.monotonic() + seconds
        self.check()

    def check(self):
        if self.budgeted and self.deadline is not None and time.monotonic() >= self.deadline:
            raise EpisodeBudgetExceeded('Rollout interaction budget exhausted')
        if self.cancelled.is_set() or (self.deadline is not None and time.monotonic() >= self.deadline):
            raise TimeoutError('Episode execution deadline/cancellation reached')

    @contextmanager
    def interaction(self):
        """Retain completed interaction on budget expiry; grade in a fresh scope."""
        try:
            self.check()
            yield
        except EpisodeBudgetExceeded:
            self.exhausted = True
        finally:
            self.interaction_seconds = time.monotonic() - self.started
            if self.grading:
                self.grading.begin(self.grading_seconds)

    def remaining(self):
        self.check()
        return max(0.001, self.deadline-time.monotonic())

    def _watch(self, connection):
        with self._lock:
            self._sockets.add(connection)
            cancelled = self.cancelled.is_set()
        if cancelled:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.check()

    def cancel(self, *, interaction_only=False):
        self.cancelled.set()
        if self.grading and not interaction_only:
            self.grading.cancel()
        with self._lock:
            connections = list(self._sockets)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def sleep(self, seconds):
        self.check()
        self.cancelled.wait(min(seconds, self.remaining()))
        self.check()

    def check_retry(self, failure=None):
        try:
            self.check()
        except EpisodeBudgetExceeded:
            if failure is not None:
                raise failure
            raise

    def retry_sleep(self, seconds, failure):
        """A known failed request cannot become a policy outcome during backoff."""
        try:
            self.sleep(seconds)
        except EpisodeBudgetExceeded as error:
            raise failure from error

    def urlopen(self, request, timeout):
        scope = self
        class HTTPConnection(http.client.HTTPConnection):
            def connect(self):
                super().connect()
                scope._watch(self.sock)
        class HTTPSConnection(http.client.HTTPSConnection):
            def connect(self):
                super().connect()
                scope._watch(self.sock)
        class HTTPHandler(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(HTTPConnection, req)
        class HTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(HTTPSConnection, req, context=self._context)
        self.check()
        return urllib.request.build_opener(HTTPHandler(), HTTPSHandler()).open(
            request, timeout=min(float(timeout), self.remaining()))


class EpisodePool:
    def __init__(self, concurrency):
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError('Episode concurrency must be a positive integer')
        self.concurrency = concurrency
        self.executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix='envopt-episode')
        self.slots = None
        self.loop = None
        self.pending = set()
        self.fatal = None

    async def run(self, function, *, timeout, on_cancel, timing, cleanup_timeout=30,
                  on_timeout=None, grading_seconds=90):
        if timeout <= 0:
            raise ValueError('Episode execution timeout must be positive')
        loop = asyncio.get_running_loop()
        if loop is not self.loop:
            if any(not future.done() for future in self.pending):
                raise EpisodeCleanupError('Cannot move an active episode pool to another event loop')
            self.pending.clear()
            self.loop, self.slots = loop, asyncio.Semaphore(self.concurrency)
        queued = time.monotonic()
        async with self.slots:
            if self.fatal:
                raise EpisodeCleanupError(self.fatal)
            ready = loop.create_future()
            scope = RequestScope(budgeted=on_timeout is not None, grading_seconds=grading_seconds)
            context = contextvars.copy_context()
            def signal_ready():
                if not ready.done():
                    ready.set_result(None)
            def work():
                started = time.monotonic()
                timing.update(queue_seconds=started-queued, started_epoch=time.time(), concurrency=self.concurrency)
                try:
                    scope.begin(timeout)
                    loop.call_soon_threadsafe(signal_ready)
                    return context.run(function, scope)
                finally:
                    timing.update(execution_seconds=time.monotonic()-started, worker_finished=True)
                    if scope.budgeted:
                        timing.update(budget_seconds=timeout, budget_exhausted=scope.exhausted,
                                      interaction_seconds=scope.interaction_seconds,
                                      grading_budget_seconds=grading_seconds)
                    loop.call_soon_threadsafe(signal_ready)
            future = loop.run_in_executor(self.executor, work)
            self.pending.add(future)
            future.add_done_callback(self.pending.discard)
            try:
                await ready
                try:
                    return await asyncio.wait_for(asyncio.shield(future), timeout=scope.remaining())
                except TimeoutError:
                    if on_timeout is None or time.monotonic() < scope.deadline:
                        raise
                    scope.cancel(interaction_only=True)
                    await asyncio.wait_for(on_timeout(), timeout=cleanup_timeout)
                    return await asyncio.wait_for(asyncio.shield(future),
                                                  timeout=grading_seconds + cleanup_timeout)
            except (TimeoutError, asyncio.CancelledError):
                timing['cancelled'] = True
                scope.cancel()  # Interrupt owned HTTP reads, including user simulator calls.
                cleanup_error = None
                try:
                    await asyncio.wait_for(on_cancel(), timeout=cleanup_timeout)
                except Exception as error:
                    cleanup_error = f'{type(error).__name__}: {error}'
                try:
                    await asyncio.wait_for(asyncio.shield(future), timeout=cleanup_timeout)
                except TimeoutError:
                    if not future.done():
                        self.fatal = 'Timed-out episode worker did not exit after request cancellation'
                        raise EpisodeCleanupError(self.fatal)
                except Exception:
                    pass  # The cancelled request may finish by raising an I/O error.
                if cleanup_error:
                    self.fatal = 'Adapter cancellation did not complete: '+cleanup_error
                    raise EpisodeCleanupError(self.fatal)
                raise
