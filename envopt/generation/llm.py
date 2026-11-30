"""Minimal OpenAI-compatible chat client.

One class, used by everything that needs a model: the student, the user
simulator, and the task proposer. Configured from the environment so pointing
it at a local vLLM, a proxy, or a hosted endpoint is a matter of two variables.

Responses translation and credentials belong to the local adapter on port 8812.
This client only speaks the OpenAI protocol. Multiple local policy endpoints
may still be supplied, but cloud credentials never enter the experiment.
"""
from __future__ import annotations

import itertools
from http.client import IncompleteRead
import json
from contextlib import contextmanager
from contextvars import ContextVar
import os
import random
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

DEFAULT_BASE_URL = "http://127.0.0.1:8812/v1"
_REQUEST_TRACE = ContextVar("envopt_request_trace", default=(None, ""))


@contextmanager
def request_trace(path: Path | None = None, role: str = ""):
    """Optional per-worker metadata only: never log prompts, responses or credentials."""
    previous_path, previous_role = _REQUEST_TRACE.get()
    token = _REQUEST_TRACE.set((path or previous_path, role or previous_role))
    try:
        yield
    finally:
        _REQUEST_TRACE.reset(token)


@dataclass
class Reply:
    content: str = ""
    tool_calls: list = None            # [{"id", "name", "args"}]
    raw: dict = None                   # the assistant message, replayed back verbatim
    finish_reason: str | None = None

    def __post_init__(self):
        self.tool_calls = self.tool_calls or []
        if self.raw is None:
            self.raw = {"role": "assistant", "content": self.content}
            if self.tool_calls:
                self.raw["tool_calls"] = [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                    for c in self.tool_calls]


class LLM:
    def __init__(self, model: str, cfg, base_url: str = "", api_key: str = "", *,
                 reasoning_effort: str | None = None, role: str = "model", request_options: dict | None = None,
                 request_scope=None):
        self.model = model
        self.role = role
        self.cfg = cfg
        self.reasoning_effort = reasoning_effort
        self.request_scope = request_scope
        self.request_options = dict(request_options or {})
        if set(self.request_options) - {'chat_template_kwargs', 'top_p', 'top_k', 'min_p'}:
            raise ValueError('Policy request options must not replace messages, tools, model or credentials')
        raw = base_url or os.environ.get("ENVOPT_BASE_URL") or cfg.base_url or DEFAULT_BASE_URL
        self.hosts = [h.strip().rstrip("/") for h in raw.split(",") if h.strip()]
        if not self.hosts or any("|" in h for h in self.hosts):
            raise ValueError("Invalid model base URL")
        self.hosts = [h if h.endswith("/v1") else h + "/v1" for h in self.hosts]
        self._next = itertools.cycle(self.hosts)
        self._lock = threading.Lock()
        self.api_key = api_key or os.environ.get("ENVOPT_API_KEY") or cfg.api_key or "local"
        self.reasoning_model = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))

    @classmethod
    def user_simulator(cls, cfg, base_url: str = "", api_key: str = ""):
        """User-only settings; proposer and policy sampling remain independent."""
        endpoint = base_url or os.environ.get("ENVOPT_USER_BASE_URL") or cfg.user_base_url
        if not endpoint:
            endpoint = os.environ.get("ENVOPT_BASE_URL") or cfg.base_url or DEFAULT_BASE_URL
        settings = cfg.merge(temperature=cfg.user_temperature, reasoning=cfg.user_reasoning)
        return cls(cfg.user_model or "gpt-6.1-terra", settings, endpoint,
                   api_key or os.environ.get("ENVOPT_USER_API_KEY", ""),
                   reasoning_effort=cfg.user_reasoning, role="user")

    def _endpoint(self) -> tuple[str, str, dict]:
        """Select the protocol endpoint for this model."""
        with self._lock:
            host = next(self._next)
        return f"{host}/chat/completions", self.model, {"Authorization": f"Bearer {self.api_key}"}

    def _post(self, body: dict) -> dict:
        last, tries = None, self.cfg.tries
        def retry_wait_fn(seconds):
            if getattr(self.request_scope, 'budgeted', False):
                self.request_scope.retry_sleep(seconds, RuntimeError(f'LLM call failed: {last}'))
            else:
                (self.request_scope.sleep if self.request_scope else time.sleep)(seconds)
        for i in range(tries):
            if getattr(self.request_scope, 'budgeted', False):
                self.request_scope.check_retry(RuntimeError(f'LLM call failed: {last}') if last else None)
            elif self.request_scope:
                self.request_scope.check()
            url, model, auth = self._endpoint()
            body = {**body, "model": model}
            req = urllib.request.Request(
                url, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", **auth})
            started, status, retry_wait = time.monotonic(), None, 0
            try:
                opener = self.request_scope.urlopen if self.request_scope else urllib.request.urlopen
                with opener(req, timeout=self.cfg.timeout) as r:
                    status = r.status
                    result = json.loads(r.read().decode())
                    if self.request_scope and not getattr(self.request_scope, 'budgeted', False):
                        self.request_scope.check()
                    return result
            except urllib.error.HTTPError as exc:
                status = exc.code
                last = f"HTTP {exc.code}: {exc.read().decode()[:400]}"
                if exc.code < 500 and exc.code != 429:
                    break                                  # a bad request will stay bad
                if i + 1 == tries:
                    break
                retry_wait = 2 ** i + random.random() * 0.5
                retry_wait_fn(retry_wait)
            except (urllib.error.URLError, OSError, IncompleteRead, json.JSONDecodeError) as exc:
                if self.request_scope:
                    self.request_scope.check()
                last = repr(exc)
                if i + 1 == tries:
                    break
                retry_wait = 2 ** i + random.random() * 0.5
                retry_wait_fn(retry_wait)
            finally:
                path, role = _REQUEST_TRACE.get()
                if path is not None:
                    record = {"model": self.model, "role": role or self.role, "attempt": i + 1,
                              "status": status, "finished_epoch": time.time(),
                              "seconds": time.monotonic() - started, "retry_wait_seconds": retry_wait}
                    with Path(path).open("a") as output:
                        output.write(json.dumps(record) + "\n")
        raise RuntimeError(f"LLM call failed: {last}")

    def _budget(self, body: dict) -> dict:
        """Keep output/reasoning settings through proxies, independent of hostname."""
        if cap := int(getattr(self.cfg, "max_tokens", 0) or 0):
            body["max_completion_tokens" if self.reasoning_model else "max_tokens"] = cap
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        elif self.reasoning_model and getattr(self.cfg, "reasoning", ""):
            body["reasoning_effort"] = self.cfg.reasoning
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float | None = None) -> Reply:
        body = self._budget({
            "model": self.model, "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature})
        if tools:
            body["tools"] = tools
        body.update(self.request_options)
        choice = self._post(body)['choices'][0]
        msg = choice['message']
        calls = [{"id": c.get("id", f"call_{i}"), "name": c["function"]["name"],
                  "args": _args(c["function"]["arguments"])}
                 for i, c in enumerate(msg.get("tool_calls") or [])]
        return Reply(content=msg.get("content") or "", tool_calls=calls, raw=msg, finish_reason=choice.get('finish_reason'))

    def json(self, prompt: str, system: str = "", temperature: float | None = None, *, role: str = "") -> dict:
        """One call that must come back as a JSON object."""
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        body = self._budget({
            "model": self.model, "messages": msgs,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "response_format": {"type": "json_object"}})
        with request_trace(role=role):
            try:
                result = self._post(body)
            except RuntimeError:
                body.pop("response_format")
                result = self._post(body)
        choice = result["choices"][0]
        if choice.get("finish_reason") != "stop" or choice["message"].get("refusal"):
            raise ValueError("JSON response was incomplete or refused")
        text = choice["message"]["content"]
        return _loads(text)


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


def _loads(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text[4:] if text.startswith("json") else text
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1] if start >= 0 else text)
