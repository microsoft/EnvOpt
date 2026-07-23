"""LLM access for the engine's agent-based components.

SELF-CONTAINED: the Azure chat client lives in ``core.oas_llm_client``
(``AzureChatClient``) — no external path injection. The framework runs anywhere
`az login` + the conda env (requests + azure-identity) are present. Tests use
``MockLLM`` (no network).

"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("core.llm")


# ─────────────────────────────────────────────────────────────────────────────
# Central concurrency limiter — the SINGLE choke point for all LLM requests.
#
# Every LLM call in the whole pipeline ultimately goes through a client built by
# build_client(). We wrap that client in a thin proxy that acquires a global
# semaphore around the actual send (chat/query/query_json). This caps the number
# of in-flight requests to Azure regardless of how many worker threads submit
# work — and crucially, ANY new code the evolver writes that calls the client
# (e.g. a new critique/rewrite/diversity step) is automatically rate-limited too,
# without needing to know this exists. The semaphore only does acquire→send→
# release; it never touches calling logic or ordering.
#
# Size is set from the env var DATAGEN_MAX_CONCURRENCY (default 112 = 7 endpoints
# x 16). The actual cap is min(this, thread-pool size), so over-provisioning the
# thread pool is safe.
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULT_MAX_CONCURRENCY = int(os.environ.get("DATAGEN_MAX_CONCURRENCY", "112"))
_llm_semaphore = threading.BoundedSemaphore(_DEFAULT_MAX_CONCURRENCY)

# Base-model on-policy sampling runs on a SEPARATE served-vLLM pool (the 4 pods),
# not Azure. It must NOT share the Azure semaphore: base rollouts are long
# multi-turn thinking generations that would otherwise be starved to ~1 in-flight
# by the many short Azure world/contract/oracle calls (observed: pods idle while
# datagen crawled). Give the base pool its own, larger limiter sized to the pod
# fleet (4 pods × ~32). Tunable via OAS_BASE_POOL_CONCURRENCY.
_base_pool_semaphore = threading.BoundedSemaphore(
    int(os.environ.get("OAS_BASE_POOL_CONCURRENCY", "128")))


def set_global_concurrency(n: int) -> None:
    """Reset the global LLM concurrency limit (must be called before any inflight
    work). Used by the orchestrator to match the configured endpoint capacity."""
    global _llm_semaphore
    _llm_semaphore = threading.BoundedSemaphore(max(1, int(n)))


class _RateLimitedClient:
    """Transparent proxy that rate-limits the underlying LLM client.

    Wraps the real client and gates the send methods (chat / query / query_json)
    behind the global semaphore. All other attributes pass through unchanged.
    Callers use it exactly like the raw client — no API change.
    """

    # Methods whose actual network send must be gated by the semaphore.
    _GATED = ("chat", "chat_tools", "query", "query_json")

    def __init__(self, inner, semaphore=None):
        object.__setattr__(self, "_inner", inner)
        # Optional dedicated limiter (e.g. the base-model pool); default = the shared
        # Azure semaphore so existing callers are unchanged.
        object.__setattr__(self, "_sem", semaphore)

    def _gated_call(self, name, *args, **kwargs):
        fn = getattr(self._inner, name)
        sem = self._sem if self._sem is not None else _llm_semaphore
        with sem:
            return fn(*args, **kwargs)

    def chat(self, *args, **kwargs):
        return self._gated_call("chat", *args, **kwargs)

    def chat_tools(self, *args, **kwargs):
        return self._gated_call("chat_tools", *args, **kwargs)

    def query(self, *args, **kwargs):
        return self._gated_call("query", *args, **kwargs)

    def query_json(self, *args, **kwargs):
        return self._gated_call("query_json", *args, **kwargs)

    def __getattr__(self, name):
        # Anything not explicitly gated passes through to the inner client.
        return getattr(object.__getattribute__(self, "_inner"), name)


# ─────────────────────────────────────────────────────────────────────────────
# MultiEndpointClient — smart router across many endpoints.
#
# Each Azure endpoint has its OWN independent gpt-5.5 quota. At any moment 1-2
# endpoints may be throttling (429) while the rest are healthy — and WHICH ones
# throttle changes over time (shared/contended endpoints). Observed: individually
# each endpoint passes 16-concurrent large requests, but under sustained load a
# rotating subset returns 429.
#
# This router fixes that transparently:
#   - Each endpoint has its own semaphore (per-endpoint max concurrency) so no
#     single endpoint is overloaded.
#   - A request picks a healthy endpoint with a free slot, sends, and on 429
#     marks that endpoint as cooling-down (skipped for a short window) and
#     retries on a DIFFERENT endpoint.
#   - Callers just call chat()/query() — routing/avoidance/retry is invisible.
#   - Any new evolver code that calls the client is auto-load-balanced too.
# ─────────────────────────────────────────────────────────────────────────────
import random as _random
import time as _time


class _Endpoint:
    def __init__(self, name, client, max_concurrent):
        self.name = name
        self.client = client
        self.sem = threading.BoundedSemaphore(max_concurrent)
        self.cooldown_until = 0.0  # monotonic time; skip while now < this
        self.lock = threading.Lock()

    def available(self, now):
        return now >= self.cooldown_until

    def cool(self, seconds):
        with self.lock:
            self.cooldown_until = _time.monotonic() + seconds


class MultiEndpointClient:
    """Routes LLM calls across endpoints, avoiding throttled ones.

    Parameters
    ----------
    endpoints : list[(name, inner_client, max_concurrent)]
    total_cap : int      global in-flight ceiling across all endpoints
    cooldown_s : float   how long to skip an endpoint after a 429
    max_attempts : int   how many endpoint-switches to try before giving up
    """

    _GATED = ("chat", "query", "query_json")

    def __init__(self, endpoints, total_cap=100, cooldown_s=None, max_attempts=40,
                 all_cooling_deadline_s=None):
        self._eps = [_Endpoint(n, c, m) for (n, c, m) in endpoints]
        self._global = threading.BoundedSemaphore(max(1, total_cap))
        # Cooldown after a 429/empty. Shorter is better here: our endpoints
        # recover fast, and a long cooldown means a burst of empty-completions can
        # transiently cool ALL endpoints at once, starving in-flight instances.
        # Env-overridable (DATAGEN_ENDPOINT_COOLDOWN_S, default 8s; was 20s).
        if cooldown_s is None:
            cooldown_s = float(os.environ.get("DATAGEN_ENDPOINT_COOLDOWN_S", "8"))
        self._cooldown_s = cooldown_s
        self._max_attempts = max_attempts
        # When ALL endpoints are cooling (no free slot anywhere), we WAIT rather
        # than burn an attempt — otherwise a transient all-cool kills the request
        # (the "no endpoint available" instance losses seen in R0). Only give up if
        # we exceed this wall-clock deadline (genuine sustained outage).
        # Env-overridable (DATAGEN_ALL_COOLING_DEADLINE_S, default 120s).
        if all_cooling_deadline_s is None:
            all_cooling_deadline_s = float(
                os.environ.get("DATAGEN_ALL_COOLING_DEADLINE_S", "120"))
        self._all_cooling_deadline_s = all_cooling_deadline_s
        self._rr = 0
        self._rr_lock = threading.Lock()
        # Outcome tracking (correctness visibility): every logical request ends in
        # exactly one bucket. reroute_success = succeeded only after switching
        # endpoints; total_failed = ALL endpoints failed (a real data loss).
        self._stats_lock = threading.Lock()
        self._stats = {
            "requests": 0,          # total logical requests
            "first_try_ok": 0,      # succeeded on the first endpoint
            "reroute_ok": 0,        # succeeded after ≥1 endpoint switch
            "failed": 0,            # ALL attempts failed (empty/exception) — data loss
            "endpoint_429": {n: 0 for (n, _, _) in endpoints},   # per-ep throttle count
            "endpoint_ok": {n: 0 for (n, _, _) in endpoints},    # per-ep success count
        }

    def _record(self, key, ep_name=None, inc=1):
        with self._stats_lock:
            if ep_name is None:
                self._stats[key] += inc
            else:
                self._stats[key][ep_name] = self._stats[key].get(ep_name, 0) + inc

    def stats_summary(self) -> dict:
        """Return a snapshot of request-outcome stats (for logging/reports)."""
        with self._stats_lock:
            import copy
            return copy.deepcopy(self._stats)

    def _next_start(self):
        with self._rr_lock:
            self._rr = (self._rr + 1) % max(1, len(self._eps))
            return self._rr

    @staticmethod
    def _is_429(exc) -> bool:
        s = str(exc)
        return "429" in s or "rate limit" in s.lower() or "ratelimit" in s.lower()

    def _pick(self, now, tried):
        """Pick an available endpoint with a free slot, not already tried."""
        n = len(self._eps)
        start = self._next_start()
        # First pass: healthy (not cooling) + free slot + untried.
        for k in range(n):
            ep = self._eps[(start + k) % n]
            if ep.name in tried or not ep.available(now):
                continue
            if ep.sem.acquire(blocking=False):
                return ep
        # Second pass: allow cooling ones (still untried) if nothing else free.
        for k in range(n):
            ep = self._eps[(start + k) % n]
            if ep.name in tried:
                continue
            if ep.sem.acquire(blocking=False):
                return ep
        return None

    def _gated_call(self, method, *args, **kwargs):
        # Inner OAS client swallows 429 (retries internally, returns "" on
        # exhaustion) rather than raising. So we (a) cap its inner retries low so
        # it fails fast instead of backing off up to 30s, and (b) treat an empty
        # result as a throttle signal → cool that endpoint and switch. This makes
        # our endpoint-level routing actually kick in on real 429s.
        kwargs.setdefault("max_retries", 2)
        self._record("requests")
        n_switches = 0
        with self._global:
            tried = set()
            last_exc = None
            start = _time.monotonic()
            attempts_used = 0
            while attempts_used < self._max_attempts:
                now = _time.monotonic()
                ep = self._pick(now, tried)
                if ep is None:
                    # No endpoint has a free, non-cooling slot right now. This is
                    # usually TRANSIENT (a burst of empties briefly cooled all
                    # endpoints). WAIT it out instead of burning an attempt — only
                    # give up if we blow the wall-clock deadline. This eliminates
                    # the "no endpoint available" instance losses.
                    if now - start > self._all_cooling_deadline_s:
                        self._record("failed")
                        log.warning("MultiEndpointClient: request FAILED — all %d "
                                    "endpoints cooling/busy past %.0fs deadline",
                                    len(self._eps), self._all_cooling_deadline_s)
                        raise RuntimeError("MultiEndpointClient: no endpoint available")
                    _time.sleep(0.5 + _random.random() * 0.5)
                    tried.clear()  # let cooled endpoints be reconsidered
                    continue
                attempts_used += 1
                try:
                    fn = getattr(ep.client, method)
                    result = fn(*args, **kwargs)
                    # Empty string/None after inner retries → likely 429/timeout.
                    # Cool this endpoint and try another; only accept empty if we
                    # have exhausted all endpoints.
                    if result == "" or result is None:
                        self._record("endpoint_429", ep.name)
                        ep.cool(self._cooldown_s)
                        tried.add(ep.name)
                        n_switches += 1
                        if len(tried) >= len(self._eps):
                            # Every endpoint returned empty this pass. Usually a
                            # TRANSIENT empty-burst (gpt-5.5 occasionally returns
                            # 200-with-empty-content, or a short throttle wave). Wait
                            # out the cooldown and retry the whole set rather than
                            # dropping the request — this is the fix for the R0
                            # "FAILED on all endpoints" sample losses. Only give up
                            # (return empty) once we blow the wall-clock deadline.
                            if _time.monotonic() - start > self._all_cooling_deadline_s:
                                self._record("failed")
                                log.warning("MultiEndpointClient: request FAILED on all %d "
                                            "endpoints past %.0fs deadline (tried=%s)",
                                            len(self._eps), self._all_cooling_deadline_s,
                                            sorted(tried))
                                return result
                            _time.sleep(self._cooldown_s + _random.random() * 0.5)
                            tried.clear()
                        continue
                    # Success.
                    self._record("endpoint_ok", ep.name)
                    self._record("first_try_ok" if n_switches == 0 else "reroute_ok")
                    return result
                except Exception as e:
                    last_exc = e
                    if self._is_429(e):
                        self._record("endpoint_429", ep.name)
                        ep.cool(self._cooldown_s)
                        tried.add(ep.name)
                        n_switches += 1
                        continue  # try a different endpoint
                    raise  # non-429 error: propagate
                finally:
                    ep.sem.release()
            # Exhausted max_attempts without success.
            self._record("failed")
            if last_exc is not None:
                log.warning("MultiEndpointClient: request FAILED after %d attempts: %s",
                            self._max_attempts, last_exc)
                raise last_exc
            log.warning("MultiEndpointClient: request FAILED — no endpoint available")
            raise RuntimeError("MultiEndpointClient: no endpoint available")

    def chat(self, *args, **kwargs):
        return self._gated_call("chat", *args, **kwargs)

    def query(self, *args, **kwargs):
        return self._gated_call("query", *args, **kwargs)

    def query_json(self, *args, **kwargs):
        return self._gated_call("query_json", *args, **kwargs)

    def __getattr__(self, name):
        # Pass through non-gated attrs to the first endpoint's client.
        return getattr(self._eps[0].client, name)


@dataclass
class LLMConfig:
    auth_mode: str = "azure_cli"
    endpoint: str = ""
    api_version: str = "2025-04-01-preview"
    deployment: str = "gpt-5.4"
    # candidate fallback endpoints (same principal); used if primary 401/404s
    fallback_endpoints: list[tuple[str, str]] = field(default_factory=lambda: [
        ("", "2025-04-01-preview"),
    ])

    def to_oas_cfg(self) -> dict:
        return {
            "llm_auth_mode": self.auth_mode,
            "llm_endpoint": self.endpoint,
            "llm_api_version": self.api_version,
            "llm_deployment": self.deployment,
        }


def build_client(cfg: LLMConfig | dict | None = None):
    """Construct a self-contained AzureChatClient, wrapped in the rate-limiting
    proxy so every call is gated by the global semaphore."""
    if isinstance(cfg, dict):
        lc = LLMConfig(
            auth_mode=cfg.get("auth_mode", cfg.get("llm_auth_mode", "azure_cli")),
            endpoint=cfg.get("endpoint", cfg.get("llm_endpoint", LLMConfig.endpoint)),
            api_version=cfg.get("api_version", cfg.get("llm_api_version", LLMConfig.api_version)),
            deployment=cfg.get("deployment", cfg.get("llm_deployment", LLMConfig.deployment)),
        )
    else:
        lc = cfg or LLMConfig()

    from llm.oas_llm_client import AzureChatClient
    raw = AzureChatClient(
        endpoint=lc.endpoint,
        deployment=lc.deployment,
        api_version=lc.api_version,
    )
    # Wrap in the rate-limiting proxy so every call is gated by the global
    # semaphore (the single choke point for all LLM concurrency).
    return _RateLimitedClient(raw)


class _OpenAICompatChat:
    """Minimal `.chat(messages)->str` client for an OpenAI-compatible endpoint
    (e.g. our base model served by vLLM). Used for on-policy trajectory sampling
    (§4.5) — the student rollouts are drawn from the base model instead of the GPT
    solver. Correctness is still decided by the sandbox + terminal check."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.7,
                 api_key: str = "EMPTY"):
        from openai import OpenAI
        from urllib.parse import urlparse
        # The OpenAI SDK POSTs to ``{base_url}/chat/completions``; vLLM serves the
        # OpenAI API under ``/v1``. If the caller passed a bare host:port (e.g. the
        # pool proxy ``http://127.0.0.1:4101``), append ``/v1`` so requests land on
        # ``/v1/chat/completions`` (a bare ``/chat/completions`` 404s and every
        # rollout silently fails). Leave any URL that already carries a path alone.
        if urlparse(base_url).path in ("", "/"):
            base_url = base_url.rstrip("/") + "/v1"
        self._client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        self._model = model
        self._temperature = temperature

    def chat(self, messages, max_tokens: int = 2000, **kwargs) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_completion_tokens=max_tokens,
            temperature=self._temperature,
        )
        return resp.choices[0].message.content or ""

    def chat_tools(self, messages, tools, max_tokens: int = 2000, **kwargs) -> dict:
        """Native tool-calling round-trip against a vLLM served with
        ``--tool-call-parser hermes --reasoning-parser qwen3``. Returns the model's
        own per-turn reasoning + structured tool calls, so on-policy trajectories
        carry GENUINE per-step ``<think>`` (train/inference consistency: the same
        wire format the eval harness uses). Returns a normalized dict:
        ``{"content": str, "reasoning_content": str|None,
           "tool_calls": [{"id","name","arguments": dict}]}``."""
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=tools or None,
            tool_choice="auto" if tools else None,
            max_completion_tokens=max_tokens,
            temperature=self._temperature,
        )
        msg = resp.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None and getattr(msg, "model_extra", None):
            reasoning = msg.model_extra.get("reasoning_content")
        calls: list[dict] = []
        for tc in (getattr(msg, "tool_calls", None) or []):
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            raw_args = fn.arguments
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            else:
                args = raw_args or {}
            calls.append({"id": getattr(tc, "id", None) or f"call_{len(calls)+1}",
                          "name": fn.name, "arguments": args})
        return {"content": msg.content or "",
                "reasoning_content": (reasoning or None),
                "tool_calls": calls}


def build_openai_compat_client(base_url: str, model: str, temperature: float = 0.7,
                               api_key: str = "EMPTY"):
    """Rate-limited OpenAI-compatible client for a served model endpoint (§4.5).

    Gated by the DEDICATED base-pool semaphore (not the shared Azure one) so
    on-policy base-model rollouts can use the full pod fleet concurrently instead
    of being starved by the many short Azure calls."""
    return _RateLimitedClient(_OpenAICompatChat(base_url, model, temperature, api_key),
                              semaphore=_base_pool_semaphore)


def build_multi_endpoint_client(endpoint_cfgs, total_cap=100,
                                cooldown_s=None, max_attempts=None):
    """Build a MultiEndpointClient from a list of endpoint config dicts/objects.

    Each item needs: endpoint, api_version, deployment, auth_mode, max_concurrent.
    Constructs one self-contained AzureChatClient per endpoint and wraps them in
    the smart router. cooldown_s / max_attempts default to the router's own
    (env-configurable) defaults when left as None.
    """
    from llm.oas_llm_client import AzureChatClient
    eps = []
    for ep in endpoint_cfgs:
        # Accept either an EndpointConfig-like object or a dict.
        get = (lambda k, d=None: getattr(ep, k, d)) if not isinstance(ep, dict) \
            else (lambda k, d=None: ep.get(k, d))
        raw = AzureChatClient(
            endpoint=get("endpoint", LLMConfig.endpoint),
            deployment=get("deployment", "gpt-5.5"),
            api_version=get("api_version", LLMConfig.api_version),
        )
        name = get("endpoint", "ep")
        max_conc = int(get("max_concurrent", 20) or 20)
        eps.append((name, raw, max_conc))
    # Pass through only the kwargs that were explicitly set; let __init__ apply its
    # env-configurable defaults otherwise.
    kw = {"total_cap": total_cap}
    if cooldown_s is not None:
        kw["cooldown_s"] = cooldown_s
    if max_attempts is not None:
        kw["max_attempts"] = max_attempts
    return MultiEndpointClient(eps, **kw)


# ─────────────────────────────────────────────────────────────────────────────
# JSON helper — robust extraction of one JSON object/array from an LLM reply.
# ─────────────────────────────────────────────────────────────────────────────
def extract_json(text: str) -> Optional[Any]:
    """Pull the first JSON value out of a possibly fenced/prose-wrapped reply."""
    if not text:
        return None
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    # find the first balanced {...} or [...]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = t.find(opener)
        if start < 0:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    frag = t[start:i + 1]
                    frag = re.sub(r",(\s*[}\]])", r"\1", frag)  # trailing commas
                    try:
                        return json.loads(frag)
                    except json.JSONDecodeError:
                        break
    return None


def ask_json(client, system: str, user: str, *, max_tokens: int = 4000,
             retries: int = 2, timeout: int = 300) -> Optional[Any]:
    """Ask for a JSON answer. Returns the parsed value or None.

    Works with any of OpenAgentScaler's clients (they all expose ``chat``).
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last = None
    for attempt in range(retries + 1):
        raw = client.chat(messages, max_tokens=max_tokens, json_mode=False, timeout=timeout)
        last = extract_json(raw)
        if last is not None:
            return last
        # nudge once with an explicit reminder
        messages = messages[:2] + [{
            "role": "user",
            "content": "Return ONE strict JSON value only — no prose, no markdown fences.",
        }]
    return last


# ─────────────────────────────────────────────────────────────────────────────
# MockLLM — scripted client for GPU-free / offline tests.
# ─────────────────────────────────────────────────────────────────────────────
class MockLLM:
    """A minimal stand-in implementing the ``chat`` / ``query`` surface.

    Pass either a list of canned replies (consumed in order) or a callable
    ``responder(messages) -> str`` for context-sensitive scripting.
    """
    def __init__(self, replies: list[str] | None = None, responder=None):
        self._replies = list(replies or [])
        self._responder = responder
        self.calls: list[list[dict]] = []

    def _next(self, messages) -> str:
        self.calls.append(messages)
        if self._responder is not None:
            return self._responder(messages)
        if self._replies:
            return self._replies.pop(0)
        return ""

    def chat(self, messages, **kwargs) -> str:
        return self._next(messages)

    def query(self, user_prompt, system_prompt=None, **kwargs) -> str:
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        msgs.append({"role": "user", "content": user_prompt})
        return self._next(msgs)

    def query_json(self, user_prompt, system_prompt=None, **kwargs):
        return extract_json(self.query(user_prompt, system_prompt, **kwargs))
