"""Self-contained Azure OpenAI chat client (AAD / az login auth).

This is a trimmed, self-contained extraction of the single client class the
datagen pipeline actually uses. Previously the framework imported an *external*
`datagen.shared.llm_client` (910 lines) via a hard-coded absolute path — which
made the framework non-portable. This file copies in ONLY the ~1 client we use
(`AzureCliClient` core) so the framework runs anywhere `az login` + the conda
env (requests + azure-identity) are present.

Design (differs from the external original on purpose):
  * NO inner global semaphore. All concurrency is owned by
    `core.llm.MultiEndpointClient` (per-endpoint sem + global cap). A second
    inner semaphore was redundant and fought the router.
  * 429 handling: SHORT retry. On a 429 we wait ~1s and retry ONCE, then return
    "" so the MultiEndpointClient router immediately switches to another
    endpoint. (The external original slept 5s→10s→…→30s, which delayed routing.)
  * temperature is forced to 1 (gpt-5.5 rejects other values with a 400).
  * 400 content_filter is NORETRY (deterministic — retrying burns the same
    prompt through the same filter).
  * AAD bearer token is refreshed on every request (≈1h TTL).
  * The `[LLM #N stage=… ok=200 t=…s]` / `… 429 …` observability prints are
    preserved verbatim — monitoring greps them to count throughput and throttling.

"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional

import requests


def _recover_json(raw: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of one JSON object from a possibly fenced reply."""
    text = str(raw or "").strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    candidates = [text]
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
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
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : idx + 1])
                    break
    for cand in candidates:
        c = re.sub(r",(\s*[}\]])", r"\1", cand.strip())
        try:
            parsed = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class AzureChatClient:
    """Azure OpenAI REST chat client using AAD bearer tokens from ``az login``.

    Exposes the surface the pipeline uses: ``chat(messages, ...)`` (primary),
    plus ``query`` / ``query_json`` (compat) and ``set_call_stage`` (observability
    tag). Concurrency is NOT managed here — the MultiEndpointClient router owns it.
    """

    # Per-process call counter for the `[LLM #N …]` observability line.
    _call_counter = 0
    _call_counter_lock = threading.Lock()

    def __init__(
        self,
        endpoint: str,
        deployment: str,
        api_version: str = "2024-12-01-preview",
        scope: str = "https://cognitiveservices.azure.com/.default",
    ):
        if not endpoint or not deployment:
            raise RuntimeError(
                "AzureChatClient: endpoint and deployment are required."
            )
        try:
            from azure.identity import AzureCliCredential, get_bearer_token_provider
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "AzureChatClient requires azure-identity (pip install azure-identity)."
            ) from exc

        self.endpoint = endpoint.rstrip("/") + "/"
        self.deployment = deployment
        self.api_version = api_version
        self.url = (
            f"{self.endpoint}openai/deployments/{self.deployment}"
            f"/chat/completions?api-version={self.api_version}"
        )
        # Callable token provider — invoked per request so the AAD token
        # (≈1h TTL) auto-refreshes without rebuilding the client.
        self._token_provider = get_bearer_token_provider(AzureCliCredential(), scope)
        # Content-Type only; Authorization is rebuilt per request.
        self.headers = {"Content-Type": "application/json"}
        # Per-instance thread-local "what is this call for" tag.
        self._stage_tls = threading.local()

    # ── observability tag ────────────────────────────────────────────
    def set_call_stage(self, stage: str) -> None:
        """Tag subsequent LLM calls on *this thread* with ``stage`` (e.g.
        "world_forge:build"). Shows up in the `[LLM #N stage=… …]` line."""
        try:
            self._stage_tls.value = str(stage or "")
        except Exception:
            pass

    def _get_call_stage(self) -> str:
        return getattr(self._stage_tls, "value", "") or ""

    @classmethod
    def _next_call_id(cls) -> int:
        with cls._call_counter_lock:
            cls._call_counter += 1
            return cls._call_counter

    # ── public surface ───────────────────────────────────────────────
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 16384,
        max_retries: int = 2,
        timeout: int = 120,
        json_mode: bool = False,
        reasoning_effort: str = "medium",
        **_ignored,
    ) -> str:
        """OpenAI-style chat. Returns the assistant text (or "" on failure)."""
        payload: Dict[str, Any] = {
            "messages": list(messages),
            "max_completion_tokens": max_tokens,
            "temperature": 1,  # gpt-5.5 only supports temperature=1
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return self._post(payload, max_retries=max_retries, timeout=timeout)

    def query(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        max_tokens: int = 16384,
        max_retries: int = 2,
        timeout: int = 120,
        reasoning_effort: str = "medium",
        **_ignored,
    ) -> str:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.chat(
            messages, max_tokens=max_tokens, max_retries=max_retries,
            timeout=timeout, json_mode=json_mode, reasoning_effort=reasoning_effort,
        )

    def query_json(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 16384,
        max_retries: int = 2,
        timeout: int = 120,
        **_ignored,
    ) -> Optional[Dict]:
        raw = self.query(
            user_prompt, system_prompt=system_prompt, json_mode=True,
            max_tokens=max_tokens, max_retries=max_retries, timeout=timeout,
        )
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return _recover_json(raw)

    # ── HTTP send ────────────────────────────────────────────────────
    def _post(self, payload: Dict[str, Any], *, max_retries: int, timeout: int) -> str:
        """POST one chat completion. Returns text on 200, "" otherwise.

        429 policy: wait ~1s and retry ONCE (default max_retries=2 → one short
        retry), then return "" so the router switches endpoints. Never sleeps
        the old 5-30s backoff.
        """
        call_id = self._next_call_id()
        stage = self._get_call_stage() or "unknown"
        approx_chars = 0
        try:
            for m in payload.get("messages", []) or []:
                c = m.get("content")
                if isinstance(c, str):
                    approx_chars += len(c)
        except Exception:
            pass
        start = time.time()
        for attempt in range(max(1, int(max_retries))):
            try:
                token = self._token_provider()
                headers = dict(self.headers)
                headers["Authorization"] = f"Bearer {token}"
                resp = requests.post(self.url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    dt = time.time() - start
                    print(
                        f"[LLM #{call_id} stage={stage} chars_in={approx_chars} "
                        f"attempt={attempt + 1} ok=200 t={dt:.1f}s]",
                        flush=True,
                    )
                    return resp.json()["choices"][0]["message"]["content"]
                if resp.status_code == 429:
                    # SHORT retry — do not long-backoff. Let the router reroute.
                    print(
                        f"[LLM #{call_id} stage={stage} attempt={attempt + 1} 429 wait=1s]",
                        flush=True,
                    )
                    time.sleep(1.0)
                    continue
                if resp.status_code in (401, 403):
                    print(
                        f"[LLM #{call_id} stage={stage} attempt={attempt + 1} "
                        f"auth_err={resp.status_code} body={resp.text[:160]!r}]",
                        flush=True,
                    )
                    time.sleep(1.0)
                    continue
                # 400 is deterministic — most commonly content_filter rejecting
                # accumulated validation feedback. Don't retry.
                if resp.status_code == 400:
                    body_snippet = resp.text[:200]
                    is_cf = (
                        "content management policy" in body_snippet.lower()
                        or "response was filtered" in body_snippet.lower()
                    )
                    tag = "content_filter" if is_cf else "400"
                    print(
                        f"[LLM #{call_id} stage={stage} attempt={attempt + 1} "
                        f"err=400 {tag} NORETRY body={body_snippet!r}]",
                        flush=True,
                    )
                    return ""
                print(
                    f"[LLM #{call_id} stage={stage} attempt={attempt + 1} "
                    f"err={resp.status_code} body={resp.text[:160]!r}]",
                    flush=True,
                )
                time.sleep(1.0)
            except requests.exceptions.Timeout:
                print(f"[LLM #{call_id} stage={stage} attempt={attempt + 1} timeout]", flush=True)
                time.sleep(1.0)
            except Exception as exc:
                print(f"[LLM #{call_id} stage={stage} attempt={attempt + 1} exc={exc!r}]", flush=True)
                time.sleep(1.0)
        print(f"[LLM #{call_id} stage={stage} 429/err FAILED after {max_retries} attempts]", flush=True)
        return ""
