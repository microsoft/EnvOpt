"""Loopback API proxy.

All hosted-model traffic uses one OpenAI-compatible Responses endpoint given by
ENVOPT_API_URL with the key in ENVOPT_API_KEY. Codex sessions call
/v1/responses unchanged; Chat Completions clients are translated to Responses.
Containers reach the proxy through loopback relays and never see the key.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_PORT = int(os.environ.get("ENVOPT_PROXY_PORT", "8812"))
LOCAL_BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}/v1"


def _text_content(value) -> str | list:
    if value is None:
        return ""
    return value


def _responses_input(messages: list[dict]) -> tuple[str, list[dict]]:
    instructions, items = [], []
    for message in messages:
        role = message.get("role")
        if role in ("system", "developer"):
            content = message.get("content")
            if isinstance(content, str) and content:
                instructions.append(content)
            elif content:
                instructions.append(json.dumps(content, ensure_ascii=False))
            continue
        if role in ("user", "assistant"):
            content = _text_content(message.get("content"))
            if role == "user" or content not in ("", []):
                items.append({"role": role, "content": content})
            if role == "assistant":
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    items.append({
                        "type": "function_call",
                        "call_id": str(call.get("id") or ""),
                        "name": str(function.get("name") or ""),
                        "arguments": (function.get("arguments") if isinstance(function.get("arguments"), str)
                                      else json.dumps(function.get("arguments") or {}, ensure_ascii=False)),
                    })
            continue
        if role == "tool":
            output = message.get("content")
            if not isinstance(output, str):
                output = json.dumps(output, ensure_ascii=False)
            items.append({"type": "function_call_output",
                          "call_id": str(message.get("tool_call_id") or ""),
                          "output": output})
            continue
        raise ValueError(f"Unsupported Chat message role: {role}")
    return "\n\n".join(instructions), items


def _responses_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise ValueError("Only OpenAI function tools are supported")
        function = tool["function"]
        converted.append({
            "type": "function",
            "name": function["name"],
            "description": function.get("description", ""),
            "parameters": function.get("parameters") or {"type": "object", "properties": {}},
            **({"strict": function["strict"]} if "strict" in function else {}),
        })
    return converted


def chat_to_responses(body: dict) -> tuple[dict, str]:
    requested = str(body.get("model") or "")
    if not requested:
        raise ValueError("Chat request needs a model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Chat request needs messages")
    instructions, items = _responses_input(messages)
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_object" and "json" not in instructions:
        instructions = (instructions + "\n\nReturn one valid json object only.").strip()
    if response_format.get("type") == "json_object" and "json" not in json.dumps(items, ensure_ascii=False):
        items.insert(0, {"role": "user", "content": "Return one valid json object only."})
    payload = {"model": requested, "input": items}
    if instructions:
        payload["instructions"] = instructions
    if body.get("tools"):
        payload["tools"] = _responses_tools(body["tools"])
    if "tool_choice" in body:
        choice = body["tool_choice"]
        if isinstance(choice, dict) and choice.get("type") == "function":
            choice = {"type": "function", "name": choice["function"]["name"]}
        payload["tool_choice"] = choice
    if "parallel_tool_calls" in body:
        payload["parallel_tool_calls"] = bool(body["parallel_tool_calls"])
    if response_format.get("type") == "json_object":
        payload["text"] = {"format": {"type": "json_object"}}
    if body.get("max_completion_tokens") is not None or body.get("max_tokens") is not None:
        payload["max_output_tokens"] = int(body.get("max_completion_tokens", body.get("max_tokens")))
    effort = body.get("reasoning_effort")
    if effort is not None:
        payload["reasoning"] = {"effort": effort}
    for key in ("temperature", "top_p"):
        if body.get(key) is not None:
            payload[key] = body[key]
    return payload, requested


def responses_to_chat(response: dict, requested_model: str) -> dict:
    text_parts, calls, refusals = [], [], []
    for item in response.get("output") or []:
        if item.get("type") == "message":
            for content in item.get("content") or []:
                if content.get("type") in ("output_text", "text"):
                    text_parts.append(str(content.get("text") or ""))
                elif content.get("type") == "refusal":
                    refusals.append(str(content.get("refusal") or ""))
        elif item.get("type") == "function_call":
            calls.append({"id": item.get("call_id") or item.get("id"), "type": "function",
                          "function": {"name": item.get("name"),
                                       "arguments": item.get("arguments") or "{}"}})
    status = response.get("status")
    incomplete = response.get("incomplete_details") or {}
    if incomplete.get("reason") == "max_output_tokens":
        finish = "length"
    elif incomplete.get("reason") == "content_filter" or refusals:
        finish = "content_filter"
    elif status != "completed":
        raise ValueError("Upstream response did not complete")
    elif calls:
        finish = "tool_calls"
    else:
        finish = "stop"
    message = {"role": "assistant", "content": "".join(text_parts) or None}
    if calls:
        message["tool_calls"] = calls
    if refusals:
        message["refusal"] = "\n".join(refusals)
    usage = response.get("usage") or {}
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    return {
        "id": response.get("id"),
        "object": "chat.completion",
        "created": int(response.get("created_at") or time.time()),
        "model": requested_model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens)},
    }



class Adapter(BaseHTTPRequestHandler):
    server_version = "EnvOptProxy/1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, status: int, value: dict):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/healthz":
            self._json(200, {"status": "ok"})
            return
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._forward("GET", "/models", None)
            return
        self._json(404, {"error": {"message": "Unknown endpoint", "type": "not_found"}})

    def do_POST(self):
        self._started = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("/v1/chat/completions", "/chat/completions"):
                payload, requested = chat_to_responses(body)
                with self._open("POST", "/responses", payload) as response:
                    status, headers, raw = response.status, dict(response.headers.items()), response.read()
                if status >= 400:
                    self._raw(status, headers, raw)
                    return
                result = json.loads(raw)
                if (result.get("status") != "completed"
                        and (result.get("incomplete_details") or {}).get("reason") not in
                        ("max_output_tokens", "content_filter")):
                    self._json(502, {"error": {"message": "Upstream response did not complete",
                                                "type": "upstream_error"}})
                    return
                self._json(200, responses_to_chat(result, requested))
                return
            if path in ("/v1/responses", "/responses"):
                self._forward("POST", "/responses", body)
                return
            self._json(404, {"error": {"message": "Unknown endpoint", "type": "not_found"}})
        except (ValueError, KeyError, TypeError) as error:
            self._json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
        except (URLError, TimeoutError, OSError) as error:
            if self._started:
                self.close_connection = True
                return
            try:
                self._json(502, {"error": {"message": type(error).__name__, "type": "upstream_error"}})
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _open(self, method, path, body):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        request = Request(self.server.upstream + path, method=method, data=data, headers={
            "Authorization": "Bearer " + self.server.api_key,
            **({"Content-Type": "application/json"} if data is not None else {}),
        })
        try:
            return urlopen(request, timeout=self.server.request_timeout)
        except HTTPError as error:
            return error

    def _limit_headers(self, headers):
        for name, value in headers.items():
            if name.lower() == "retry-after" or name.lower().startswith("x-ratelimit-"):
                self.send_header(name, value)

    def _raw(self, status: int, headers: dict, raw: bytes):
        self.send_response(status)
        self.send_header("Content-Type", headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(raw)))
        self._limit_headers(headers)
        self.end_headers()
        self.wfile.write(raw)

    def _forward(self, method: str, path: str, body: dict | None):
        with self._open(method, path, body) as response:
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
            self._limit_headers(response.headers)
            self.end_headers()
            self._started = True
            while chunk := response.read1(64 * 1024):
                self.wfile.write(chunk)
                self.wfile.flush()


def healthy(port: int = DEFAULT_PORT) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as response:
            return response.status == 200
    except (URLError, OSError):
        return False


def ensure_running(port: int = DEFAULT_PORT, log_path: str | None = None) -> None:
    """Start the proxy in the background unless one already answers."""
    if healthy(port):
        return
    if not os.environ.get("ENVOPT_API_URL") or not os.environ.get("ENVOPT_API_KEY"):
        raise RuntimeError("Set ENVOPT_API_URL and ENVOPT_API_KEY")
    log = open(log_path or os.devnull, "ab")
    subprocess.Popen([sys.executable, "-m", "lab.runtime.api_proxy", "--port", str(port)],
                     stdout=log, stderr=log, start_new_session=True,
                     cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for _ in range(50):
        if healthy(port):
            return
        time.sleep(0.2)
    raise RuntimeError("API proxy did not start")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args(argv)
    upstream = os.environ.get("ENVOPT_API_URL", "").rstrip("/")
    key = os.environ.get("ENVOPT_API_KEY")
    if not upstream or not key:
        raise SystemExit("ENVOPT_API_URL and ENVOPT_API_KEY are required")
    server = ThreadingHTTPServer((args.host, args.port), Adapter)
    server.daemon_threads = True
    server.upstream = upstream
    server.api_key = key
    server.request_timeout = args.timeout
    print(json.dumps({"listening": f"http://{args.host}:{args.port}/v1", "upstream": upstream}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
