"""Lossless, agent-visible evidence with stable citations and exact membership."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path

from .api import digest, write_json
from .observations import public_tool_events


@dataclass(frozen=True)
class Evidence:
    id: str
    case_id: str
    attempt: int
    channel: str
    index: int
    text: str


@dataclass(frozen=True)
class Case:
    id: str
    benchmark: str
    domain: str
    outcomes: tuple[dict, ...]
    evidence: tuple[Evidence, ...]

    def written(self):
        return asdict(self)


def import_eval(path: Path, *, benchmark: str, allowed_cases: set[str], include_tool_events: bool = False) -> list[Case]:
    """Caller supplies the sealed dev allowlist; never infer it from a directory name.

    Do not forward legacy `trajectory`, `bench_specific`, gold answers, grader
    internals or environment snapshots. Prefer only actual agent-visible messages.
    The opt-in tool-input view preserves recorded changes in available tools;
    existing studies retain their original evidence identity by default.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or not allowed_cases:
        raise ValueError("Need normalized case rows and an explicit nonempty dev case allowlist")
    grouped: dict[str, list[dict]] = {}
    for row in data:
        identity = str(row.get("case_id", ""))
        if identity not in allowed_cases:
            raise ValueError(f"Case outside the selected dev protocol: {identity}")
        if row.get("benchmark") != benchmark:
            raise ValueError("Benchmark mismatch")
        grouped.setdefault(identity, []).append(row)
    cases = []
    for identity, rows in sorted(grouped.items()):
        evidence, outcomes, seen = [], [], set()
        for row in sorted(rows, key=lambda r: int(r.get("repeat_index", 0))):
            repeat = int(row.get("repeat_index", 0))
            if repeat in seen:
                raise ValueError(f"Duplicate attempt {identity}/{repeat}")
            seen.add(repeat)
            passed = row.get("passed")
            if passed is not None and type(passed) is not bool:
                raise ValueError("Passed must be boolean or unknown")
            outcomes.append({"repeat": repeat, "passed": passed, "reward": row.get("reward"),
                             "termination": row.get("termination", "unknown")})
            prefix = digest([benchmark, identity, repeat])[:20]
            def add(channel, index, value):
                text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                evidence.append(Evidence(f"{prefix}.{channel}.{index}", identity, repeat, channel, index, text))
            if row.get("user_request"):
                add("request", 0, row["user_request"])
            for index, tool in enumerate(row.get("tools") or []):
                add("tool_schema", index, tool)
            if include_tool_events:
                for index, event in enumerate(public_tool_events(row)):
                    add("tool_visibility", index, event)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                add("missing", 0, "Native agent-visible messages unavailable; behavior diagnosis is limited.")
            else:
                for index, message in enumerate(messages):
                    if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant", "tool"):
                        raise ValueError("Unexpected agent-visible message format")
                    visible = {key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id", "name") if key in message}
                    add("message", index, visible)
        domains = {str(row.get("category", "unknown")) for row in rows}
        if len(domains) != 1:
            raise ValueError("One case has conflicting domain labels")
        cases.append(Case(identity, benchmark, domains.pop(), tuple(outcomes), tuple(evidence)))
    return cases


def windows(case: Case, *, max_chars: int = 24000) -> list[list[dict]]:
    """Partition every character; never keep only the beginning/end of a trace.

    Large observations split into cited spans. Message indices and offsets keep
    chronology recoverable; each window includes separate case-level metadata.
    """
    if max_chars < 1024:
        raise ValueError("Evidence window too small")
    result, current, size = [], [], 0
    for item in case.evidence:
        for start in range(0, max(1, len(item.text)), max_chars):
            part = {"id": item.id, "channel": item.channel, "attempt": item.attempt,
                    "index": item.index, "start": start, "text": item.text[start:start + max_chars]}
            if current and size + len(part["text"]) > max_chars:
                result.append(current)
                current, size = [], 0
            current.append(part)
            size += len(part["text"])
    if current:
        result.append(current)
    return result


def analysis_view(case: Case) -> tuple[Case, dict]:
    """Represent exact repetitions once, keeping every original evidence alias.

    Never deduplicate individual messages inside a trajectory: repeated actions
    can themselves be the failure. Only identical full attempts and duplicate
    tool declarations are shared. Original cases remain the audit source.
    """
    by_attempt = {o["repeat"]: [e for e in case.evidence if e.attempt == o["repeat"]] for o in case.outcomes}
    seen_attempts, schemas, aliases = {}, {}, {}
    selected = [entry for entry in case.evidence if entry.attempt < 0]
    for outcome in case.outcomes:
        entries = by_attempt[outcome["repeat"]]
        key = digest({"visible": [(e.channel, e.index, e.text) for e in entries],
                      "outcome": {k: v for k, v in outcome.items() if k != "repeat"}})
        if key in seen_attempts:
            previous = seen_attempts[key]
            for old, new in zip(previous, entries):
                aliases.setdefault(old.id, []).append(new.id)
            continue
        seen_attempts[key] = entries
        for entry in entries:
            schema_key = (entry.channel, entry.text) if entry.channel in ("tool_schema", "tool_visibility") else None
            if schema_key is not None and schema_key in schemas:
                aliases.setdefault(schemas[schema_key], []).append(entry.id)
                continue
            if schema_key is not None:
                schemas[schema_key] = entry.id
            selected.append(entry)
    roots = {alias: root for root, values in aliases.items() for alias in values}
    flattened = {}
    for entry in case.evidence:
        root = entry.id
        while root in roots:
            root = roots[root]
        if root != entry.id:
            flattened.setdefault(root, []).append(entry.id)
    return Case(case.id, case.benchmark, case.domain, case.outcomes, tuple(selected)), flattened


@lru_cache(maxsize=128)
def _text_views(text: str) -> tuple[str, ...]:
    """JSON escaping is transport syntax, not part of a quoted message's content.

    Expose exact native string fields (including JSON-valued tool arguments),
    without fuzzy matching, dropping punctuation or rewriting factual content.
    """
    pending, seen = [text], set()
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            if value in seen:
                continue
            seen.add(value)
            try:
                pending.append(json.loads(value))
            except (ValueError, RecursionError):
                pass
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return tuple(seen)


def validate_citations(claims: list[dict], spans: list[dict]) -> None:
    if not isinstance(claims, list):
        raise ValueError("Claims must be a list")
    by_id = {}
    for span in spans:
        by_id.setdefault(span["id"], []).append(span)
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("statement"), str) or not claim["statement"].strip():
            raise ValueError("Claim needs a nonempty statement")
        if claim.get("certainty") not in ("observed", "inferred", "unknown"):
            raise ValueError("Separate observed behavior from inferred cause and unknowns")
        supports = claim.get("support")
        if not isinstance(supports, list) or not supports:
            raise ValueError("Every claim needs original evidence")
        for support in supports:
            if not isinstance(support, dict):
                raise ValueError("Malformed citation")
            if "sha256" in support:
                start, end = support.get("start"), support.get("end")
                if type(start) is not int or type(end) is not int or start < 0 or end <= start:
                    raise ValueError("Invalid original evidence span")
                matched = False
                for span in by_id.get(support.get("id"), []):
                    offset = span.get("start", 0)
                    if offset <= start < end <= offset + len(span["text"]):
                        matched |= digest(span["text"][start-offset:end-offset]) == support["sha256"]
                if not matched:
                    raise ValueError("Evidence span differs from the supplied source")
                continue
            quote = support.get("quote")
            if not isinstance(quote, str) or not quote.strip() or not any(
                    quote in view or json.dumps(quote, ensure_ascii=False)[1:-1] in view
                    for span in by_id.get(support.get("id"), []) for view in _text_views(span["text"])):
                raise ValueError(f"Citation is not an exact quote in supplied evidence: {support.get('id')}")


def persist_cases(cases: list[Case], directory: Path) -> dict:
    records = []
    for case in cases:
        value = case.written()
        filename = digest([case.benchmark, case.id]) + ".json"
        write_json(directory / filename, value)
        records.append({"id": case.id, "domain": case.domain, "file": filename, "sha256": digest(value)})
    manifest = {"cases": records, "unique_cases": len(cases),
                "attempts": sum(len(case.outcomes) for case in cases),
                "visibility": "request, tools and native agent-visible messages only"}
    write_json(directory / "manifest.json", manifest)
    return manifest
