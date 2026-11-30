"""Complete-traj analysis followed by one shared, domain-aware merge tree."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time
import threading

from .api import APIUnavailable, ModelOutputError, ProviderRefusal, digest, write_json
from .trajectories import persist, validate as validate_trajectory

_PROMPTS = Path(__file__).with_name("prompts")
TRAJECTORY_PROMPT = (_PROMPTS / "trajectory_analysis.md").read_text(encoding="utf-8")
MERGE_PROMPT = (_PROMPTS / "analysis_merge.md").read_text(encoding="utf-8")
REFINE_PROMPT = (_PROMPTS / "analysis_refine.md").read_text(encoding="utf-8")
PROTOCOL = "traceable_behavior_map_v1"
KINDS = ("environment", "task_behavior", "failure_behavior")
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class MergeConfig:
    batch_size: int = 10
    leaf_limit: int = 20
    intermediate_limit: int = 15
    top_limit: int = 10
    trajectory_concurrency: int = 48
    merge_concurrency: int = 48
    max_skipped_trajectories: int = 2
    scope: str = 'joint'
    max_input_items: int | None = 10000
    max_input_chars: int | None = 120000
    correction_attempts: int = 3
    max_output_words: int = 2500
    refine_fraction: float = 0.1
    refine_batch_size: int = 24
    refine_seed: int = 0

    def __post_init__(self):
        capacities = {k: v for k, v in asdict(self).items()
                      if k not in ('max_skipped_trajectories', 'scope', 'max_input_items', 'max_input_chars',
                                   'refine_fraction', 'refine_seed')}
        if any(type(value) is not int or value < 1 for value in capacities.values()):
            raise ValueError("Analysis capacities must be positive integers")
        if type(self.max_skipped_trajectories) is not int or self.max_skipped_trajectories < 0:
            raise ValueError("Skipped-trajectory allowance must be a nonnegative integer")
        if self.batch_size < 2 or not self.top_limit <= self.intermediate_limit <= self.leaf_limit:
            raise ValueError("Invalid hierarchical merge capacities")
        if self.scope not in ('joint', 'per_benchmark'):
            raise ValueError('Unknown merge scope')
        if (self.max_input_items is None) != (self.max_input_chars is None):
            raise ValueError('Provide both merge input bounds')
        if self.max_input_items is not None and (type(self.max_input_items) is not int or self.max_input_items < 2
                or type(self.max_input_chars) is not int or self.max_input_chars < 4096):
            raise ValueError('Invalid merge input bounds')
        if self.scope == 'per_benchmark' and self.max_input_items is None:
            raise ValueError('Per-benchmark analysis requires explicit input budgets')
        if not 0 <= self.refine_fraction <= 1 or type(self.refine_seed) is not int:
            raise ValueError('Invalid refinement settings')
        if self.correction_attempts > 3:
            raise ValueError('At most three local output corrections are allowed')


def analysis_settings(api_config, config):
    """Version artifact directories by the actual instructions and configuration."""
    return {"protocol": PROTOCOL, "models": asdict(api_config), "merge": asdict(config),
            "prompts": digest([TRAJECTORY_PROMPT, MERGE_PROMPT, REFINE_PROMPT])}


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


def validate_analysis(value, passed):
    fields = {"domain", "environment", "behavior"} | ({"expected_behavior"} if not passed else set())
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"Expected only {sorted(fields)}")
    for key in fields - {"behavior"}:
        _text(value[key], key)
    if not isinstance(value["behavior"], list) or not 1 <= len(value["behavior"]) <= 3:
        raise ValueError("behavior must have 1 to 3 significant items")
    for item in value["behavior"]:
        _text(item, "behavior item")


def normalize_analysis(value, passed):
    """Repair representation only; never invent a missing finding or outcome."""
    if not isinstance(value, dict):
        raise ValueError("Analysis must be a JSON object")
    fields = {"domain", "environment", "behavior"} | ({"expected_behavior"} if not passed else set())
    result = {k: v for k, v in value.items() if k in fields}
    repairs = []
    if extra := sorted(value.keys() - fields):
        repairs.append({"dropped_extra_fields": extra})
    if isinstance(result.get("behavior"), str):
        result["behavior"] = [result["behavior"]]
        repairs.append({"behavior": "string_to_single_item_list"})
    expected = result.get("expected_behavior")
    if isinstance(expected, list) and len(expected) == 1 and isinstance(expected[0], str):
        result["expected_behavior"] = expected[0]
        repairs.append({"expected_behavior": "single_item_list_to_string"})
    validate_analysis(result, passed)
    return result, repairs


class Analyzer:
    def __init__(self, api, directory: Path, *, config: MergeConfig | None = None, case_cache=None):
        self.api, self.directory = api, Path(directory)
        self.config = config or MergeConfig(trajectory_concurrency=api.config.concurrency,
                                           merge_concurrency=api.config.concurrency)
        self.case_cache = Path(case_cache) if case_cache else None
        self._merge_coverage_warnings = {}
        self._merge_coverage_lock = threading.Lock()
        if api.config.concurrency < max(self.config.trajectory_concurrency, self.config.merge_concurrency):
            raise ValueError("API transport capacity must cover both configured analysis worker limits")

    def _request(self, purpose, instructions, context, validate, *, exhausted_fallback=None):
        correction = None
        corrections = self.config.correction_attempts if purpose == 'analysis_merge' else 1
        for attempt in range(corrections + 1):
            supplied = context if correction is None else {**context, "format_correction": correction}
            value = None
            try:
                value = self.api.json(purpose, instructions, supplied)
            except ModelOutputError as error:
                problem = str(error)
            else:
                try:
                    checked = validate(value)
                    return value if checked is None else checked
                except (ValueError, KeyError, TypeError) as error:
                    problem = str(error)
                reject = getattr(self.api, "reject", None)
                if reject is not None:
                    reject(purpose, instructions, supplied, value)
            if attempt == corrections:
                if exhausted_fallback is not None and value is not None:
                    return exhausted_fallback(value, problem)
                raise ModelOutputError(f"{purpose} output remains invalid after {corrections} correction(s): {problem}")
            correction = {"error": problem, "instruction": "Repair ALL listed issues against the original inputs. Preserve correct summaries and supported source assignments. For missing sources, read their meaning and repair the appropriate same-kind summary, or add a supported summary within the existing per-domain limits. Never attach a source arbitrarily merely to satisfy coverage. Return the complete concise JSON object; no padding."}
            if value is not None:
                correction["previous_output"] = value

    def case(self, row):
        validate_trajectory(row)
        if row["passed"] is None or not row["messages"]:
            raise ValueError("Analysis needs recorded messages and an official success/failure result")
        path = self.directory / "cases" / (row["id"] + ".json")
        cached = path if path.exists() else self.case_cache / path.name if self.case_cache else path
        if cached.exists():
            saved = json.loads(cached.read_text())
            if (saved.get("source_sha256") != digest(row) or saved.get("id") != row["id"]
                    or saved.get("passed") != row["passed"] or saved.get("reward") != row["reward"]
                    or saved.get("category") != row["category"]):
                raise ValueError("Saved analysis does not match this trajectory")
            validate_analysis(saved["analysis"], row["passed"])
            if cached != path:
                write_json(path, saved)
            return saved
        refusal = self.directory / 'provider_decisions' / (row['id'] + '.json')
        if refusal.exists():
            saved = json.loads(refusal.read_text())
            if (saved.get('id') != row['id'] or saved.get('source_sha256') != digest(row)
                    or saved.get('reason') != 'provider_refusal' or not saved.get('code')):
                raise ValueError('Saved provider decision does not match this trajectory')
            raise ProviderRefusal(saved['code'], saved.get('request_id') or 'retained-provider-decision')
        repairs = []
        def checked(value):
            output, changes = normalize_analysis(value, row["passed"])
            repairs.extend(changes)
            return output
        output = self._request("trajectory_analysis", TRAJECTORY_PROMPT, {"trajectory": row},
                               checked)
        result = {"id": row["id"], "source_sha256": digest(row), "passed": row["passed"],
                  "reward": row["reward"], "category": row["category"], "analysis": output}
        if repairs:
            result["normalization"] = repairs
        write_json(path, result)
        return result

    @staticmethod
    def leaf_report(record):
        """Adapt one analysis to the same domain-report shape used at every level."""
        data = record["analysis"]
        values = {"environment": [data["environment"]],
                  "task_behavior": data["behavior"] if record["passed"] else [data["expected_behavior"]],
                  "failure_behavior": [] if record["passed"] else data["behavior"]}
        domain = {"domain": data["domain"]}
        for kind, texts in values.items():
            field = ("environment" if kind == "environment" else
                     "expected_behavior" if kind == "task_behavior" and not record["passed"] else "behavior")
            domain[kind] = []
            for index, text in enumerate(texts):
                node = {"domain": data["domain"], "kind": kind, "text": text, "children": [],
                        "traj_ids": [record["id"]],
                        "source": {"trajectory": record["id"], "field": field, "index": index},
                        "n_trajectories": 1, "n_success": int(record["passed"]), "n_failure": int(not record["passed"])}
                domain[kind].append({**node, "id": digest(node)[:32]})
        return {"id": "traj_" + record["id"], "domains": [domain]}

    def merge_reports(self, reports, *, node_id, level, limit, outcomes):
        """Every node jointly coalesces domains and merges their typed contents."""
        started = time.time()
        aliases, presented = {}, []
        for report in reports:
            domains = []
            for domain in report["domains"]:
                entry = {"domain": domain["domain"]}
                for kind in KINDS:
                    entry[kind] = []
                    for node in domain[kind]:
                        alias = f"i{len(aliases)}"
                        aliases[alias] = node
                        entry[kind].append({"id": alias, "text": node["text"],
                                            "n_trajectories": node["n_trajectories"]})
                domains.append(entry)
            presented.append({"id": report["id"], "domains": domains})

        def validate(value, *, require_coverage=True):
            if self.config.max_input_items is not None:
                from .bounded_merge import issues
                errors = issues(value, aliases, limit, require_coverage=require_coverage)
                words = sum(len(str(item.get('text', '')).split()) for d in value.get('domains', [])
                            if isinstance(d, dict) for kind in KINDS for item in d.get(kind) or []
                            if isinstance(item, dict)) if isinstance(value, dict) else 0
                if require_coverage and words > self.config.max_output_words:
                    errors.append(f'Output has {words} words; keep it within {self.config.max_output_words} words.')
                if errors:
                    raise ValueError(json.dumps({'issues': errors}, ensure_ascii=False))
                return
            if not isinstance(value, dict) or set(value) != {"domains"} or not isinstance(value["domains"], list) or not value["domains"]:
                raise ValueError("Return only a nonempty domains list")
            names, covered = set(), set()
            for domain in value["domains"]:
                if not isinstance(domain, dict) or set(domain) != {"domain", *KINDS}:
                    raise ValueError("Each domain needs its name and the three typed lists")
                _text(domain["domain"], "domain")
                name = domain["domain"].strip().casefold()
                if name in names:
                    raise ValueError("Merge duplicate canonical domain names within this report")
                names.add(name)
                if any(not isinstance(domain[kind], list) for kind in KINDS):
                    raise ValueError("Domain content fields must be lists")
                if not any(domain[kind] for kind in KINDS):
                    raise ValueError("An output domain must contain sourced summaries")
                if len(domain["environment"]) > limit or len(domain["task_behavior"]) + len(domain["failure_behavior"]) > limit:
                    raise ValueError(f"Domain {domain['domain']!r}: environment={len(domain['environment'])} (maximum {limit}); "
                                     f"task_behavior={len(domain['task_behavior'])} + failure_behavior={len(domain['failure_behavior'])} "
                                     f"(combined maximum {limit}, not {limit} each). Merge related summaries and retain sources.")
                for kind in KINDS:
                    for item in domain[kind]:
                        if not isinstance(item, dict):
                            raise ValueError("Each summary must be an object with text and sources")
                        _text(item.get("text"), "summary text")
                        sources = item.get("sources")
                        if not isinstance(sources, list) or not sources or any(not isinstance(s, str) or s not in aliases for s in sources):
                            raise ValueError("Each summary must cite nonempty, supplied source IDs")
                        wrong = {s: aliases[s]["kind"] for s in sources if aliases[s]["kind"] != kind}
                        if wrong:
                            raise ValueError(f"Source kind mismatch in {kind}: {wrong}. Domain names may coalesce; source kinds must not change.")
                        covered.update(sources)
            if require_coverage and covered != aliases.keys():
                raise ValueError(f"Missing source IDs: {sorted(aliases.keys() - covered)}. Retain them in the proper content kinds.")

        coverage_warning = None

        def allow_omissions(value, problem):
            nonlocal coverage_warning
            try:
                validate(value, require_coverage=False)
            except (ValueError, KeyError, TypeError) as error:
                raise ModelOutputError(f"analysis_merge output remains invalid: {error}") from error
            covered = {source for domain in value['domains'] for kind in KINDS
                       for item in domain[kind] for source in item['sources']}
            missing = sorted(aliases.keys() - covered)
            if not missing:
                raise ModelOutputError(f"analysis_merge output remains invalid: {problem}")
            coverage_warning = {
                'action': 'continue_with_partial_source_coverage',
                'missing_sources': [{'alias': source, 'id': aliases[source]['id'],
                                     'kind': aliases[source]['kind']} for source in missing],
                'input_sources': len(aliases), 'covered_sources': len(covered),
            }
            with self._merge_coverage_lock:
                self._merge_coverage_warnings[node_id] = coverage_warning
            LOG.warning('Analysis merge %s continues after corrections with %d/%d sources omitted: %s',
                        node_id, len(missing), len(aliases), missing)
            return value

        context = {"level": level, "limits_per_domain": {"environment": limit, "behaviors_combined": limit},
                   "max_output_words": self.config.max_output_words, "reports": presented}
        if self.config.max_input_items is not None:
            from .bounded_merge import fits
            if not fits(reports, self.config):
                raise ValueError('Merge request exceeds its frozen input budget; regroup, never truncate')
        path = self.directory / "merge/nodes" / f"{node_id}.json"
        inputs = [r["id"] for r in reports]
        source_ids = {alias: node["id"] for alias, node in aliases.items()}
        saved = json.loads(path.read_text()) if path.exists() else None
        cached = (saved is not None and saved.get("request") == context
                  and saved.get("inputs") == inputs and saved.get("source_ids") == source_ids)
        value = saved["output"] if cached else self._request(
            "analysis_merge", MERGE_PROMPT, context, validate, exhausted_fallback=allow_omissions)
        if cached:
            if saved.get('coverage_warning'):
                allow_omissions(value, 'cached partial source coverage')
                if coverage_warning != saved['coverage_warning']:
                    raise ValueError(f"Cached merge node {node_id} has inconsistent coverage warning")
            else:
                validate(value)
        domains = []
        for domain in value["domains"]:
            result = {"domain": domain["domain"].strip()}
            for kind in KINDS:
                result[kind] = []
                for item in domain[kind]:
                    children = sorted({aliases[s]["id"] for s in item["sources"]})
                    members = sorted({tid for s in item["sources"] for tid in aliases[s]["traj_ids"]})
                    node = {"domain": result["domain"], "kind": kind, "text": item["text"],
                            "children": children, "traj_ids": members, "merge_node": node_id,
                            "n_trajectories": len(members), "n_success": sum(outcomes[t] is True for t in members),
                            "n_failure": sum(outcomes[t] is False for t in members), "level": level}
                    result[kind].append({**node, "id": digest(node)[:32]})
            domains.append(result)
        report = {"id": node_id, "domains": sorted(domains, key=lambda d: d["domain"])}
        if cached:
            if saved.get("report") != report:
                raise ValueError(f"Cached merge node {node_id} disagrees with its sources")
            return report  # Preserve the original accepted output and timing.
        write_json(path,
                   {"inputs": inputs, "request": context, "output": value, "source_ids": source_ids,
                    "report": report, "started_epoch": started, "seconds": time.time() - started,
                    **({'coverage_warning': coverage_warning} if coverage_warning else {})})
        return report

    def merge_tree(self, analyses):
        """One bounded ready queue; a parent waits only for its own children."""
        if not analyses:
            raise ValueError("A merge tree needs at least one trajectory analysis")
        if self.config.max_input_items is not None:
            from .bounded_merge import tree
            return tree(self, analyses)
        started = time.monotonic()
        cfg = self.config
        outcomes = {record["id"]: record["passed"] for record in analyses}
        leaves = [self.leaf_report(r) for r in sorted(analyses, key=lambda r: r["id"])]
        reports = {report["id"]: report for report in leaves}
        layer, specs, parents, level = list(reports), {}, {}, 0
        while True:
            next_layer = []
            for batch, offset in enumerate(range(0, len(layer), cfg.batch_size)):
                name = f"level_{level:02d}_{batch:04d}"
                children = layer[offset:offset+cfg.batch_size]
                specs[name] = {"id": name, "level": level, "children": children}
                parents.update({child: name for child in children})
                next_layer.append(name)
            if len(next_layer) == 1:
                root = next_layer[0]
                break
            layer, level = next_layer, level + 1
        write_json(self.directory / "merge/tree.json", {"root": root, "nodes": list(specs.values()),
                    "leaves": list(reports), "concurrency": cfg.merge_concurrency})
        ready = deque(name for name, node in specs.items() if node["level"] == 0)
        pending, errors, events = {}, [], []
        complete = 0
        def publish_progress():
            write_json(self.directory / "progress.json", {"stage": "merge_failed" if errors else "hierarchical_merge",
                "nodes_total": len(specs), "complete": complete, "failed": len(errors),
                "running": len(pending), "ready": len(ready), "concurrency": cfg.merge_concurrency,
                "seconds": time.monotonic()-started})
        with ThreadPoolExecutor(max_workers=cfg.merge_concurrency) as pool:
            while ready or pending:
                while ready and len(pending) < cfg.merge_concurrency and not errors:
                    name = ready.popleft()
                    spec = specs[name]
                    limit = cfg.top_limit if name == root else cfg.leaf_limit if spec["level"] == 0 else cfg.intermediate_limit
                    future = pool.submit(self.merge_reports, [reports[c] for c in spec["children"]],
                                         node_id=name, level=spec["level"], limit=limit, outcomes=outcomes)
                    pending[future] = name
                    events.append({"node": name, "event": "submitted", "seconds": time.monotonic()-started})
                publish_progress()
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda f: pending[f]):
                    name = pending.pop(future)
                    try:
                        reports[name] = future.result()
                        complete += 1
                        events.append({"node": name, "event": "complete", "seconds": time.monotonic()-started})
                        parent = parents.get(name)
                        if parent and all(child in reports for child in specs[parent]["children"]):
                            ready.append(parent)
                    except Exception as error:
                        failure = {"node": name, "type": type(error).__name__, "error": str(error)}
                        errors.append(failure)
                        write_json(self.directory / "merge/errors" / f"{name}.json", failure)
                        events.append({"node": name, "event": "failed", "seconds": time.monotonic()-started})
                publish_progress()
        graph = {}
        for report in reports.values():
            for domain in report["domains"]:
                graph.update({node["id"]: node for kind in KINDS for node in domain[kind]})
        roots = [node["id"] for domain in reports.get(root, {}).get("domains", []) for kind in KINDS for node in domain[kind]]
        write_json(self.directory / "merge/lineage.json", {"state": "partial" if errors else "ready",
                    "root": root, "roots": roots, "nodes": list(graph.values()), "events": events})
        return reports.get(root), errors

    def refine(self, report, analyses):
        """Repair and supplement the merged draft against a random sample of mechanism records."""
        import random
        outcomes = {r["id"]: r["passed"] for r in analyses}
        records = [item for leaf in (self.leaf_report(r) for r in sorted(analyses, key=lambda r: r["id"]))
                   for d in leaf["domains"] for kind in KINDS for item in d[kind]]
        count = min(len(records), max(1, round(len(records) * self.config.refine_fraction))) if self.config.refine_fraction else 0
        sample = sorted(random.Random(self.config.refine_seed).sample(records, count), key=lambda r: r["id"])
        summary = {"sampled_records": len(sample), "total_records": len(records), "repairs": 0, "supplements": 0}
        for start in range(0, len(sample), self.config.refine_batch_size):
            batch = sample[start:start + self.config.refine_batch_size]
            entries, index = [], {}
            for domain in report["domains"]:
                for kind in KINDS:
                    for item in domain[kind]:
                        alias = f"r{len(index)}"
                        index[alias] = item
                        entries.append({"id": alias, "domain": domain["domain"], "kind": kind, "text": item["text"]})
            checked = {f"m{i}": record for i, record in enumerate(batch)}
            context = {"report": entries, "records": [{"id": key, "domain": r["domain"], "kind": r["kind"], "text": r["text"]}
                                                       for key, r in checked.items()]}

            def validate(value):
                if not isinstance(value, dict) or set(value) != {"repairs", "supplements"}:
                    raise ValueError("Return exactly repairs and supplements")
                for repair in value["repairs"]:
                    if not isinstance(repair, dict) or repair.get("id") not in index or not str(repair.get("text", "")).strip():
                        raise ValueError("Each repair needs a known report entry id and nonempty text")
                    if any(s not in checked for s in repair.get("sources", [])):
                        raise ValueError("Repair sources must be sampled record ids")
                for item in value["supplements"]:
                    if not isinstance(item, dict) or item.get("kind") not in KINDS or not str(item.get("text", "")).strip() \
                            or not str(item.get("domain", "")).strip():
                        raise ValueError("Each supplement needs domain, kind and text")
                    sources = item.get("sources")
                    if not isinstance(sources, list) or not sources or any(s not in checked for s in sources):
                        raise ValueError("Each supplement must cite sampled record ids")
                    if any(checked[s]["kind"] != item["kind"] for s in sources):
                        raise ValueError("Supplement kind must match its sampled records")

            path = self.directory / "refine" / f"batch_{start // self.config.refine_batch_size:04d}.json"
            saved = json.loads(path.read_text()) if path.exists() else None
            if saved is not None and saved.get("request") == context:
                value = saved["output"]
            else:
                value = self._request("analysis_refine", REFINE_PROMPT, context, validate)
                write_json(path, {"request": context, "output": value})
            for repair in value["repairs"]:
                index[repair["id"]]["text"] = repair["text"].strip()
                summary["repairs"] += 1
            by_name = {d["domain"].strip().casefold(): d for d in report["domains"]}
            for item in value["supplements"]:
                name = item["domain"].strip()
                domain = by_name.get(name.casefold())
                if domain is None:
                    domain = {"domain": name, **{k: [] for k in KINDS}}
                    report["domains"].append(domain)
                    by_name[name.casefold()] = domain
                members = sorted({t for s in item["sources"] for t in checked[s]["traj_ids"]})
                node = {"domain": domain["domain"], "kind": item["kind"], "text": item["text"].strip(),
                        "children": sorted(checked[s]["id"] for s in item["sources"]), "traj_ids": members,
                        "merge_node": "refine", "n_trajectories": len(members),
                        "n_success": sum(outcomes[t] is True for t in members),
                        "n_failure": sum(outcomes[t] is False for t in members), "level": -1}
                domain[item["kind"]].append({**node, "id": digest(node)[:32]})
                summary["supplements"] += 1
        write_json(self.directory / "refine/summary.json", summary)
        path = self.directory / "merge/lineage.json"
        if path.exists():
            lineage = json.loads(path.read_text())
            nodes = {node["id"]: node for node in lineage["nodes"]}
            for domain in report["domains"]:
                for kind in KINDS:
                    for item in domain[kind]:
                        nodes[item["id"]] = {**nodes.get(item["id"], {}), **item}
            lineage.update(nodes=list(nodes.values()),
                           roots=[item["id"] for d in report["domains"] for kind in KINDS for item in d[kind]])
            write_json(path, lineage)
        return report, summary

    @staticmethod
    def public_domains(report, outcomes):
        domains = []
        for domain in report["domains"]:
            members = {tid for kind in KINDS for item in domain[kind] for tid in item["traj_ids"]}
            public = {"domain": domain["domain"], "n_trajectories": len(members),
                      "n_success": sum(outcomes[t] is True for t in members),
                      "n_failure": sum(outcomes[t] is False for t in members)}
            for kind in KINDS:
                public[kind] = [{key: item[key] for key in ("text", "n_trajectories", "n_success", "n_failure")}
                                for item in domain[kind]]
            domains.append(public)
        return domains

    def run(self, rows, mappings):
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Need nonempty trajectories with unique IDs")
        started = time.monotonic()
        identity = {**analysis_settings(self.api.config, self.config), "sources": digest(rows)}
        path = self.directory / "input.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("Analysis inputs/settings changed; use a new analysis directory")
        prior = self.directory / 'analysis.json'
        if path.exists() and prior.exists():
            by_id = {row['id']: row for row in rows}
            for decision in json.loads(prior.read_text()).get('coverage', {}).get('unavailable', []):
                if decision.get('reason') == 'provider_refusal' and decision.get('id') in by_id and decision.get('code'):
                    refusal = self.directory / 'provider_decisions' / (decision['id'] + '.json')
                    if not refusal.exists():
                        write_json(refusal, {**decision, 'source_sha256': digest(by_id[decision['id']])})
        write_json(path, identity)
        persist(rows, mappings, self.directory / "input")
        analyses, errors, unavailable = [], [], []
        stop = threading.Event()
        interruption = None
        def one(row):
            if stop.is_set():
                return None
            try:
                return self.case(row)
            except APIUnavailable:
                stop.set()
                raise
        with ThreadPoolExecutor(max_workers=self.config.trajectory_concurrency) as pool:
            pending = {pool.submit(one, row): row for row in rows}
            for future in as_completed(pending):
                row = pending[future]
                try:
                    value = future.result()
                    if value is None:
                        continue
                    analyses.append(value)
                except APIUnavailable as error:
                    interruption = {"type": type(error).__name__, "error": str(error)}
                except ProviderRefusal as error:
                    unavailable.append({"id": row["id"], "reason": "provider_refusal", "code": error.code})
                    refusal = self.directory / 'provider_decisions' / (row['id'] + '.json')
                    if not refusal.exists():
                        write_json(refusal, {'id': row['id'], 'source_sha256': digest(row),
                                            'reason': 'provider_refusal', 'code': error.code,
                                            'request_id': error.request_id})
                except ModelOutputError as error:
                    item = {"id": row["id"], "reason": "invalid_analysis_output",
                            "type": type(error).__name__, "error": str(error)}
                    unavailable.append(item)
                    write_json(self.directory / "errors" / (row["id"] + ".json"), item)
                except Exception as error:
                    item = {"id": row["id"], "type": type(error).__name__, "error": str(error)}
                    errors.append(item)
                    write_json(self.directory / "errors" / (row["id"] + ".json"), item)
                write_json(self.directory / "progress.json", {"stage": "waiting_for_api" if interruption else "trajectory_analysis", "total": len(rows),
                           "complete": len(analyses), "failed": len(errors), "unavailable": len(unavailable),
                           "concurrency": self.config.trajectory_concurrency, "interruption": interruption,
                           "seconds": time.monotonic() - started})
        coverage = {"total_trajectories": len(rows), "analyzed_trajectories": len(analyses),
                    "unavailable": unavailable, "failed": errors,
                    "max_skipped_trajectories": self.config.max_skipped_trajectories,
                    "categories": dict(Counter(row["category"] for row in rows))}
        if interruption or errors or not analyses or len(unavailable) > self.config.max_skipped_trajectories:
            result = {"state": "unavailable" if interruption else "partial", "coverage": coverage, "domains": [],
                      "interruption": interruption, "remaining_trajectories": len(rows)-len(analyses)-len(unavailable)}
            write_json(self.directory / "analysis.json", result)
            return result
        with self._merge_coverage_lock:
            self._merge_coverage_warnings.clear()
        report, merge_errors = self.merge_tree(analyses)
        with self._merge_coverage_lock:
            merge_omissions = [{'node': node, **warning} for node, warning
                               in sorted(self._merge_coverage_warnings.items())]
        if merge_omissions:
            coverage['merge_omissions'] = merge_omissions
        if merge_errors:
            result = {"state": "unavailable" if any(e["type"] == "APIUnavailable" for e in merge_errors) else "partial",
                      "coverage": coverage, "domains": [], "merge_errors": merge_errors,
                      "seconds": time.monotonic()-started}
            write_json(self.directory / "analysis.json", result)
            return result
        try:
            report, refinement = self.refine(report, analyses)
        except APIUnavailable as error:
            result = {"state": "unavailable", "coverage": coverage, "domains": [],
                      "merge_errors": [{"node": "refine", "type": type(error).__name__, "error": str(error)}],
                      "seconds": time.monotonic()-started}
            write_json(self.directory / "analysis.json", result)
            return result
        coverage['refinement'] = refinement
        domains = self.public_domains(report, {record["id"]: record["passed"] for record in analyses})
        result = {"state": "ready_with_unavailable" if unavailable else "ready", "coverage": coverage,
                  "domains": domains, "seconds": time.monotonic() - started,
                  "counting": "Distinct complete trajectories, not additive across overlapping features or domains."}
        write_json(self.directory / "analysis.json", result)
        public = {"format": "envopt.merge_report.v1", "state": result["state"], "domains": result["domains"],
                  "coverage": {"total": len(rows), "analyzed": len(analyses), "unavailable": len(unavailable)},
                  "counting": result["counting"]}
        if merge_omissions:
            public['coverage']['merge_omissions'] = merge_omissions
            public['coverage']['merge_note'] = (
                'After bounded corrections, some source findings were omitted from the merged analysis. '
                'This report may lose information; original analyses, eval cases and benchmark scores are unchanged.')
        if unavailable:
            by_id = {row["id"]: row for row in rows}
            public["coverage"]["missing"] = [
                {"id": item["id"], "category": by_id[item["id"]]["category"],
                 "passed": by_id[item["id"]]["passed"], "reason": item["reason"]}
                for item in sorted(unavailable, key=lambda item: item["id"])]
            public["coverage"]["note"] = "Missing summaries are excluded from merge counts only. All original eval cases and official benchmark scores remain unchanged."
        write_json(self.directory / "merge_report.json", public)
        lines = ["# Benchmark trajectory analysis", "", f"Analyzed {len(analyses)} of {len(rows)} complete trajectories.", ""]
        if merge_omissions:
            lines += [public['coverage']['merge_note'] + ' See merge_report.json coverage.merge_omissions.', '']
        if unavailable:
            lines += [f"Missing {len(unavailable)} summaries after bounded handling; original eval cases and benchmark scores are unchanged. See merge_report.json coverage.missing for IDs and reasons.", ""]
        for domain in public["domains"]:
            lines += ["## " + domain["domain"], "", f"Success {domain['n_success']}; failure {domain['n_failure']}.", ""]
            for kind in KINDS:
                lines += ["### " + kind.replace("_", " ").title(), ""]
                lines.extend(f"- {item['text']} ({item['n_trajectories']} trajectories)" for item in domain[kind])
                lines.append("")
        (self.directory / "report.md").write_text("\n".join(lines))
        return result
