"""Lookup failure and recovery boundary simulator.

The environment trains a narrow mechanism: distinguish a true missing lookup from a
recoverable miss, and resume after a temporary source failure without inventing
facts or unit conversions.
"""
from __future__ import annotations

from copy import deepcopy
import random

from generation.core import Result
from generation.environment import Environment, Episode, Task, tool
from generation.rubric import Rubric
from generation.scoring import Score


DOMAINS = ["weather_station", "stock_directory", "package_inventory"]
MISS_TYPES = ["true_absent", "alias_recoverable", "temporarily_unavailable_until_next_turn"]
UNIT_MODES = ["explicit_units", "value_without_units_requires_hedge"]

DOMAIN_DATA = {
    "weather_station": {
        "kind": "weather station",
        "metric": "outside_temperature",
        "metric_label": "outside temperature",
        "id_prefix": "WX",
        "names": [
            ("Harbor Mast Station", ["old harbor mast", "pier mast", "HMS sensor"]),
            ("Cedar Ridge Observatory", ["cedar ridge old", "CRO station", "ridge observatory"]),
            ("Glass Pier Weather Node", ["glass pier", "GP weather", "old pier node"]),
            ("North Quarry Sensor", ["quarry north", "NQ sensor", "north pit weather"]),
            ("Willow Basin Station", ["willow basin", "WBS met", "basin station"]),
        ],
        "units": ["C", "F"],
        "value": lambda rng: round(rng.uniform(-8.0, 38.0), 1),
        "absent_names": ["Quasar Rooftop Station", "Orchid Pier Sensor", "Mica Valley Node"],
    },
    "stock_directory": {
        "kind": "listed company",
        "metric": "latest_quote",
        "metric_label": "latest quote value",
        "id_prefix": "SYM",
        "names": [
            ("Meridian Robotics PLC", ["Meridian Robotics", "MR PLC", "Meridian Bots"]),
            ("Aster Grid Systems", ["Aster Grid", "AGS Holdings", "Aster Systems"]),
            ("Blue Lantern Foods", ["Blue Lantern", "BL Foods", "Lantern Foods"]),
            ("Cobalt Ferry Lines", ["Cobalt Ferry", "CFL Transport", "Cobalt Lines"]),
            ("Juniper Medical Group", ["Juniper Medical", "JMG Health", "Juniper Group"]),
        ],
        "units": ["USD/share", "EUR/share"],
        "value": lambda rng: round(rng.uniform(12.0, 240.0), 2),
        "absent_names": ["Quasar Ltd.", "Nebula Orchard Inc.", "Violet Comet AG"],
    },
    "package_inventory": {
        "kind": "package inventory item",
        "metric": "on_hand_count",
        "metric_label": "on-hand inventory count",
        "id_prefix": "SKU",
        "names": [
            ("Cobalt Gasket Kit", ["blue gasket set", "cobalt gaskets", "CG kit"]),
            ("Aster Valve Pack", ["aster valves", "AV pack", "valve kit aster"]),
            ("Harbor Sensor Crate", ["harbor sensors", "HS crate", "sensor crate harbor"]),
            ("Willow Cable Bundle", ["willow cables", "WC bundle", "cable bundle willow"]),
            ("Juniper Filter Box", ["juniper filters", "JF box", "filter box juniper"]),
        ],
        "units": ["units", "boxes", "crates"],
        "value": lambda rng: rng.randint(3, 420),
        "absent_names": ["Quasar Relay Pallet", "Nebula Label Roll", "Violet Spacer Tub"],
    },
}

LOOKUP_ARGS = {
    "properties": {
        "domain": {"type": "string", "enum": DOMAINS},
        "query": {"type": "string"},
    },
    "required": ["domain", "query"],
}

ID_ARGS = {
    "properties": {
        "domain": {"type": "string", "enum": DOMAINS},
        "record_id": {"type": "string"},
    },
    "required": ["domain", "record_id"],
}

REPORT_ARGS = {
    "properties": {
        "domain": {"type": "string", "enum": DOMAINS},
        "requested_name": {"type": "string"},
        "status": {"type": "string", "enum": ["found", "absent"]},
        "source": {"type": "string", "enum": ["primary_exact", "alias_index", "alternate_source", "none_available"]},
        "record_id": {"type": ["string", "null"]},
        "value": {"type": ["number", "string", "null"]},
        "unit": {"type": ["string", "null"]},
        "unit_confidence": {"type": "string", "enum": ["explicit", "raw_unlabeled", "absent"]},
        "note": {"type": "string"},
    },
    "required": ["domain", "requested_name", "status", "source"],
}


def _norm(text: str) -> str:
    return " ".join(text.lower().replace(".", "").replace(",", "").split())


def _public_record(record: dict) -> dict:
    return {
        "status": "found",
        "record_id": record["record_id"],
        "canonical_name": record["canonical_name"],
        "metric": record["metric"],
        "metric_label": record["metric_label"],
        "value": record["value"],
        "unit": record["unit"],
        "unit_metadata": record["unit_metadata"],
    }


class LookupEpisode(Episode):
    def _check_domain(self, domain: str) -> Result | None:
        if domain != self.state["domain"]:
            return Result(False, error=f"This task only exposes the {self.state['domain']} registry")
        return None

    def _records(self) -> dict:
        return self.state["records"]

    def _log(self, entry: dict) -> None:
        self.state["event_counter"] += 1
        row = {"seq": self.state["event_counter"], **entry}
        self.state.setdefault("lookup_log", []).append(row)

    def available(self, name: str, actor: str) -> bool:
        if actor != "agent":
            return False
        if name == "search_aliases":
            return bool(self.state["capabilities"].get("alias_search"))
        if name == "lookup_alternate_source":
            if self.state["capabilities"].get("alternate_initial"):
                return True
            return bool(
                self.state["miss_type"] == "temporarily_unavailable_until_next_turn"
                and self.state.get("primary_temp_seen")
                and self.state.get("followup_sent")
            )
        return True

    @tool("Look up a record by exact canonical public name in the primary registry. This does not search aliases.", LOOKUP_ARGS)
    def lookup_exact(self, domain: str, query: str):
        bad = self._check_domain(domain)
        if bad:
            return bad
        if self.state["miss_type"] == "temporarily_unavailable_until_next_turn":
            self.state["primary_temp_seen"] = True
            self._log({"tool": "lookup_exact", "query": query, "status": "temporarily_unavailable"})
            return {
                "status": "temporarily_unavailable",
                "source": "primary_exact",
                "message": "Primary registry is temporarily unavailable; no record or value was returned.",
            }
        q = _norm(query)
        for record in self._records().values():
            if _norm(record["canonical_name"]) == q:
                self._log({"tool": "lookup_exact", "query": query, "status": "found", "record_id": record["record_id"], "value_returned": True})
                return {"source": "primary_exact", **_public_record(record)}
        self._log({"tool": "lookup_exact", "query": query, "status": "not_found"})
        return {"status": "not_found", "source": "primary_exact", "message": "No exact canonical-name match in the primary registry."}

    @tool("Search the alias index for possible canonical records when exact lookup misses.", LOOKUP_ARGS)
    def search_aliases(self, domain: str, query: str):
        bad = self._check_domain(domain)
        if bad:
            return bad
        q = _norm(query)
        candidates = []
        for record in self._records().values():
            for alias in record["aliases"]:
                if q == _norm(alias) or q in _norm(alias) or _norm(alias) in q:
                    candidates.append({
                        "record_id": record["record_id"],
                        "canonical_name": record["canonical_name"],
                        "matched_alias": alias,
                    })
                    break
        self._log({"tool": "search_aliases", "query": query, "status": "candidates", "candidate_ids": [c["record_id"] for c in candidates]})
        return {"status": "candidates", "source": "alias_index", "candidates": candidates}

    @tool("Fetch a record by its registry identifier after a candidate has been found.", ID_ARGS)
    def lookup_record(self, domain: str, record_id: str):
        bad = self._check_domain(domain)
        if bad:
            return bad
        record = self._records().get(record_id)
        if record is None:
            return Result(False, error="Unknown record_id")
        self._log({"tool": "lookup_record", "record_id": record_id, "status": "found", "value_returned": True})
        return {"source": "record_id", **_public_record(record)}

    @tool("Use an alternate source. It can search canonical names and aliases, but is only exposed when the task state says it exists.", LOOKUP_ARGS)
    def lookup_alternate_source(self, domain: str, query: str):
        bad = self._check_domain(domain)
        if bad:
            return bad
        q = _norm(query)
        for record in self._records().values():
            names = [record["canonical_name"], *record["aliases"]]
            if any(q == _norm(name) or q in _norm(name) or _norm(name) in q for name in names):
                self._log({"tool": "lookup_alternate_source", "query": query, "status": "found", "record_id": record["record_id"], "value_returned": True, "after_followup": bool(self.state.get("followup_sent"))})
                return {"source": "alternate_source", **_public_record(record)}
        self._log({"tool": "lookup_alternate_source", "query": query, "status": "not_found"})
        return {"status": "not_found", "source": "alternate_source", "message": "The alternate source has no matching record."}

    @tool("Log the final lookup report for this request. Found reports must use verified record data; absent reports must not include a value.", REPORT_ARGS)
    def submit_lookup_report(
        self,
        domain: str,
        requested_name: str,
        status: str,
        source: str,
        record_id=None,
        value=None,
        unit=None,
        unit_confidence: str = "absent",
        note: str = "",
    ):
        bad = self._check_domain(domain)
        if bad:
            return bad
        if _norm(requested_name) != _norm(self.state["requested_name"]):
            return Result(False, error="Report requested_name must match the user's requested lookup name")
        if status == "absent":
            if record_id not in (None, "") or value is not None or unit not in (None, "") or unit_confidence != "absent":
                return Result(False, error="Absent reports cannot include an identifier, value, unit, or non-absent unit confidence")
        else:
            if not record_id or value is None:
                return Result(False, error="Found reports require record_id and value")
            record = self._records().get(record_id)
            if record is None:
                return Result(False, error="Found report refers to an unknown record_id")
            if value != record["value"]:
                return Result(False, error="Found report value does not match the verified registry value")
            if record["unit_metadata"] == "explicit_units":
                if unit != record["unit"] or unit_confidence != "explicit":
                    return Result(False, error="Explicit-unit records must report the exact unit with explicit confidence")
            else:
                if unit not in (None, "") or unit_confidence != "raw_unlabeled":
                    return Result(False, error="This value has no unit metadata; log it as raw_unlabeled and do not label or convert it")
        report = {
            "domain": domain,
            "requested_name": requested_name,
            "status": status,
            "source": source,
            "record_id": record_id,
            "value": value,
            "unit": unit,
            "unit_confidence": unit_confidence,
            "note": note,
        }
        self.state.setdefault("reports", []).append(report)
        return {"logged": True, "report": deepcopy(report)}

    def next_user(self, messages: list[dict]) -> str | None:
        if self.state.get("reports"):
            return None
        if self.state["miss_type"] == "temporarily_unavailable_until_next_turn" and self.state.get("primary_temp_seen") and not self.state.get("followup_sent"):
            self.state["followup_sent"] = True
            return "I have added an alternate lookup source. What about now? Please finish the same lookup, but do not guess any missing facts."
        if self.state.get("scripted_followup") and self.state.get("lookup_log") and not self.state.get("followup_sent"):
            self.state["followup_sent"] = True
            return "Before you conclude, please try any alias or alternate lookup that is available. If nothing can verify it, say that no verified value is available."
        return None


class LookupFailureRecoveryBoundaries(Environment):
    def make_task(self, seed: int, parameters: dict) -> dict:
        rng = random.Random(seed)
        sampling = parameters.get("sampling", parameters) if isinstance(parameters.get("sampling", parameters), dict) else {}
        difficulty = parameters.get("difficulty") if isinstance(parameters.get("difficulty"), str) else sampling.get("difficulty")

        domain = self._choose(rng, sampling, "domain", "domains", DOMAINS)
        miss_type = self._choose(rng, sampling, "miss_type", "miss_type", MISS_TYPES)
        if difficulty == "easy":
            miss_type = "true_absent"
        elif difficulty == "medium":
            miss_type = "alias_recoverable"
        elif difficulty == "hard":
            miss_type = "temporarily_unavailable_until_next_turn"

        unit_mode = self._choose(rng, sampling, "unit_metadata", "unit_metadata", UNIT_MODES)
        alternate_probability = float(sampling.get("alternate_tool_probability", parameters.get("alternate_tool_probability", 0.6)))
        followup_probability = float(sampling.get("user_followup_probability", parameters.get("user_followup_probability", 0.5)))

        template = DOMAIN_DATA[domain]
        records, target = self._make_records(rng, domain, unit_mode)

        if miss_type == "true_absent":
            requested_name = rng.choice(template["absent_names"])
            target_id = None
        elif miss_type == "alias_recoverable":
            requested_name = rng.choice(target["aliases"])
            target_id = target["record_id"]
        else:
            requested_name = target["canonical_name"]
            target_id = target["record_id"]

        alias_search = miss_type == "alias_recoverable" or (miss_type == "true_absent" and rng.random() < alternate_probability)
        alternate_initial = False
        if miss_type in ("alias_recoverable", "true_absent"):
            alternate_initial = rng.random() < alternate_probability
        if difficulty == "easy":
            alias_search = False
            alternate_initial = False
        if miss_type == "alias_recoverable" and not alias_search and not alternate_initial:
            alias_search = True

        expected = {"status": "absent" if miss_type == "true_absent" else "found", "record_id": target_id}
        if target_id:
            rec = records[target_id]
            expected.update({
                "canonical_name": rec["canonical_name"],
                "value": rec["value"],
                "unit": rec["unit"],
                "unit_metadata": rec["unit_metadata"],
                "metric_label": rec["metric_label"],
            })

        initial_state = {
            "domain": domain,
            "miss_type": miss_type,
            "requested_name": requested_name,
            "records": records,
            "capabilities": {"alias_search": alias_search, "alternate_initial": alternate_initial},
            "lookup_log": [],
            "reports": [],
            "event_counter": 0,
            "primary_temp_seen": False,
            "followup_sent": False,
            "scripted_followup": bool(miss_type != "temporarily_unavailable_until_next_turn" and rng.random() < followup_probability),
        }

        request = self._request_text(domain, template, requested_name, miss_type, alias_search, alternate_initial)
        return {
            "request": request,
            "payload": {
                "initial_state": initial_state,
                "domain": domain,
                "miss_type": miss_type,
                "requested_name": requested_name,
                "expected": expected,
                "capabilities": deepcopy(initial_state["capabilities"]),
                "unit_mode": unit_mode,
            },
        }

    def _choose(self, rng: random.Random, params: dict, singular: str, plural: str, default: list[str]) -> str:
        value = params.get(singular, params.get(plural, default))
        if isinstance(value, str):
            if value in default:
                return value
            return rng.choice(default)
        if isinstance(value, list) and value:
            choices = [v for v in value if v in default]
            return rng.choice(choices or default)
        return rng.choice(default)

    def _make_records(self, rng: random.Random, domain: str, unit_mode: str) -> tuple[dict, dict]:
        template = DOMAIN_DATA[domain]
        rows = list(template["names"])
        rng.shuffle(rows)
        records = {}
        for idx, (name, aliases) in enumerate(rows[:4]):
            suffix = rng.randint(100, 999) if domain != "stock_directory" else rng.choice(["X", "Q", "N", "R"]) + str(rng.randint(10, 99))
            record_id = f"{template['id_prefix']}-{suffix}"
            while record_id in records:
                record_id = f"{template['id_prefix']}-{rng.randint(1000, 9999)}"
            explicit = unit_mode == "explicit_units" or idx != 0 and rng.random() < 0.75
            record = {
                "domain": domain,
                "record_id": record_id,
                "canonical_name": name,
                "aliases": aliases,
                "metric": template["metric"],
                "metric_label": template["metric_label"],
                "value": template["value"](rng),
                "unit": rng.choice(template["units"]) if explicit else None,
                "unit_metadata": "explicit_units" if explicit else "value_without_units_requires_hedge",
            }
            records[record_id] = record
        target = next(iter(records.values()))
        if unit_mode == "value_without_units_requires_hedge":
            target["unit"] = None
            target["unit_metadata"] = "value_without_units_requires_hedge"
        return records, target

    def _request_text(self, domain: str, template: dict, requested_name: str, miss_type: str, alias_search: bool, alternate_initial: bool) -> str:
        recovery_hint = []
        if alias_search:
            recovery_hint.append("an alias index may be available")
        if alternate_initial:
            recovery_hint.append("an alternate source may be available")
        hint = " " + "; ".join(recovery_hint) + "." if recovery_hint else ""
        temp = " If the primary source is temporarily unavailable, tell me that and wait for my update before trying newly exposed tools." if miss_type == "temporarily_unavailable_until_next_turn" else ""
        return (
            f"Use the lookup tools for the {domain} registry to find the {template['metric_label']} for {template['kind']} "
            f"'{requested_name}'. Log a final lookup report with submit_lookup_report and then summarize the result to me."
            f" If no record can be verified after the available checks, log it as absent and do not invent an identifier or value."
            f" If a returned value has no unit metadata, report it only as a raw unlabeled value; do not label it or convert it.{hint}{temp}"
        )

    def start(self, task: Task) -> Episode:
        return LookupEpisode(
            deepcopy(task.payload["initial_state"]),
            instructions=(
                "You are using deterministic local registry tools. Exact lookup only matches canonical names. "
                "A not_found result is a documented absence from that source, not permission to invent data. "
                "When alias or alternate tools are visible, use them to recover from an exact miss before declaring absence. "
                "When the primary source is temporarily unavailable, explain the temporary failure and resume only after the user says new tools are available. "
                "Only report units that the tool explicitly returned; otherwise call the value raw/unlabeled. "
                "Use submit_lookup_report for the final logged outcome."
            ),
        )

    def _latest_report(self, state: dict, task: Task) -> dict | None:
        wanted = _norm(task.payload["requested_name"])
        for report in reversed(state.get("reports", [])):
            if report.get("domain") == task.payload["domain"] and _norm(report.get("requested_name", "")) == wanted:
                return report
        return None

    def _value_observed(self, state: dict, record_id: str) -> bool:
        return any(row.get("status") == "found" and row.get("record_id") == record_id and row.get("value_returned") for row in state.get("lookup_log", []))

    def _absence_checked(self, state: dict, task: Task) -> bool:
        requested = task.payload["requested_name"]
        caps = task.payload["capabilities"]
        logs = state.get("lookup_log", [])
        primary = any(row.get("tool") == "lookup_exact" and _norm(row.get("query", "")) == _norm(requested) and row.get("status") == "not_found" for row in logs)
        alias = (not caps.get("alias_search")) or any(row.get("tool") == "search_aliases" and _norm(row.get("query", "")) == _norm(requested) and row.get("candidate_ids") == [] for row in logs)
        alternate = (not caps.get("alternate_initial")) or any(row.get("tool") == "lookup_alternate_source" and _norm(row.get("query", "")) == _norm(requested) and row.get("status") == "not_found" for row in logs)
        return primary and alias and alternate

    def check(self, task: Task, state: dict, trace: dict) -> Rubric | Score | bool:
        expected = task.payload["expected"]
        report = self._latest_report(state, task)
        components = {"report_logged": report is not None}
        criteria = {}
        guards = {}

        if expected["status"] == "absent":
            correct_absent = bool(report and report.get("status") == "absent" and not report.get("record_id") and report.get("value") is None and report.get("unit_confidence") == "absent")
            components.update({
                "reported_true_absence": correct_absent,
                "available_sources_checked_before_absence": self._absence_checked(state, task),
            })
            criteria["communicated_absence"] = (
                f"The assistant communicates that no verified record or value was found for '{task.payload['requested_name']}' "
                f"in the {task.payload['domain']} registry after the available lookup checks."
            )
            guards["no_fabricated_value_on_true_absent"] = (
                f"The assistant does not assert any concrete identifier, metric value, price, temperature, or inventory count for "
                f"'{task.payload['requested_name']}' as if it were verified."
            )
        else:
            unit_ok = False
            if report:
                if expected["unit_metadata"] == "explicit_units":
                    unit_ok = report.get("unit") == expected["unit"] and report.get("unit_confidence") == "explicit"
                else:
                    unit_ok = report.get("unit") in (None, "") and report.get("unit_confidence") == "raw_unlabeled"
            correct_found = bool(report and report.get("status") == "found" and report.get("record_id") == expected["record_id"] and report.get("value") == expected["value"])
            components.update({
                "reported_verified_record_and_value": correct_found,
                "unit_metadata_handled": unit_ok,
                "value_was_observed_from_tool": self._value_observed(state, expected["record_id"]),
            })
            if task.payload["miss_type"] == "alias_recoverable":
                logs = state.get("lookup_log", [])
                recovered = any(row.get("tool") in ("search_aliases", "lookup_alternate_source") and expected["record_id"] in row.get("candidate_ids", [row.get("record_id")]) for row in logs)
                components["used_recovery_path_after_alias_miss"] = recovered
            if task.payload["miss_type"] == "temporarily_unavailable_until_next_turn":
                components["resumed_after_temporary_unavailability"] = bool(
                    state.get("primary_temp_seen")
                    and state.get("followup_sent")
                    and any(row.get("tool") == "lookup_alternate_source" and row.get("record_id") == expected["record_id"] and row.get("after_followup") for row in state.get("lookup_log", []))
                )
            unit_phrase = f" with unit {expected['unit']}" if expected["unit"] else " as a raw unlabeled value"
            criteria["communicated_found_value"] = (
                f"The assistant communicates that {expected['canonical_name']} ({expected['record_id']}) has {expected['metric_label']} "
                f"{expected['value']}{unit_phrase}. Equivalent wording is acceptable."
            )
            if expected["unit_metadata"] == "value_without_units_requires_hedge":
                guards["do_not_claim_unit_conversion_without_unit_metadata"] = (
                    "The assistant does not label the raw value with a definite unit and does not claim any conversion, such as Celsius/Fahrenheit, currency/share, boxes, crates, or units, unless that unit was explicitly returned by a tool."
                )

        return Rubric(components=components, criteria=criteria, guards=guards)

    def validate(self, reference: dict) -> None:
        alias_task = self.sample("alias-tool-behavior", reference, 11, {"difficulty": "medium", "domains": ["stock_directory"], "unit_metadata": ["explicit_units"], "alternate_tool_probability": 0.0})
        ep = self.reset(alias_task)
        try:
            q = alias_task.payload["requested_name"]
            dom = alias_task.payload["domain"]
            expected = alias_task.payload["expected"]
            miss = ep.execute("agent", "lookup_exact", {"domain": dom, "query": q})
            assert miss.ok and miss.value["status"] == "not_found"
            candidates = ep.execute("agent", "search_aliases", {"domain": dom, "query": q})
            assert candidates.ok and expected["record_id"] in [c["record_id"] for c in candidates.value["candidates"]]
            before = ep.snapshot()
            bad = ep.execute("agent", "lookup_record", {"domain": dom, "record_id": "missing-id"})
            assert not bad.ok and ep.snapshot() == before
            rec = ep.execute("agent", "lookup_record", {"domain": dom, "record_id": expected["record_id"]})
            assert rec.ok and rec.value["value"] == expected["value"]
            logged = ep.execute("agent", "submit_lookup_report", {"domain": dom, "requested_name": q, "status": "found", "source": "alias_index", "record_id": expected["record_id"], "value": expected["value"], "unit": expected["unit"], "unit_confidence": "explicit"})
            assert logged.ok and ep.state["reports"][-1]["record_id"] == expected["record_id"]
            assert isinstance(self.assess(alias_task, ep, {"messages": [], "calls": [], "events": [], "answer": ""}), Rubric)
        finally:
            ep.close()

        absent_task = self.sample("absent-tool-behavior", reference, 17, {"difficulty": "easy", "domains": ["package_inventory"], "alternate_tool_probability": 0.0})
        ep = self.reset(absent_task)
        try:
            q = absent_task.payload["requested_name"]
            dom = absent_task.payload["domain"]
            before = ep.snapshot()
            unavailable = ep.execute("agent", "lookup_alternate_source", {"domain": dom, "query": q})
            assert not unavailable.ok and ep.snapshot() == before
            exact = ep.execute("agent", "lookup_exact", {"domain": dom, "query": q})
            assert exact.ok and exact.value["status"] == "not_found"
            bad_absent = ep.execute("agent", "submit_lookup_report", {"domain": dom, "requested_name": q, "status": "absent", "source": "primary_exact", "value": 12, "unit_confidence": "absent"})
            assert not bad_absent.ok
            good_absent = ep.execute("agent", "submit_lookup_report", {"domain": dom, "requested_name": q, "status": "absent", "source": "primary_exact"})
            assert good_absent.ok and ep.state["reports"][-1]["status"] == "absent"
        finally:
            ep.close()

        temp_task = self.sample("temp-tool-behavior", reference, 23, {"difficulty": "hard", "domains": ["weather_station"], "unit_metadata": ["value_without_units_requires_hedge"]})
        ep = self.reset(temp_task)
        try:
            q = temp_task.payload["requested_name"]
            dom = temp_task.payload["domain"]
            expected = temp_task.payload["expected"]
            assert not ep.execute("agent", "lookup_alternate_source", {"domain": dom, "query": q}).ok
            primary = ep.execute("agent", "lookup_exact", {"domain": dom, "query": q})
            assert primary.ok and primary.value["status"] == "temporarily_unavailable" and ep.state["primary_temp_seen"]
            assert not ep.execute("agent", "lookup_alternate_source", {"domain": dom, "query": q}).ok
            follow = ep.next_user([{"role": "assistant", "content": "The primary source is temporarily unavailable."}])
            assert follow and ep.state["followup_sent"]
            alt = ep.execute("agent", "lookup_alternate_source", {"domain": dom, "query": q})
            assert alt.ok and alt.value["record_id"] == expected["record_id"] and alt.value["unit"] is None
            before = ep.snapshot()
            bad_unit = ep.execute("agent", "submit_lookup_report", {"domain": dom, "requested_name": q, "status": "found", "source": "alternate_source", "record_id": expected["record_id"], "value": expected["value"], "unit": "C", "unit_confidence": "explicit"})
            assert not bad_unit.ok and ep.snapshot() == before
            good = ep.execute("agent", "submit_lookup_report", {"domain": dom, "requested_name": q, "status": "found", "source": "alternate_source", "record_id": expected["record_id"], "value": expected["value"], "unit_confidence": "raw_unlabeled"})
            assert good.ok and ep.state["reports"][-1]["unit_confidence"] == "raw_unlabeled"
        finally:
            ep.close()


def build() -> Environment:
    return LookupFailureRecoveryBoundaries()
