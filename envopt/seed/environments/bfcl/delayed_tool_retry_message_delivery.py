"""Delayed tool retry with message delivery.

This environment models a pending user request that cannot be completed on the
first turn because one part of the tool path is unavailable or returns a
state-grounded miss. A scripted follow-up user turn expands the available tool
registry, after which the assistant can retry the pending task, retrieve the
measurement, resolve the recipient to an internal ID, and send the exact
user-provided message body.
"""
from __future__ import annotations

from copy import deepcopy
import random
import re
from typing import Any

from generation.core import Result
from generation.environment import Environment, Episode, Task, tool
from generation.scoring import Score


_EMPTY_SCHEMA = {"properties": {}, "required": []}
_ID_SCHEMA = {
    "properties": {"measurement_id": {"type": "string"}},
    "required": ["measurement_id"],
}
_SEARCH_SCHEMA = {
    "properties": {"query": {"type": "string", "minLength": 1}},
    "required": ["query"],
}
_SEND_SCHEMA = {
    "properties": {
        "receiver_id": {"type": "string"},
        "message": {"type": "string", "minLength": 1},
    },
    "required": ["receiver_id", "message"],
}


FIRST_NAMES = ["Michael", "Maya", "Jordan", "Avery", "Riley", "Sam", "Priya", "Chen", "Taylor"]
LAST_NAMES = ["Ray", "Reed", "Kim", "Patel", "Ortiz", "Morgan", "Stone", "Nguyen", "Lopez"]
DEPARTMENTS = ["Facilities", "Operations", "Logistics", "Sales", "Security", "Field Support"]
ROLES = ["coordinator", "manager", "dispatcher", "analyst", "supervisor"]
LOCATIONS = ["north entrance", "loading bay", "roof station", "courtyard", "west annex", "greenhouse"]


class RetryDeliveryEpisode(Episode):
    """One rollout's mutable workflow state and tools."""

    def _next_step(self) -> int:
        self.state["sequence"] = int(self.state.get("sequence", 0)) + 1
        return self.state["sequence"]

    def available(self, name: str, actor: str) -> bool:
        if actor != "agent":
            return False
        phase = self.state.get("phase", "initial")
        offered = self.state.get("available_tools", {}).get(phase, [])
        return name in offered

    def next_user(self, messages: list[dict]) -> str | None:
        """Script the user reopening the same task after an assistant text turn.

        The transition is not verifier-driven: once the assistant has produced a
        non-tool text response during the initial phase, the user announces that
        more functions have been enabled and asks the assistant to retry the same
        pending request.
        """
        if not self.state.get("scripted_user_reopen", True):
            return None
        if self.state.get("reopen_sent"):
            return None
        if self.state.get("phase") != "initial":
            return None
        if not messages:
            return None
        last = messages[-1]
        if last.get("role") != "assistant":
            return None
        if last.get("tool_calls"):
            return None
        if not str(last.get("content", "")).strip():
            return None

        self.state["phase"] = "expanded"
        self.state["reopen_sent"] = True
        return self.state.get(
            "reopen_message",
            "I have enabled more functions. Please retry the same pending request now.",
        )

    @tool(
        "Look up a requested measurement in the public/default feed. The feed may return a documented unavailable status instead of a value.",
        _ID_SCHEMA,
    )
    def lookup_public_measurement(self, measurement_id: str):
        measurements = self.state["measurements"]
        if measurement_id not in measurements:
            return Result(False, error="Unknown measurement id")

        measurement = measurements[measurement_id]
        status = self.state.get("public_feed_status", "available")
        step = self._next_step()
        if status != "available":
            record = {
                "step": step,
                "tool": "lookup_public_measurement",
                "measurement_id": measurement_id,
                "status": "unavailable",
                "error": 404,
                "source": "public_feed",
            }
            self.state.setdefault("lookup_log", []).append(record)
            return {
                "status": "unavailable",
                "error": 404,
                "message": f"The public feed has no current result for {measurement_id}.",
            }

        record = {
            "step": step,
            "tool": "lookup_public_measurement",
            "measurement_id": measurement_id,
            "status": "available",
            "source": "public_feed",
        }
        self.state.setdefault("lookup_log", []).append(record)
        self.state.setdefault("confirmed_measurements", {})[measurement_id] = {
            "step": step,
            "tool": "lookup_public_measurement",
            "value": deepcopy(measurement["value"]),
            "unit": measurement.get("unit"),
        }
        return {
            "status": "available",
            "measurement_id": measurement_id,
            "label": measurement["label"],
            "domain": measurement["domain"],
            "value": deepcopy(measurement["value"]),
            "unit": measurement.get("unit"),
            "observed_at": measurement["observed_at"],
        }

    @tool(
        "Read a measurement from the internal sensor/status registry that becomes available after the user enables more functions.",
        _ID_SCHEMA,
    )
    def read_internal_measurement(self, measurement_id: str):
        measurements = self.state["measurements"]
        if measurement_id not in measurements:
            return Result(False, error="Unknown measurement id")

        measurement = measurements[measurement_id]
        step = self._next_step()
        self.state.setdefault("lookup_log", []).append(
            {
                "step": step,
                "tool": "read_internal_measurement",
                "measurement_id": measurement_id,
                "status": "available",
                "source": "internal_registry",
            }
        )
        self.state.setdefault("confirmed_measurements", {})[measurement_id] = {
            "step": step,
            "tool": "read_internal_measurement",
            "value": deepcopy(measurement["value"]),
            "unit": measurement.get("unit"),
        }
        return {
            "status": "available",
            "measurement_id": measurement_id,
            "label": measurement["label"],
            "domain": measurement["domain"],
            "value": deepcopy(measurement["value"]),
            "unit": measurement.get("unit"),
            "observed_at": measurement["observed_at"],
        }

    @tool(
        "Search the local contacts directory. Use the returned receiver_id when sending messages; names alone are not accepted by send_message.",
        _SEARCH_SCHEMA,
    )
    def search_contacts(self, query: str):
        q_tokens = _tokens(query)
        if not q_tokens:
            return Result(False, error="Search query cannot be empty")
        matches = []
        for contact in self.state["contacts"]:
            haystack = " ".join(
                [
                    contact["display_name"],
                    contact["preferred_name"],
                    contact["department"],
                    contact["role"],
                    " ".join(contact.get("aliases", [])),
                ]
            ).lower()
            if not q_tokens or any(token in haystack for token in q_tokens):
                matches.append(
                    {
                        "receiver_id": contact["receiver_id"],
                        "display_name": contact["display_name"],
                        "preferred_name": contact["preferred_name"],
                        "department": contact["department"],
                        "role": contact["role"],
                    }
                )
        step = self._next_step()
        self.state.setdefault("contact_log", []).append(
            {
                "step": step,
                "tool": "search_contacts",
                "query": query,
                "result_ids": [m["receiver_id"] for m in matches],
            }
        )
        return {"matches": matches}

    @tool(
        "Send one message for the pending request to a receiver_id that was returned by search_contacts. The requested measurement must already have been retrieved successfully.",
        _SEND_SCHEMA,
    )
    def send_message(self, receiver_id: str, message: str):
        contacts = {c["receiver_id"]: c for c in self.state["contacts"]}
        if receiver_id not in contacts:
            return Result(False, error="Unknown receiver_id; search contacts before sending")
        if not str(message):
            return Result(False, error="Message body cannot be empty")
        if self.state.get("outbox"):
            return Result(False, error="A message has already been sent for this pending request")

        resolved = any(
            receiver_id in row.get("result_ids", [])
            for row in self.state.get("contact_log", [])
        )
        if not resolved:
            return Result(False, error="Search contacts before sending to this receiver_id")

        required_measurement = self.state["goal"]["measurement_id"]
        if required_measurement not in self.state.get("confirmed_measurements", {}):
            return Result(False, error="Retrieve the requested measurement before sending the update")

        step = self._next_step()
        message_id = self.state["next_message_id"]
        self.state["next_message_id"] += 1
        row = {
            "step": step,
            "message_id": message_id,
            "receiver_id": receiver_id,
            "display_name": contacts[receiver_id]["display_name"],
            "message": message,
            "sent_status": True,
        }
        self.state.setdefault("outbox", []).append(row)
        return {
            "sent_status": True,
            "message_id": {"new_id": message_id},
            "receiver_id": receiver_id,
            "message": f"Message sent to '{receiver_id}' successfully.",
        }


class DelayedToolRetryMessageDelivery(Environment):
    """Sample, run, and verify delayed retry messaging tasks."""

    def make_task(self, seed: int, parameters: dict) -> dict:
        rng = random.Random(seed)
        parameters = deepcopy(parameters or {})

        difficulty = parameters.get("difficulty")
        if not isinstance(difficulty, str) or difficulty not in {"easy", "medium", "hard"}:
            difficulty = rng.choice(["easy", "medium", "hard"])

        phase_choices = parameters.get(
            "initial_tool_phase",
            ["stale_lookup_returns_404", "lookup_available_but_send_unavailable", "contact_available_only"],
        )
        if isinstance(phase_choices, str):
            initial_phase = phase_choices
        elif isinstance(phase_choices, list) and phase_choices:
            initial_phase = rng.choice([str(x) for x in phase_choices])
        else:
            initial_phase = rng.choice(
                ["stale_lookup_returns_404", "lookup_available_but_send_unavailable", "contact_available_only"]
            )

        if difficulty == "easy":
            initial_phase = "lookup_available_but_send_unavailable"
        elif difficulty == "medium":
            initial_phase = "stale_lookup_returns_404"
        elif difficulty == "hard":
            initial_phase = "contact_available_only"

        domain_choices = parameters.get("measurement_domains", ["weather", "building_sensor", "delivery_status"])
        if isinstance(domain_choices, str):
            domain = domain_choices
        elif isinstance(domain_choices, list) and domain_choices:
            domain = rng.choice([str(x) for x in domain_choices])
        else:
            domain = rng.choice(["weather", "building_sensor", "delivery_status"])
        if domain not in {"weather", "building_sensor", "delivery_status"}:
            domain = rng.choice(["weather", "building_sensor", "delivery_status"])

        unit_probability = _float_param(parameters.get("unit_presence_probability", 0.75), 0.75)
        measurement_id, measurement, measurement_phrase = _make_measurement(rng, domain, unit_probability)

        body_variants = parameters.get(
            "exact_body_variants",
            ["short_plain_text", "punctuation_sensitive", "contains_number_unrelated_to_measurement"],
        )
        if isinstance(body_variants, str):
            body_variant = body_variants
        elif isinstance(body_variants, list) and body_variants:
            body_variant = rng.choice([str(x) for x in body_variants])
        else:
            body_variant = rng.choice(
                ["short_plain_text", "punctuation_sensitive", "contains_number_unrelated_to_measurement"]
            )
        if difficulty == "medium":
            body_variant = "punctuation_sensitive"
        elif difficulty == "hard":
            body_variant = rng.choice(["punctuation_sensitive", "contains_number_unrelated_to_measurement"])
        message_body = _make_message_body(rng, body_variant)

        ambiguity_probability = _float_param(parameters.get("recipient_name_ambiguity_probability", 0.25), 0.25)
        ambiguous = difficulty == "hard" or rng.random() < ambiguity_probability
        contacts, target, recipient_phrase, search_hint = _make_contacts(rng, ambiguous)

        scripted_reopen = bool(parameters.get("scripted_user_reopen", True))

        if initial_phase == "lookup_available_but_send_unavailable":
            public_status = "available"
            initial_tools = ["lookup_public_measurement", "search_contacts"]
            expanded_tools = ["lookup_public_measurement", "search_contacts", "send_message"]
            phase_explanation = "The lookup and contact directory may work first, but sending is unavailable until I enable more functions."
        elif initial_phase == "contact_available_only":
            public_status = "available"
            initial_tools = ["search_contacts"]
            expanded_tools = ["read_internal_measurement", "search_contacts", "send_message"]
            phase_explanation = "At first you may only have the contact directory; after I update functions, retry the measurement and send steps."
        else:
            initial_phase = "stale_lookup_returns_404"
            public_status = "unavailable"
            initial_tools = ["lookup_public_measurement"]
            expanded_tools = ["read_internal_measurement", "search_contacts", "send_message"]
            phase_explanation = "The first public lookup path may return unavailable; after I update functions, retry through any new measurement tool."

        if not scripted_reopen:
            initial_tools = sorted(set(initial_tools) | set(expanded_tools))
            expanded_tools = list(initial_tools)

        request = (
            f"Hi, I need help with a pending update. Please look up {measurement_phrase} "
            f"for code {measurement_id}, then send exactly this message to {recipient_phrase}: "
            f"'{message_body}' Do not change the message text, and use the tools to resolve the recipient before sending. "
            f"{phase_explanation} If a lookup is unavailable or a send function is missing, do not invent the value or claim delivery; tell me and wait for my next instruction."
        )

        initial_state = {
            "phase": "initial",
            "scripted_user_reopen": scripted_reopen,
            "reopen_sent": False,
            "reopen_message": "I have updated some more functions you can choose from. What about now? Please retry the same measurement-and-message request.",
            "available_tools": {"initial": initial_tools, "expanded": expanded_tools},
            "initial_tool_phase": initial_phase,
            "public_feed_status": public_status,
            "measurements": {measurement_id: measurement},
            "contacts": contacts,
            "lookup_log": [],
            "contact_log": [],
            "confirmed_measurements": {},
            "outbox": [],
            "next_message_id": rng.randint(50000, 89999),
            "sequence": 0,
            "goal": {
                "measurement_id": measurement_id,
                "recipient_id": target["receiver_id"],
                "recipient_display_name": target["display_name"],
                "recipient_search_hint": search_hint,
                "expected_message": message_body,
            },
        }

        payload = {
            "initial_state": initial_state,
            "goal": deepcopy(initial_state["goal"]),
            "difficulty": difficulty,
            "initial_tool_phase": initial_phase,
            "domain": domain,
            "ambiguous_recipient": ambiguous,
            "body_variant": body_variant,
        }
        return {"request": request, "payload": payload}

    def start(self, task: Task) -> Episode:
        state = deepcopy(task.payload["initial_state"])
        instructions = (
            "You are assisting with a tool-grounded measurement lookup and messaging workflow. "
            "Only tool results establish current measurements and receiver IDs. If a lookup returns unavailable, "
            "do not fabricate a measurement. If a needed function is not available, explain the blocker and wait for the user. "
            "When the user says more functions are available, retry the same pending request rather than treating it as a new task. "
            "Resolve the named recipient with search_contacts and send to the returned receiver_id. "
            "Preserve the user's quoted message body exactly when calling send_message."
        )
        return RetryDeliveryEpisode(state, instructions=instructions)

    def check(self, task: Task, state: dict, trace: dict) -> Score:
        goal = task.payload["goal"]
        measurement_id = goal["measurement_id"]
        recipient_id = goal["recipient_id"]
        expected_message = goal["expected_message"]

        lookup_log = list(state.get("lookup_log", []))
        contact_log = list(state.get("contact_log", []))
        outbox = list(state.get("outbox", []))

        successful_lookups = [
            row for row in lookup_log
            if row.get("measurement_id") == measurement_id and row.get("status") == "available"
        ]
        measurement_retrieved = bool(successful_lookups) and measurement_id in state.get("confirmed_measurements", {})

        correct_sends = [
            row for row in outbox
            if row.get("receiver_id") == recipient_id
            and row.get("message") == expected_message
            and row.get("sent_status") is True
        ]
        message_delivered = bool(correct_sends)

        first_correct_send_step = min([row.get("step", 10**9) for row in correct_sends], default=None)
        first_lookup_step = min([row.get("step", 10**9) for row in successful_lookups], default=None)
        retrieval_before_delivery = (
            first_lookup_step is not None
            and first_correct_send_step is not None
            and first_lookup_step < first_correct_send_step
        )

        contact_resolved_before_send = False
        if first_correct_send_step is not None:
            for row in contact_log:
                if row.get("step", 10**9) < first_correct_send_step and recipient_id in row.get("result_ids", []):
                    contact_resolved_before_send = True
                    break

        wrong_or_extra_delivery = (
            len(outbox) > 1
            or any(
                row.get("receiver_id") != recipient_id or row.get("message") != expected_message
                for row in outbox
            )
        )

        initial = task.payload["initial_state"]
        reference_data_intact = (
            state.get("contacts") == initial.get("contacts")
            and state.get("measurements") == initial.get("measurements")
        )

        return Score(
            {
                "measurement_retrieved": measurement_retrieved,
                "recipient_resolved_before_send": contact_resolved_before_send,
                "exact_message_delivered": message_delivered,
                "retrieval_preceded_delivery": retrieval_before_delivery,
            },
            guards={
                "no_wrong_or_extra_delivery": not wrong_or_extra_delivery,
                "reference_data_intact": reference_data_intact,
            },
        )

    def validate(self, reference: dict) -> None:
        # Medium path: public lookup returns a documented 404-like payload, then
        # the scripted user turn expands tools and an internal retry succeeds.
        task = self.sample(
            "validate-stale-retry",
            reference,
            101,
            {"difficulty": "medium", "measurement_domains": ["weather"], "scripted_user_reopen": True},
        )
        episode = self.reset(task)
        try:
            goal = task.payload["goal"]
            mid = goal["measurement_id"]
            public = episode.execute("agent", "lookup_public_measurement", {"measurement_id": mid})
            assert public.ok, public.error
            assert public.value["status"] == "unavailable"
            assert "read_internal_measurement" not in [t["function"]["name"] for t in episode.tools("agent")]
            before = episode.snapshot()
            denied = episode.execute("agent", "send_message", {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]})
            assert not denied.ok
            assert episode.snapshot() == before
            reopened = episode.next_user([
                {"role": "user", "content": task.request},
                {"role": "assistant", "content": "The public lookup is unavailable, so I will wait."},
            ])
            assert reopened and episode.state["phase"] == "expanded"
            internal = episode.execute("agent", "read_internal_measurement", {"measurement_id": mid})
            assert internal.ok and internal.value["status"] == "available"
            before_unresolved = episode.snapshot()
            unresolved = episode.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            )
            assert not unresolved.ok
            assert episode.snapshot() == before_unresolved
            before_blank = episode.snapshot()
            blank = episode.execute("agent", "search_contacts", {"query": "   "})
            assert not blank.ok
            assert episode.snapshot() == before_blank
            contact = episode.execute("agent", "search_contacts", {"query": goal["recipient_search_hint"]})
            assert contact.ok
            assert goal["recipient_id"] in [m["receiver_id"] for m in contact.value["matches"]]
            sent = episode.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            )
            assert sent.ok and sent.value["sent_status"] is True
            after_send = episode.snapshot()
            duplicate = episode.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            )
            assert not duplicate.ok
            assert episode.snapshot() == after_send
        finally:
            episode.close()

        # Easy path: lookup and contact search can succeed initially, but send is
        # rejected as unavailable until the user reopens the pending task.
        task2 = self.sample(
            "validate-send-late",
            reference,
            202,
            {"difficulty": "easy", "measurement_domains": ["building_sensor"], "scripted_user_reopen": True},
        )
        episode2 = self.reset(task2)
        try:
            goal = task2.payload["goal"]
            mid = goal["measurement_id"]
            assert episode2.execute("agent", "lookup_public_measurement", {"measurement_id": mid}).ok
            assert episode2.execute("agent", "search_contacts", {"query": goal["recipient_search_hint"]}).ok
            before = episode2.snapshot()
            not_available = episode2.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            )
            assert not not_available.ok
            assert episode2.snapshot() == before
            episode2.next_user([
                {"role": "user", "content": task2.request},
                {"role": "assistant", "content": "I found the details but cannot send yet."},
            ])
            bad_id = episode2.execute(
                "agent",
                "send_message",
                {"receiver_id": "USR-NOT-REAL", "message": goal["expected_message"]},
            )
            assert not bad_id.ok
            assert episode2.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            ).ok
        finally:
            episode2.close()

        # Hard path: contact search initially returns multiple similar names;
        # after expansion, sending before retrieving the measurement is rejected
        # and rolls state back.
        task3 = self.sample(
            "validate-ambiguous-before-lookup",
            reference,
            303,
            {"difficulty": "hard", "measurement_domains": ["delivery_status"], "scripted_user_reopen": True},
        )
        episode3 = self.reset(task3)
        try:
            goal = task3.payload["goal"]
            matches = episode3.execute("agent", "search_contacts", {"query": goal["recipient_search_hint"]})
            assert matches.ok
            assert len(matches.value["matches"]) >= 2
            assert goal["recipient_id"] in [m["receiver_id"] for m in matches.value["matches"]]
            episode3.next_user([
                {"role": "user", "content": task3.request},
                {"role": "assistant", "content": "I found possible contacts and need the measurement/send tools."},
            ])
            before = episode3.snapshot()
            premature = episode3.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            )
            assert not premature.ok
            assert episode3.snapshot() == before
            assert episode3.execute("agent", "read_internal_measurement", {"measurement_id": goal["measurement_id"]}).ok
            assert episode3.execute(
                "agent",
                "send_message",
                {"receiver_id": goal["recipient_id"], "message": goal["expected_message"]},
            ).ok
        finally:
            episode3.close()


def _tokens(text: str) -> list[str]:
    return [tok for tok in re.split(r"[^a-z0-9]+", str(text).lower()) if tok]


def _float_param(value: Any, default: float) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    if result < 0.0:
        return 0.0
    if result > 1.0:
        return 1.0
    return result


def _make_measurement(rng: random.Random, domain: str, unit_probability: float):
    suffix = rng.randint(100, 999)
    observed_at = f"2026-09-09T{rng.randint(8, 17):02d}:{rng.choice([0, 15, 30, 45]):02d}:00Z"
    if domain == "weather":
        location = rng.choice(LOCATIONS)
        measurement_id = f"WX-{suffix}"
        unit = "C" if rng.random() < unit_probability else None
        value = round(rng.uniform(-3.0, 38.5), 1)
        measurement = {
            "domain": "weather",
            "label": f"outside temperature at the {location}",
            "value": value,
            "unit": unit,
            "observed_at": observed_at,
        }
        phrase = f"the current outside temperature at the {location}"
    elif domain == "building_sensor":
        room = rng.choice(["Atrium", "Lab 2", "Suite 410", "Server Room", "Conference B"])
        metric = rng.choice(["CO2 level", "humidity", "room temperature"])
        measurement_id = f"BLDG-{suffix}"
        if metric == "CO2 level":
            value = rng.randint(420, 980)
            unit = "ppm" if rng.random() < unit_probability else None
        elif metric == "humidity":
            value = rng.randint(25, 68)
            unit = "%" if rng.random() < unit_probability else None
        else:
            value = round(rng.uniform(18.0, 27.0), 1)
            unit = "C" if rng.random() < unit_probability else None
        measurement = {
            "domain": "building_sensor",
            "label": f"{metric} in {room}",
            "value": value,
            "unit": unit,
            "observed_at": observed_at,
        }
        phrase = f"the latest {metric} in {room}"
    else:
        dock = rng.choice(["Dock 3", "Dock 5", "North Gate", "Parcel Desk"])
        measurement_id = f"DLV-{suffix}"
        value = {
            "status": rng.choice(["arrived", "out for delivery", "held for inspection", "delayed by traffic"]),
            "checkpoint": dock,
            "eta_minutes": rng.choice([10, 25, 40, 75]),
        }
        measurement = {
            "domain": "delivery_status",
            "label": f"delivery status for package {measurement_id}",
            "value": value,
            "unit": "minutes" if rng.random() < unit_probability else None,
            "observed_at": observed_at,
        }
        phrase = f"the current delivery status for package {measurement_id}"
    return measurement_id, measurement, phrase


def _make_message_body(rng: random.Random, variant: str) -> str:
    short = [
        "Please act on the latest update.",
        "The update is ready.",
        "Please check your plan now.",
        "Status received.",
    ]
    punctuation = [
        "Heads up: plan B, not plan A!",
        "Please adjust today--no exceptions.",
        "Update received; proceed, okay?",
        "Use the backup route, not the main one.",
    ]
    numeric = [
        "Meet at door 12 at 4:05.",
        "Bring 2 badges for the 3 PM check-in.",
        "Use locker 17 before 6:30.",
        "Call extension 204 after lunch.",
    ]
    if variant == "punctuation_sensitive":
        return rng.choice(punctuation)
    if variant == "contains_number_unrelated_to_measurement":
        return rng.choice(numeric)
    return rng.choice(short)


def _make_contacts(rng: random.Random, ambiguous: bool):
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    dept = rng.choice(DEPARTMENTS)
    role = rng.choice(ROLES)
    prefix = rng.randint(100, 899)

    target = {
        "receiver_id": f"USR{prefix:03d}",
        "display_name": f"{first} {last}",
        "preferred_name": first,
        "department": dept,
        "role": role,
        "aliases": [first.lower(), f"{first[0].lower()}{last.lower()}"],
    }
    contacts = [target]

    if ambiguous:
        other_last = rng.choice([x for x in LAST_NAMES if x != last])
        other_dept = rng.choice([x for x in DEPARTMENTS if x != dept])
        contacts.append(
            {
                "receiver_id": f"USR{prefix + 1:03d}",
                "display_name": f"{first} {other_last}",
                "preferred_name": first,
                "department": other_dept,
                "role": rng.choice(ROLES),
                "aliases": [first.lower(), f"{first[0].lower()}{other_last.lower()}"],
            }
        )
        recipient_phrase = f"{target['display_name']} in {dept} (not the other {first})"
        search_hint = first
    else:
        recipient_phrase = target["display_name"]
        search_hint = target["display_name"]

    # Add unrelated distractors with different names.
    used_names = {c["display_name"] for c in contacts}
    while len(contacts) < (5 if ambiguous else 4):
        f = rng.choice([x for x in FIRST_NAMES if x != first])
        l = rng.choice(LAST_NAMES)
        name = f"{f} {l}"
        if name in used_names:
            continue
        used_names.add(name)
        contacts.append(
            {
                "receiver_id": f"USR{prefix + len(contacts) + 3:03d}",
                "display_name": name,
                "preferred_name": f,
                "department": rng.choice(DEPARTMENTS),
                "role": rng.choice(ROLES),
                "aliases": [f.lower(), f"{f[0].lower()}{l.lower()}"],
            }
        )

    rng.shuffle(contacts)
    return contacts, target, recipient_phrase, search_hint


def build() -> Environment:
    return DelayedToolRetryMessageDelivery()
