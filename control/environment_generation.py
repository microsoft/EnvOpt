"""Independent environment workers: implement, execute, review, bounded repair."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import time
from copy import deepcopy

from . import construction
from . import environment_review
from .workspace import copy_inputs, write_json


def allocation(item):
    return {"environment": item["environment"], "count": item["sampling"]["count"],
            "parameters": item["sampling"]["parameters"]}


class Generator:
    def __init__(self, run, api, report, experience, *, corpus=None, review_api=None, task_concurrency=32,
                 target_definitions=None, review_protocol=environment_review.PROTOCOL):
        self.run, self.api, self.report, self.experience, self.corpus = run, api, report, experience, corpus
        self.review_api = review_api or api
        self.task_concurrency = task_concurrency
        self.target_definitions = target_definitions
        self.guide = (run.code / "evolution/generation_guide.md").read_text()
        review_file = ('world_review_guide.md' if review_protocol == environment_review.WORLD_PROTOCOL
                       else 'solvability_guide.md')
        self.review_guide = (run.code / 'evolution' / review_file).read_text()
        self.finding_guide = (run.code / 'evolution/finding_verification_guide.md').read_text()
        self.review_protocol = review_protocol
        self.review_guide_sha256 = hashlib.sha256((self.review_guide+'\0'+self.finding_guide).encode()).hexdigest()
        interface_names = ['environment.py', 'core.py', 'scoring.py']
        if (run.code / 'generation/lifecycle.py').is_file():
            interface_names.append('lifecycle.py')
        if target_definitions is not None:
            interface_names.append('interaction_checks.py')
        self.interface = {name: (run.code / "generation" / name).read_text() for name in interface_names}
        self.interface["scoring.py"] = self.interface["scoring.py"].split("\ndef rubric_score(")[0]

    def target_evidence(self, item):
        if self.target_definitions is None:
            return None
        from .target_evidence import packet
        return packet(self.run.root, item, self.target_definitions)

    def implement(self, item, previous, feedback, output, *, seed):
        examples = {}
        for name in item.get("examples") or ["record_workflow"]:
            path = self.run.root / "examples/environments" / (name + ".py")
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Unknown general example {name}")
            examples[name] = path.read_text()
        context = {"plan_item": item, "previous_code": previous, "feedback": feedback,
                   "analysis": [d for d in self.report["domains"] if d["domain"] in item["target"]["domains"]],
                   "experience": self.experience, "interfaces": self.interface, "examples": examples,
                   "grounding": self.corpus.select(item["brief"], seed=seed + int(hashlib.sha256(item["environment"].encode()).hexdigest()[:8], 16)) if self.corpus else []}
        evidence = self.target_evidence(item)
        if evidence is not None:
            context.update(target_evidence=evidence, interaction_checks_required=True)
        value = self.api.json("environment_implementation", "Role: implementation author. Produce the complete module and change summary.\n\n" + self.guide, context)
        write_json(output / "implementation.json", {"input": context, "output": value})
        code = value.get("code")
        if not isinstance(code, str) or not code.strip() or not isinstance(value.get("change"), str):
            raise ValueError("Implementation needs complete code and a change summary")
        limitations = value.get('limitations', [])
        if isinstance(limitations, str):
            limitations = [limitations] if limitations.strip() else []
        if not isinstance(limitations, list) or any(not isinstance(v, str) for v in limitations):
            raise ValueError('Implementation limitations must be a list of strings')
        value['limitations'] = limitations
        tree = ast.parse(code)
        if not any(isinstance(node, ast.FunctionDef) and node.name == "build" for node in tree.body):
            raise ValueError("Environment needs a module-level build()")
        return value

    def review(self, item, code, output, quality, *, specification=None, all_tasks=False, previous_findings=None,
               implementation_notes=None, semantic_calibration=None, review_evidence=None, behavior_probe=None):
        records = [json.loads(path.read_text()) for path in sorted((output / "construction/generated").glob("*.json"))
                   if path.name != "quality.json"]
        ready = [record for record in records if record.get("state") == "ready" and "row" in record]
        samples = ready if all_tasks else environment_review.select(ready)
        instructions = self.review_guide
        context = {"environment": item["environment"], "code": code, "interfaces": self.interface, "checks": quality,
                   "sampled_tasks": samples, "sample_count": len(samples), "checked_tasks": len(ready),
                   "review_protocol": self.review_protocol,
                   "sampling_parameters": item['sampling']['parameters']}
        if specification is not None:
            context.update(specification=specification, previous_reviews=previous_findings or [])
            if implementation_notes is not None:
                context['implementation_notes'] = implementation_notes
            context['interfaces'] = {**self.interface, 'interaction_checks.py':
                (self.run.code / 'generation/interaction_checks.py').read_text(),
                'rubric.py': (self.run.code / 'generation/rubric.py').read_text()}
            if 'requires' in specification['specification'].get('rubric', {}):
                context['interfaces']['outcome_rubric.py'] = (self.run.code / 'generation/outcome_rubric.py').read_text()
            if isinstance(specification['specification'].get('verification'), dict):
                context['interfaces']['final_verifier.py'] = (self.run.code / 'generation/final_verifier.py').read_text()
                instructions += (' This is final_binary_v1: verification has method/success_condition only, no rubric. '
                    'Programmatic-first; LLM only for essential meaning that cannot be reliably checked in code. '
                    'Judge the core goal itself as well as its implementation. No partial credit, setup/query/nonempty-text '
                    'success proxies, optional explanation requirements or intermediate scoring tables. '
                    'Environment.check returns bool or FinalJudge(facts=...) for the selected method; final reward is0/1. '
                    'CPU semantic bounds are unresolved possibilities, not partial rewards.')
        if semantic_calibration is not None:
            context['runtime_verifier_calibration'] = semantic_calibration
        if behavior_probe is not None:
            from .behavior_probe import visible_evidence
            probe_task = behavior_probe.get('representative_task') or next(
                r['row']['spec'] for r in ready if r['row']['spec']['id'] == behavior_probe['task_id'])
            if probe_task['id'] != behavior_probe['task_id'] or probe_task['environment'] != behavior_probe['environment']:
                raise ValueError('Representative probe identity differs from its recorded Task')
            behavior_probe = visible_evidence(behavior_probe)
            expectations = self.review_api.json('environment_behavior_expectations',
                'Assess these actual synthetic episodes against the Planner-owned task contract, without seeing implementation or rewards. '
                'The contract is authoritative; generated public wording cannot add unplanned obligations. '
                'Decide whether each episode completed the required outcome and critical constraints using actual effects, '
                'legitimate observed information and chronology. Equivalent sufficient observations count unless the contract '
                'explicitly requires an exclusive route. Distinguish actor knowledge from private reference facts. '
                'Also identify material interaction defects such as impossible recovery, fabricated user observations or '
                'continued interaction after completion or an environment-created no-progress loop after policy failure. '
                'A policy mistake does not establish that the environment is sound. Check whether explicit stopping '
                'was respected and final observations were made public before exit. Assess actual outcomes separately '
                'from any framework rule that zeros budget cutoffs. Do not prescribe style or a preferred solution. '
                'Return {"episodes":[{"index":0,"passed":true,"reason":"concise contract/effect evidence"}],'
                '"interaction_findings":["supported finding, or empty list"]}. Cover each index once; '
                'passed may be null for insufficient evidence. These assessments do not replace training rewards.',
                {'specification': specification, 'task': probe_task,
                 'episodes': [{k: r.get(k) for k in ('index', 'events', 'final_state', 'termination', 'error')}
                              for r in behavior_probe['trajectories']]})
            assessments = expectations.get('episodes', [])
            if (not isinstance(assessments, list) or len(assessments) != len(behavior_probe['trajectories'])
                    or sorted(r.get('index', -1) for r in assessments) != list(range(len(assessments)))
                    or any(r.get('passed') is not None and type(r['passed']) is not bool for r in assessments)
                    or any(not isinstance(r.get('reason'), str) or not r['reason'].strip() for r in assessments)):
                raise ValueError('Behavior assessment must cover every probe episode once')
            write_json(output / 'behavior_expectations.json', expectations)
            context['independent_behavior_expectations'] = expectations
            context['representative_task'] = probe_task
            context['current_policy_probe'] = {**{k: v for k, v in behavior_probe.items() if k != 'trajectories'},
                'trajectories': [{k: r.get(k) for k in ('index', 'events', 'final_state', 'reward', 'passed',
                    'scoring', 'grading', 'termination', 'error', 'interaction_seconds')}
                    for r in behavior_probe['trajectories']]}
            instructions += (' You may request ONE focused independent CPU contrast before your final verdict by returning '
                '{"replay_code":"Python using only the supplied probe.observe/call/say/end/expect/fresh API"}. '
                'Use it when a legal alternative or critical negative boundary needs execution evidence. '
                'The replay uses the first supplied sampled Task, whose public observations—not hidden payload/constants—'
                'must determine arguments. Do not import modules, inspect probe internals or edit state. '
                'A script error is not automatically an environment defect. After execution return the ordinary full review. '
                'Current-policy failure or constant reward alone is not a correctness blocker; put meaningful signal and '
                'target-exposure advice in the existing two notes for Planner. Inspect actual state and chronology, not just reward.')
        evidence = review_evidence if review_evidence is not None else self.target_evidence(item) if specification is None else None
        if evidence is not None:
            context.update(target_evidence=evidence, design_hypothesis={'brief': item['brief'],
                'validation_focus': item['validation_focus'], 'expected_effect': item.get('expected_effect')})
        def save_review(path, value):
            if review_evidence is not None:
                value = {**value, 'input': {k: v for k, v in value['input'].items() if k != 'target_evidence'}}
                value['input']['target_evidence_references'] = [c['case_reference'] for c in review_evidence['cases']]
            write_json(path, value)
        for correction in range(2):
            value = self.review_api.json("environment_quality_review", instructions, context)
            save_review(output / f"review_{correction}.json", {"input": context, "output": value})
            if behavior_probe is not None and 'replay_code' in value and 'independent_execution' not in context:
                from .review_execution import replay
                context['independent_execution'] = replay(self.run, output, samples[0]['row']['spec'], value['replay_code'])
                context['execution_instruction'] = 'Replay allowance consumed. Review actual execution and any script mistakes; return the complete ordinary review, no more replay requests.'
                value = self.review_api.json('environment_quality_review', instructions, context)
                save_review(output / f'review_after_execution_{correction}.json', {'input': context, 'output': value})
            try:
                reviewed = environment_review.validate(value, protocol=self.review_protocol)
            except ValueError as error:
                context = {**context, "format_correction": str(error), "previous_output": value}
                continue
            if not reviewed['issues'] or behavior_probe is not None:
                return reviewed
            verification_context = {**context, 'proposed_issues': reviewed['issues']}
            for correction in range(2):
                verified = self.review_api.json('environment_finding_verification', self.finding_guide, verification_context)
                save_review(output / f'finding_verification_{correction}.json', {'input': verification_context, 'output': verified})
                try:
                    return environment_review.resolve_findings(reviewed, verified, protocol=self.review_protocol)
                except ValueError as error:
                    verification_context = {**verification_context, 'format_correction': str(error), 'previous_output': verified}
            raise ValueError('Finding verifier did not return a complete disposition')
        raise ValueError("Reviewer did not return actionable structured findings")

    def environment(self, item, previous, *, iteration, pass_index=None, initial_feedback=None):
        from evolution.api import APIUnavailable, ProviderRefusal, ModelOutputError
        started = time.monotonic()
        base = self.run.out / "generation" / f"{iteration:03d}"
        if pass_index is not None:
            base /= f'passes/{pass_index:02d}'
        base /= item['environment']
        sample_seed = 1000 + iteration + (pass_index or 0) * 1000000
        feedback, code, history = initial_feedback, previous, []
        for attempt in range(2):
            output = base / f"attempt_{attempt}"
            output.mkdir(parents=True, exist_ok=False)
            generated = {"code": code, "change": "Retained the existing implementation."}
            stage = "implementation"
            try:
                if item["action"] != "retain" or attempt:
                    generated = self.implement(item, code, feedback, output, seed=sample_seed)
                code = generated["code"]
                bank = output / "bank"
                bank.mkdir()
                (bank / (item["environment"] + ".py")).write_text(code)
                stage = "executable_checks"
                quality = construction.produce(self.run.root, [allocation(item)], output / "construction",
                                               seed=sample_seed, bank=bank, timeout=120, programmatic_only=True,
                                               concurrency=self.task_concurrency,
                                               interaction_checks=self.target_definitions is not None)
                if quality["state"] != "ready":
                    feedback = {"stage": stage, "findings": quality}
                else:
                    stage = "solvability_review"
                    catalog = json.loads((self.run.env / "catalog.json").read_text())
                    old = next((c for c in catalog if c["id"] == item["environment"]), {})
                    evidence_hash = (self.target_evidence(item) or {}).get('sha256')
                    trusted = (item["action"] == "retain" and not attempt
                               and old.get("validation") == "atomic_programmatic"
                               and old.get('review_protocol') == self.review_protocol
                               and old.get('review_guide_sha256') == self.review_guide_sha256
                               and old.get("source_sha256") == hashlib.sha256(code.encode()).hexdigest()
                               and old.get('target_evidence_sha256') == evidence_hash
                               and old.get("sampling", {}).get("parameters") == item["sampling"]["parameters"])
                    reviewed = ({"issues": [], "notes": ["Reused accepted code and sampling parameters; fresh Tasks passed executable checks."]}
                                if trusted else self.review(item, code, output, quality))
                    if not reviewed["issues"]:
                        record = {"environment": item["environment"], "state": "ready", "attempts": attempt+1,
                                  "code_sha256": hashlib.sha256(code.encode()).hexdigest(), "change": generated["change"],
                                  "review_protocol": self.review_protocol, "review_guide_sha256": self.review_guide_sha256,
                                  "target_evidence_sha256": evidence_hash,
                                  "limitations": generated.get('limitations', []),
                                  "quality": quality, "review": reviewed, "seconds": time.monotonic()-started,
                                  "source": str((bank / (item["environment"] + ".py")).relative_to(self.run.root)),
                                  "checked_tasks": str((output / "construction/generated/tasks.jsonl").relative_to(self.run.root)),
                                  "history": history}
                        write_json(base / "result.json", record)
                        return record
                    feedback = {"stage": stage, "findings": reviewed["issues"]}
            except (APIUnavailable, ProviderRefusal, ModelOutputError, construction.ConstructionUnavailable) as error:
                record = {"environment": item["environment"], "state": "declined" if isinstance(error, ProviderRefusal) else "unavailable",
                          "attempts": attempt+1, "seconds": time.monotonic()-started,
                          "error": str(error), "stage": stage, "history": history}
                record['failure_kind'] = ('format' if isinstance(error, ModelOutputError)
                    else 'construction_process' if isinstance(error, construction.ConstructionUnavailable)
                    else 'provider_refusal' if isinstance(error, ProviderRefusal) else 'service_unavailable')
                write_json(base / "result.json", record)
                return record
            except (SyntaxError, ValueError, TypeError, KeyError) as error:
                prior = output / "implementation.json"
                if prior.exists():
                    returned = json.loads(prior.read_text()).get("output", {})
                    if isinstance(returned.get("code"), str):
                        code = returned["code"]
                feedback = {"stage": stage, "error": f"{type(error).__name__}: {error}"}
                if stage == "solvability_review":
                    record = {"environment": item["environment"], "state": "unavailable", "attempts": attempt+1,
                              "seconds": time.monotonic()-started, "error": str(error), "stage": stage, "history": history,
                              'failure_kind': 'review_format'}
                    write_json(base / "result.json", record)
                    return record
            history.append({"attempt": attempt, "state": "defect", "feedback": feedback})
            write_json(output / "feedback.json", feedback)
        record = {"environment": item["environment"], "state": "defect", "attempts": 2,
                  "seconds": time.monotonic()-started, "history": history}
        write_json(base / "result.json", record)
        return record

    def run_plan(self, plan, *, iteration, budget=96, batch_size=4):
        if type(budget) is not int or type(batch_size) is not int or min(budget, batch_size) < 1:
            raise ValueError("Positive task and batch budgets are required")
        existing = {path.stem: path.read_text() for path in (self.run.env / "bank").glob("*.py")}
        catalog = {r["id"]: r for r in json.loads((self.run.env / "catalog.json").read_text())}
        items = {item["environment"]: item for item in plan["items"]}
        if len(items) != len(plan["items"]):
            raise ValueError("An environment can have only one action/allocation per iteration")
        planned = sum(item["sampling"]["count"] for item in items.values())
        if not 1 <= planned <= budget:
            raise ValueError("Exact planned allocations must fit the task budget")
        results = []

        def accept(result, item):
            results.append(result)
            print(f"ENV {result['environment']}: {result['state']} after {result['attempts']} attempt(s)", flush=True)
            if result["state"] != "ready":
                return
            name = result["environment"]
            copy_inputs(self.run.root / result["source"], self.run.env / "bank" / (name + ".py"))
            catalog[name] = {**catalog.get(name, {}), "id": name, "description": item["brief"],
                "source_sha256": result["code_sha256"], "parent": item.get("parent"), "last_used_iteration": iteration,
                "target": item["target"], "last_change": result["change"], "sampling": deepcopy(item["sampling"]),
                "validation": "atomic_programmatic", "sampling_enabled": True,
                "review_protocol": result['review_protocol'], "review_guide_sha256": result['review_guide_sha256'],
                "target_evidence_sha256": result.get('target_evidence_sha256'),
                "capability_ids": list(item["target"]["capabilities"])}
            catalog[name].pop("pause_reason", None)
            write_json(self.run.env / "catalog.json", list(catalog.values()))

        for name, item in items.items():
            if item["action"] == "pause":
                if name not in catalog or type(item["sampling"]["count"]) is not int or item["sampling"]["count"] != 0:
                    raise ValueError("pause must reference an existing environment with zero task allocation")
                catalog[name].update(sampling_enabled=False, pause_reason=item["reason"])
                results.append({"environment": name, "state": "paused", "attempts": 0, "reason": item["reason"]})
        write_json(self.run.env / "catalog.json", list(catalog.values()))
        with ThreadPoolExecutor(max_workers=self.api.config.concurrency) as pool:
            pending = {pool.submit(self.environment, item,
                       existing.get(item["environment"], existing.get(item.get("parent"), "")),
                       iteration=iteration): item["environment"] for item in plan["items"] if item["action"] != "pause"}
            for future in as_completed(pending):
                accept(future.result(), items[pending[future]])
        plan_order = {name: index for index, name in enumerate(items)}
        results.sort(key=lambda r: plan_order[r["environment"]])
        write_json(self.run.out / "generation" / f"{iteration:03d}" / "results.json", results)
        accepted = [result for result in results if result["state"] == "ready"]
        if not accepted:
            write_json(self.run.out / "generation" / f"{iteration:03d}" / "selection.json", {
                "target": budget, "planned": planned, "selected": 0, "available": 0, "batch_size": batch_size,
                "per_environment": [{"environment": r["environment"], "state": r["state"],
                    "planned": items[r["environment"]]["sampling"]["count"], "actual": 0} for r in results],
                "unallocated_environments": sorted(set(catalog)-set(items)),
                "failed_candidates": [r["environment"] for r in results if r["state"] != "paused"]})
            raise RuntimeError("No accepted environment is available; failures retained, no training submitted")
        output = self.run.out / "generation" / f"{iteration:03d}" / "final"
        allocations = [allocation(items[r["environment"]]) for r in accepted]
        quality = construction.produce(self.run.root, allocations, output,
                                       seed=1000+iteration, programmatic_only=True, concurrency=self.task_concurrency)
        if quality["state"] != "ready":
            raise RuntimeError("Final combined-bank Task construction failed; do not submit RL")
        reviewed_tasks = {}
        for result in accepted:
            reviewed_tasks[result["environment"]] = [json.loads(line)["spec"] for line in
                (self.run.root / result["checked_tasks"]).read_text().splitlines() if line]
        final_tasks = [json.loads(line)["spec"] for line in (output / "generated/tasks.jsonl").read_text().splitlines() if line]
        for name, samples in reviewed_tasks.items():
            actual = [task for task in final_tasks if task["environment"]["id"] == name]
            fields = ("request", "payload", "initial_state_hash", "sampling")
            if [{k: task[k] for k in fields} for task in samples] != [{k: task[k] for k in fields} for task in actual]:
                raise ValueError("Reviewed Task semantics changed during final bank promotion")
        ledger = self.run.env / "sampling.jsonl"
        seen = {json.loads(line)["key"] for line in ledger.read_text().splitlines() if line} if ledger.exists() else set()
        selected, entries, duplicate_counts = [], [], {}
        for task in final_tasks:
            name = task["environment"]["id"]
            if name not in items or items[name]["action"] == "pause":
                raise ValueError("Construction returned an unallocated environment")
            key = hashlib.sha256(json.dumps([name, task["request"], task["payload"]], sort_keys=True).encode()).hexdigest()
            if key in seen:
                duplicate_counts[name] = duplicate_counts.get(name, 0) + 1
                continue
            seen.add(key)
            selected.append({"id": task["id"], "spec": task})
            entries.append({"key": key, "iteration": iteration, "task_id": task["id"], "environment": task["environment"]})
        order = list(zip(selected, entries))
        random.Random(1000+iteration).shuffle(order)
        selected, entries = ([pair[0] for pair in order], [pair[1] for pair in order])
        count = len(selected)
        per_environment = []
        by_result = {r["environment"]: r for r in results}
        for name, item in items.items():
            per_environment.append({"environment": name, "action": item["action"], "planned": item["sampling"]["count"],
                "actual": sum(t["spec"]["environment"]["id"] == name for t in selected),
                "state": by_result[name]["state"], "duplicates_dropped": duplicate_counts.get(name, 0),
                "batch_alignment_dropped": 0})
        selection = {"target": budget, "planned": planned, "available": len(final_tasks), "selected": count, "batch_size": batch_size,
                     "tasks_per_update": [min(batch_size, count-i) for i in range(0, count, batch_size)],
                     "per_environment": per_environment, "shuffle_seed": 1000+iteration,
                     "unallocated_environments": sorted(set(catalog)-set(items)),
                     "allocations": allocations, "ready_environments": len(accepted),
                     "failed_candidates": [r["environment"] for r in results if r["state"] not in ("ready", "paused")]}
        write_json(output.parent / "selection.json", selection)
        if not selected:
            raise RuntimeError("No distinct accepted tasks remain; pool retained, no duplicate padding")
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
        (output / "generated/tasks.jsonl").write_text(data)
        quality.update(candidate_requested=quality["requested"], candidate_accepted=quality["accepted"],
                       requested=count, accepted=count, task_sha256=hashlib.sha256(data.encode()).hexdigest())
        write_json(output / "generated/quality.json", quality)
        with ledger.open("a") as stream:
            for entry in entries:
                stream.write(json.dumps(entry) + "\n")
        return output / "generated", results
