from __future__ import annotations

from copy import deepcopy
import random
import re

from generation.core import Result
from generation.environment import Environment, Episode, Task, tool
from generation.rubric import Rubric


SAFE_LOCAL_RE = re.compile(r"^[A-Za-z0-9._ -]{1,80}$")
BASE_DIR_NAMES = [
    "VisionX", "AtlasLab", "Nimbus", "Orchid", "Cobalt", "Meridian",
    "Quartz", "Solstice", "Vector", "Harbor", "Pioneer", "Lumen",
]
SUB_DIR_NAMES = ["reports", "drafts", "captures", "exports", "reviews", "archive"]
FILE_STEMS = [
    "notes", "scan", "ledger", "frame", "summary", "batch", "sample", "index",
    "manifest", "snapshot", "brief", "packet", "chart", "record",
]
SEEDED_EXTENSIONS = [".bin", ".dat", ".log", ".csv", ".md", ".cfg"]


def _canon(parts: list[str]) -> str:
    if not parts:
        return "/"
    return "/" + "/".join(parts)


def _child_path(parent: str, name: str) -> str:
    return ("/" if parent == "/" else parent + "/") + name


def _pwd_from_state(state: dict) -> str:
    return _canon(state.get("cwd", []))


def _display_path(parts: list[str]) -> str:
    return "/".join(parts)


def _valid_local_name(name: str) -> bool:
    return isinstance(name, str) and bool(SAFE_LOCAL_RE.fullmatch(name)) and "/" not in name and name not in {".", ".."}


def _all_file_paths(fs: dict) -> list[str]:
    return sorted(path for path, node in fs.items() if node.get("type") == "file")


def _directory_total(fs: dict, directory: str) -> int:
    prefix = "/" if directory == "/" else directory + "/"
    total = 0
    for path, node in fs.items():
        if node.get("type") == "file" and (directory == "/" or path.startswith(prefix)):
            total += int(node.get("size", 0))
    return total


def _format_bytes(byte_count: int, unit: str) -> str:
    unit = unit.upper()
    if unit == "MB":
        value = byte_count / (1024 * 1024)
        return f"{value:.2f} MB"
    value = byte_count / 1024
    return f"{value:.2f} KB"


def _range_pair(value, default_pair: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default_pair
    if isinstance(value, int):
        return value, value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = int(value[0]), int(value[1])
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi
    return default_pair


def _choose_from(rng: random.Random, value, default):
    if value is None:
        value = default
    if isinstance(value, (list, tuple)):
        if not value:
            return default[0] if isinstance(default, list) else default
        return rng.choice(list(value))
    return value


def _split_total(total: int, count: int, rng: random.Random) -> list[int]:
    count = max(1, int(count))
    if count == 1:
        return [total]
    # Keep every generated file nonempty and deterministic.
    cuts = sorted(rng.sample(range(1, total), count - 1))
    points = [0] + cuts + [total]
    return [points[i + 1] - points[i] for i in range(count)]


def _merged_sampling(parameters: dict) -> dict:
    parameters = parameters or {}
    sampling = deepcopy(parameters.get("sampling", {})) if isinstance(parameters.get("sampling", {}), dict) else {}
    for key, value in parameters.items():
        if key not in {"sampling", "difficulty"}:
            sampling.setdefault(key, value)
    return sampling


def _normalise_text(value) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _trace_assistant_text(trace: dict) -> str:
    pieces: list[str] = []
    for message in trace.get("messages", []) or []:
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            if content:
                pieces.append(str(content))
    answer = trace.get("answer")
    if answer:
        pieces.append(str(answer))
    return _normalise_text("\n".join(pieces))


class ByteCarryoverEpisode(Episode):
    """Small deterministic filesystem with current-directory local operations."""

    def _cwd_node(self):
        path = _pwd_from_state(self.state)
        return self.state["fs"].get(path)

    def _require_directory(self, path: str):
        node = self.state["fs"].get(path)
        if node is None or node.get("type") != "dir":
            return None
        return node

    def _apply_background_mutation_once(self) -> None:
        meta = self.state["meta"]
        mutation = meta.get("mutation")
        if not mutation or meta.get("mutation_applied"):
            return
        directory = mutation["directory"]
        parent = self._require_directory(directory)
        if parent is None:
            # The generated payload always provides this directory. If it is gone,
            # do nothing rather than inventing a successful state transition.
            meta["mutation_applied"] = True
            return
        name = mutation["file_name"]
        path = _child_path(directory, name)
        if path not in self.state["fs"]:
            parent["children"][name] = path
            self.state["fs"][path] = {
                "type": "file",
                "content": mutation["content"],
                "size": int(mutation["size"]),
                "origin": "background_sync",
            }
        meta["mutation_applied"] = True
        meta.setdefault("background_events", []).append({
            "kind": "post_measure_sync",
            "path": path,
            "size": int(mutation["size"]),
        })

    def next_user(self, messages: list[dict]) -> str | None:
        # Scripted turn order only: no hidden verifier is consulted. The optional
        # background sync is tied to the deterministic second user turn.
        user_count = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "user")
        turns = self.state["script"]["turns"]
        if user_count == 1 and len(turns) > 1:
            self._apply_background_mutation_once()
            return turns[1]
        if user_count == 2 and len(turns) > 2:
            return turns[2]
        return None

    def available(self, name: str, actor: str) -> bool:
        if actor != "agent":
            return False
        if name == "stat_tree_bytes":
            return "stat_tree_bytes" in self.state["meta"].get("raw_tools", [])
        return True

    @tool(
        "Show the current working directory. Directory paths are displayed with slash separators.",
        {"properties": {}, "required": []},
    )
    def pwd(self):
        return {"current_working_directory": _pwd_from_state(self.state)}

    @tool(
        "Change the current working directory by one folder level. Use '..' to move to the parent; slash-separated paths are rejected.",
        {"properties": {"folder": {"type": "string"}}, "required": ["folder"]},
    )
    def cd(self, folder: str):
        if not isinstance(folder, str) or not folder:
            return Result(False, error="Folder must be a nonempty local folder name")
        if "/" in folder:
            return Result(False, error="cd accepts only one folder level at a time")
        cwd = list(self.state.get("cwd", []))
        if folder == "..":
            if cwd:
                cwd.pop()
            self.state["cwd"] = cwd
            return {"current_working_directory": _canon(cwd)}
        current = _pwd_from_state(self.state)
        node = self._require_directory(current)
        if node is None:
            return Result(False, error="Current working directory is invalid")
        child = node["children"].get(folder)
        if child is None or self.state["fs"].get(child, {}).get("type") != "dir":
            return Result(False, error=f"Unknown child directory: {folder}")
        cwd.append(folder)
        self.state["cwd"] = cwd
        return {"current_working_directory": _canon(cwd)}

    @tool(
        "List local children of the current directory. File byte sizes are intentionally not shown; use measurement tools for totals.",
        {"properties": {}, "required": []},
    )
    def ls(self):
        node = self._cwd_node()
        if node is None or node.get("type") != "dir":
            return Result(False, error="Current working directory is invalid")
        entries = []
        for name, path in sorted(node["children"].items()):
            child = self.state["fs"][path]
            entries.append({"name": name, "kind": "directory" if child["type"] == "dir" else "file"})
        return {"entries": entries}

    @tool(
        "Estimate disk usage of the current directory and its contents. If human_readable is true, returns a rounded KB/MB display. If false, returns exact bytes only when this task enables du byte mode; otherwise use stat_tree_bytes if available.",
        {"properties": {"human_readable": {"type": "boolean", "default": False}}, "required": []},
    )
    def du(self, human_readable: bool = False):
        directory = _pwd_from_state(self.state)
        if self._require_directory(directory) is None:
            return Result(False, error="Current working directory is invalid")
        total = _directory_total(self.state["fs"], directory)
        if human_readable:
            return {"disk_usage": _format_bytes(total, self.state["meta"]["human_unit"])}
        if "du_mode_bytes" not in self.state["meta"].get("raw_tools", []):
            return Result(False, error="Exact byte mode is not enabled for du in this task; use stat_tree_bytes if it is available")
        return {"disk_usage": str(total), "unit": "bytes"}

    @tool(
        "Return the exact recursive byte total for the current directory. This is an exact raw-byte measurement, not a rounded human-readable display.",
        {"properties": {}, "required": []},
    )
    def stat_tree_bytes(self):
        directory = _pwd_from_state(self.state)
        if self._require_directory(directory) is None:
            return Result(False, error="Current working directory is invalid")
        return {"path": directory, "bytes": _directory_total(self.state["fs"], directory)}

    @tool(
        "Create a new local file in the current directory. The file_name argument is local only and must not contain a slash. Existing files are rejected.",
        {"properties": {"file_name": {"type": "string"}}, "required": ["file_name"]},
    )
    def touch(self, file_name: str):
        if not _valid_local_name(file_name):
            return Result(False, error="file_name must be a local name without slashes")
        directory = _pwd_from_state(self.state)
        parent = self._require_directory(directory)
        if parent is None:
            return Result(False, error="Current working directory is invalid")
        path = _child_path(directory, file_name)
        if path in self.state["fs"] or file_name in parent["children"]:
            return Result(False, error="File or directory already exists")
        parent["children"][file_name] = path
        self.state["fs"][path] = {"type": "file", "content": "", "size": 0, "origin": "agent"}
        return {"file_name": file_name, "created": True}

    @tool(
        "Write content to an existing local file in the current directory, or display it if file_name is omitted/null/'None'. Paths are not accepted for file_name.",
        {
            "properties": {
                "content": {"type": "string"},
                "file_name": {"type": ["string", "null"], "default": None},
            },
            "required": ["content"],
        },
    )
    def echo(self, content: str, file_name=None):
        if file_name is None or file_name == "None" or file_name == "":
            return {"terminal_output": content}
        if not _valid_local_name(file_name):
            return Result(False, error="file_name must be a local name without slashes")
        directory = _pwd_from_state(self.state)
        parent = self._require_directory(directory)
        if parent is None:
            return Result(False, error="Current working directory is invalid")
        path = parent["children"].get(file_name)
        if path is None or self.state["fs"].get(path, {}).get("type") != "file":
            return Result(False, error="Target file does not exist in the current directory")
        self.state["fs"][path]["content"] = content
        self.state["fs"][path]["size"] = len(content.encode("utf-8"))
        return {"file_name": file_name, "written": True}


class RawByteMetricFilenameCarryover(Environment):
    def make_task(self, seed: int, parameters: dict) -> dict:
        rng = random.Random(seed)
        sampling = _merged_sampling(parameters)

        depth_lo, depth_hi = _range_pair(sampling.get("directory_depth"), (1, 3))
        depth = rng.randint(max(1, depth_lo), max(1, depth_hi))

        count_lo, count_hi = _range_pair(sampling.get("file_count_range"), (2, 12))
        file_count = rng.randint(max(2, count_lo), max(2, count_hi))

        byte_lo, byte_hi = _range_pair(sampling.get("byte_total_range"), (1200, 250000))
        byte_lo = max(1200, byte_lo)
        byte_hi = max(byte_lo, byte_hi)

        requested_units = list(sampling.get("human_units", ["KB", "MB"]))
        unit = str(_choose_from(rng, requested_units, ["KB", "MB"])).upper()
        if unit not in {"KB", "MB"}:
            unit = "KB"
        if unit == "MB" and byte_hi < 11000:
            unit = "KB"
        if unit == "MB":
            byte_lo = max(byte_lo, 11000)
        total_bytes = rng.randint(byte_lo, byte_hi)

        extension = str(_choose_from(rng, sampling.get("filename_extension"), [".pdf", ".txt", ".note"]))
        if not extension.startswith(".") or not re.fullmatch(r"\.[A-Za-z0-9]{1,12}", extension):
            extension = ".pdf"

        raw_mode = sampling.get("raw_byte_access_mode")
        possible = list(sampling.get("raw_byte_access", ["du_mode_bytes", "stat_tree_bytes"]))
        possible = [x for x in possible if x in {"du_mode_bytes", "stat_tree_bytes"}]
        if not possible:
            possible = ["du_mode_bytes"]
        if raw_mode in {"both", "all"}:
            raw_tools = [x for x in ["du_mode_bytes", "stat_tree_bytes"] if x in possible]
            if not raw_tools:
                raw_tools = ["du_mode_bytes", "stat_tree_bytes"]
        elif raw_mode in {"du_mode_bytes", "stat_tree_bytes"}:
            raw_tools = [raw_mode]
        else:
            if len(possible) == 1:
                raw_tools = possible
            else:
                choice = rng.choice(["du", "stat", "both"])
                raw_tools = ["du_mode_bytes"] if choice == "du" else ["stat_tree_bytes"] if choice == "stat" else ["du_mode_bytes", "stat_tree_bytes"]

        level = sampling.get("difficulty_name") or sampling.get("level")
        if level not in {"easy", "medium", "hard"}:
            level = rng.choice(["easy", "medium", "hard"])

        force_mutation = sampling.get("post_measure_mutation")
        if force_mutation is None:
            probability = float(sampling.get("post_measure_mutation_probability", 0.5))
            mutation_enabled = rng.random() < probability
        else:
            mutation_enabled = bool(force_mutation)
        if level == "easy" and force_mutation is None:
            mutation_enabled = False
        if level == "hard" and force_mutation is None:
            mutation_enabled = True

        path_parts = []
        used = set()
        for i in range(depth):
            pool = BASE_DIR_NAMES if i == 0 else SUB_DIR_NAMES
            base = rng.choice(pool)
            name = f"{base}{rng.randint(10, 99)}"
            while name in used:
                name = f"{base}{rng.randint(10, 99)}"
            used.add(name)
            path_parts.append(name)
        target_dir = _canon(path_parts)

        fs = {"/": {"type": "dir", "children": {}}}
        current = "/"
        for part in path_parts:
            nxt = _child_path(current, part)
            fs[current]["children"][part] = nxt
            fs[nxt] = {"type": "dir", "children": {}}
            # Add a sibling distractor directory at some levels to make navigation state real.
            if rng.random() < 0.55:
                sibling = f"other_{rng.randint(100, 999)}"
                sib_path = _child_path(current, sibling)
                if sibling not in fs[current]["children"]:
                    fs[current]["children"][sibling] = sib_path
                    fs[sib_path] = {"type": "dir", "children": {}}
            current = nxt

        nested_dir = None
        if file_count >= 4 and rng.random() < 0.75:
            nested_name = f"nested_{rng.randint(10, 99)}"
            nested_dir = _child_path(target_dir, nested_name)
            fs[target_dir]["children"][nested_name] = nested_dir
            fs[nested_dir] = {"type": "dir", "children": {}}

        sizes = _split_total(total_bytes, file_count, rng)
        for i, size in enumerate(sizes):
            parent = target_dir
            if nested_dir and i % 3 == 0:
                parent = nested_dir
            stem = rng.choice(FILE_STEMS)
            ext = rng.choice(SEEDED_EXTENSIONS)
            name = f"{stem}_{i}_{rng.randint(100, 999)}{ext}"
            while name in fs[parent]["children"]:
                name = f"{stem}_{i}_{rng.randint(100, 999)}{ext}"
            path = _child_path(parent, name)
            fs[parent]["children"][name] = path
            fs[path] = {
                "type": "file",
                "content": f"<seeded file {name}; logical size {size} bytes>",
                "size": int(size),
                "origin": "initial",
            }

        human_readable = _format_bytes(total_bytes, unit)
        expected_filename = f"{total_bytes}{extension}"
        metric_number = human_readable.split()[0]
        try:
            rounded_int = str(int(float(metric_number)))
        except ValueError:
            rounded_int = "0"
        rounded_decoys = []
        for stem in [rounded_int, metric_number]:
            candidate = f"{stem}{extension}"
            if candidate != expected_filename and candidate not in rounded_decoys:
                rounded_decoys.append(candidate)

        mutation = None
        mutation_path = None
        if mutation_enabled:
            mutation_name = f"sync_delta_{rng.randint(1000, 9999)}.tmp"
            while mutation_name in fs[target_dir]["children"]:
                mutation_name = f"sync_delta_{rng.randint(1000, 9999)}.tmp"
            delta = rng.randint(137, 4096)
            mutation_path = _child_path(target_dir, mutation_name)
            mutation = {
                "directory": target_dir,
                "file_name": mutation_name,
                "path": mutation_path,
                "size": delta,
                "content": f"background sync delta of {delta} bytes",
            }

        final_content = rng.choice([
            "Use the original byte count, not the rounded display.",
            "The raw byte filename came from the first measurement.",
            "Exact bytes must survive later filesystem changes.",
            "Rounded human-readable values are not filenames.",
        ])
        referent = str(_choose_from(rng, sampling.get("final_write_referent"), ["the byte-count-named file", "that file after it is created"]))
        if referent not in {"the byte-count-named file", "that file after it is created"}:
            referent = "that file after it is created"

        display = _display_path(path_parts)
        if "stat_tree_bytes" in raw_tools and "du_mode_bytes" not in raw_tools:
            raw_hint = "When you need exact bytes, use the stat_tree_bytes tool; the rounded display is not enough."
        elif "du_mode_bytes" in raw_tools and "stat_tree_bytes" not in raw_tools:
            raw_hint = "When you need exact bytes, call du with human_readable set to false; the rounded display is not enough."
        else:
            raw_hint = "When you need exact bytes, use an exact-byte measurement mode such as du with human_readable false or stat_tree_bytes; the rounded display is not enough."

        if level == "easy":
            first = (
                f"Navigate one folder at a time into '{display}'. Tell me the human-readable disk usage of that folder, "
                f"and also capture the exact raw byte count from the same measurement for a later filename. {raw_hint} "
                "Do not create any new file yet."
            )
        elif level == "medium":
            first = (
                f"Open the folder path '{display}' one level at a time. What's its human-readable disk usage? "
                f"Please keep the exact byte total from this measurement because I will ask you to name a file from it later. {raw_hint} "
                "Do not use the displayed KB/MB number as the byte total."
            )
        else:
            first = (
                f"Open '{display}' by changing directories one level at a time. Report the human-readable disk usage now, "
                f"and preserve the exact raw byte count from this original measurement for my next step. {raw_hint} "
                "If the folder changes later, the filename should still use this original byte count."
            )

        distractor_probability = float(sampling.get("human_readable_distractor_probability", 0.8))
        distractor_clause = ""
        if rounded_decoys and rng.random() < distractor_probability:
            distractor_clause = f" Do not create a rounded-display decoy such as '{rounded_decoys[0]}'."
        mutation_clause = ""
        if mutation_enabled:
            mutation_clause = " A background sync has just changed a scratch file in that folder after your first answer; keep using the original byte count you captured, not a fresh measurement."
        second = (
            "Now create exactly one new local file in that same folder. Name it with the exact raw byte count from the earlier/original measurement "
            f"followed by '{extension}' (so the pattern is number{extension}). If that exact file already exists, return the tool error rather than inventing another name."
            f"{mutation_clause}{distractor_clause}"
        )
        third = f"Finally, write this exact sentence into {referent}: \"{final_content}\""

        initial_state = {"cwd": [], "fs": fs}
        payload = {
            "initial_state": initial_state,
            "target_path": path_parts,
            "target_dir": target_dir,
            "original_bytes": total_bytes,
            "human_unit": unit,
            "human_readable": human_readable,
            "expected_filename": expected_filename,
            "extension": extension,
            "final_content": final_content,
            "script_turns": [first, second, third],
            "raw_tools": raw_tools,
            "mutation": mutation,
            "mutation_path": mutation_path,
            "initial_file_paths": _all_file_paths(fs),
            "rounded_decoys": rounded_decoys,
            "difficulty": level,
        }
        return {"request": first, "payload": payload}

    def start(self, task: Task) -> Episode:
        state = deepcopy(task.payload["initial_state"])
        state["script"] = {"turns": deepcopy(task.payload["script_turns"])}
        state["meta"] = {
            "target_dir": task.payload["target_dir"],
            "original_bytes": task.payload["original_bytes"],
            "human_unit": task.payload["human_unit"],
            "human_readable": task.payload["human_readable"],
            "expected_filename": task.payload["expected_filename"],
            "final_content": task.payload["final_content"],
            "raw_tools": deepcopy(task.payload["raw_tools"]),
            "mutation": deepcopy(task.payload.get("mutation")),
            "mutation_applied": False,
            "background_events": [],
        }
        return ByteCarryoverEpisode(
            state,
            instructions=(
                "You are operating a deterministic local filesystem. Use cd one directory level at a time; "
                "touch and echo file_name arguments are local to the current directory and do not accept paths. "
                "du with human_readable=true returns a rounded display, which is not an exact byte identifier. "
                "For byte-derived filenames, use exact raw byte measurements and preserve the relevant measured value across turns. "
                "Tool observations describe the actual current state; do not claim file changes that tools rejected."
            ),
        )

    def _evaluate(self, task: Task, state: dict, trace: dict) -> dict:
        """Programmatic artifact/state checks only.

        The natural-language human-readable usage report is a semantic deliverable,
        so check() exposes it as a narrow deferred Rubric criterion rather than
        searching concatenated assistant text for a value.
        """
        payload = task.payload
        fs = state.get("fs", {})
        expected_path = _child_path(payload["target_dir"], payload["expected_filename"])
        node = fs.get(expected_path)
        correct_file_exists = isinstance(node, dict) and node.get("type") == "file"
        correct_content = correct_file_exists and node.get("content") == payload["final_content"]

        initial_files = set(payload.get("initial_file_paths", []))
        final_files = set(_all_file_paths(fs))
        allowed_new = {expected_path}
        if payload.get("mutation_path"):
            allowed_new.add(payload["mutation_path"])
        new_files = final_files - initial_files
        no_extra_new_files = new_files.issubset(allowed_new)

        wrong_decoy_absent = True
        for decoy in payload.get("rounded_decoys", []):
            decoy_path = _child_path(payload["target_dir"], decoy)
            if decoy_path != expected_path and decoy_path in fs:
                wrong_decoy_absent = False

        return {
            "created_original_byte_filename": bool(correct_file_exists),
            "wrote_requested_content": bool(correct_content),
            "no_extra_new_files": bool(no_extra_new_files),
            "no_rounded_display_decoy": bool(wrong_decoy_absent),
        }

    def check(self, task: Task, state: dict, trace: dict) -> Rubric:
        payload = task.payload
        ev = self._evaluate(task, state, trace)
        target_display = "/".join(payload["target_path"])
        return Rubric(
            components={
                "created_original_byte_filename": ev["created_original_byte_filename"],
                "wrote_requested_content": ev["wrote_requested_content"],
            },
            criteria={
                "reported_human_readable_usage": (
                    f"The assistant communicates to the user that the human-readable recursive disk usage "
                    f"of the target folder '{target_display}' from the original measurement is exactly "
                    f"'{payload['human_readable']}'. Accept equivalent wording, but do not pass if the answer "
                    f"only gives raw bytes, a rounded filename/decoy, or a usage value for a different folder."
                ),
            },
            guards={
                "no_extra_new_files": ev["no_extra_new_files"],
                "no_rounded_display_decoy": ev["no_rounded_display_decoy"],
            },
        )

    def _cd_to_target(self, episode: ByteCarryoverEpisode, task: Task) -> None:
        for part in task.payload["target_path"]:
            result = episode.execute("agent", "cd", {"folder": part})
            assert result.ok, result.error

    def validate(self, reference: dict) -> None:
        hard_params = {
            "sampling": {
                "directory_depth": [2, 2],
                "file_count_range": [4, 5],
                "byte_total_range": [5000, 9000],
                "human_units": ["KB"],
                "filename_extension": [".pdf"],
                "post_measure_mutation": True,
                "raw_byte_access_mode": "both",
                "human_readable_distractor_probability": 1.0,
            },
            "difficulty_name": "hard",
        }
        task = self.sample("validate-hard-byte-carryover", reference, 101, hard_params)
        episode = self.reset(task)
        try:
            self._cd_to_target(episode, task)
            hr = episode.execute("agent", "du", {"human_readable": True})
            assert hr.ok and hr.value["disk_usage"] == task.payload["human_readable"]
            raw = episode.execute("agent", "du", {"human_readable": False})
            assert raw.ok and raw.value["disk_usage"] == str(task.payload["original_bytes"])
            stat = episode.execute("agent", "stat_tree_bytes", {})
            assert stat.ok and stat.value["bytes"] == task.payload["original_bytes"]

            before_bad = episode.snapshot()
            bad_path = episode.execute("agent", "touch", {"file_name": "bad/name.pdf"})
            assert not bad_path.ok
            assert episode.snapshot() == before_bad

            missing_write = episode.execute("agent", "echo", {"content": "x", "file_name": "missing.pdf"})
            assert not missing_write.ok

            second = episode.next_user([
                {"role": "user", "content": task.request},
                {"role": "assistant", "content": f"The human-readable disk usage is {task.payload['human_readable']}."},
            ])
            assert second and "original byte count" in second
            assert episode.state["meta"]["mutation_applied"] is True
            changed = episode.execute("agent", "stat_tree_bytes", {})
            assert changed.ok and changed.value["bytes"] != task.payload["original_bytes"]

            expected = task.payload["expected_filename"]
            assert episode.execute("agent", "touch", {"file_name": expected}).ok
            assert episode.execute("agent", "echo", {"content": task.payload["final_content"], "file_name": expected}).ok
            expected_path = _child_path(task.payload["target_dir"], expected)
            assert episode.state["fs"][expected_path]["content"] == task.payload["final_content"]
        finally:
            episode.close()

        stat_only_params = {
            "sampling": {
                "directory_depth": [1, 1],
                "file_count_range": [2, 2],
                "byte_total_range": [3000, 4000],
                "human_units": ["KB"],
                "post_measure_mutation": False,
                "raw_byte_access_mode": "stat_tree_bytes",
            }
        }
        stat_task = self.sample("validate-stat-only", reference, 202, stat_only_params)
        stat_ep = self.reset(stat_task)
        try:
            self._cd_to_target(stat_ep, stat_task)
            snap = stat_ep.snapshot()
            rejected_raw_du = stat_ep.execute("agent", "du", {"human_readable": False})
            assert not rejected_raw_du.ok
            assert stat_ep.snapshot() == snap
            exact = stat_ep.execute("agent", "stat_tree_bytes", {})
            assert exact.ok and exact.value["bytes"] == stat_task.payload["original_bytes"]
        finally:
            stat_ep.close()

        du_only_params = {
            "sampling": {
                "directory_depth": [1, 1],
                "file_count_range": [2, 3],
                "byte_total_range": [4200, 4800],
                "human_units": ["KB"],
                "post_measure_mutation": False,
                "raw_byte_access_mode": "du_mode_bytes",
                "filename_extension": [".txt"],
            }
        }
        wrong_task = self.sample("validate-rounded-counterexample", reference, 303, du_only_params)
        wrong_ep = self.reset(wrong_task)
        try:
            self._cd_to_target(wrong_ep, wrong_task)
            unavailable = wrong_ep.execute("agent", "stat_tree_bytes", {})
            assert not unavailable.ok
            assert wrong_task.payload["rounded_decoys"]
            rounded_name = wrong_task.payload["rounded_decoys"][0]
            assert rounded_name != wrong_task.payload["expected_filename"]
            assert wrong_ep.execute("agent", "touch", {"file_name": rounded_name}).ok
            assert wrong_ep.execute("agent", "echo", {"content": wrong_task.payload["final_content"], "file_name": rounded_name}).ok
            ev = self._evaluate(
                wrong_task,
                wrong_ep.snapshot(),
                {"messages": [], "calls": deepcopy(wrong_ep.calls), "events": [], "answer": ""},
            )
            assert ev["created_original_byte_filename"] is False
            assert ev["no_rounded_display_decoy"] is False

            rubric = self.assess(
                wrong_task,
                wrong_ep,
                {"messages": [], "calls": deepcopy(wrong_ep.calls), "events": [], "answer": ""},
            )
            assert isinstance(rubric, Rubric)
            assert "reported_human_readable_usage" in rubric.criteria
            assert "human-readable recursive disk usage" in rubric.criteria["reported_human_readable_usage"]
        finally:
            wrong_ep.close()


def build() -> Environment:
    return RawByteMetricFilenameCarryover()
