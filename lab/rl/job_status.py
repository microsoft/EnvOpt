"""Query one local Ray job."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request


def latest_training_line(logs: str) -> str:
    """Keep the latest metric even when request chatter pushes it out of the tail."""
    end = len(logs)
    while (position := logs.rfind("model.py:", 0, end)) >= 0:
        start = logs.rfind("\n", 0, position) + 1
        stop = logs.find("\n", position)
        line = logs[start:stop if stop >= 0 else len(logs)]
        if (re.search(r"\bmodel\.py:\d+ - step \d+: \{", line)
                and "train/grad_norm" in line and "train/step" in line):
            return line
        end = start
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--address", default="http://127.0.0.1:8265")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    url = args.address.rstrip("/") + "/api/jobs/" + urllib.parse.quote(args.job_id, safe="")
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            info = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        print(json.dumps({"status": "NOT_FOUND", "job_id": args.job_id}))
        return
    if args.stop and info["status"] not in ("SUCCEEDED", "FAILED", "STOPPED"):
        request = urllib.request.Request(url + "/stop", data=b"{}", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20):
            pass
    try:
        with urllib.request.urlopen(url + "/logs", timeout=20) as response:
            logs = json.load(response).get("logs", "")
    except OSError as error:
        logs = ""
        info["log_error"] = str(error)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(logs)
    print(json.dumps({"status": info["status"], "job_id": args.job_id,
                      "message": info.get("message"), "log_error": info.get("log_error"),
                      "last_training_step_line": latest_training_line(logs),
                      "tail": logs[-65536:]}))


if __name__ == "__main__":
    main()
