"""Compare two JSON reports on shared task IDs, without pooling unrelated prompts."""

import json
import sys
from pathlib import Path


def index(path):
    report = json.loads(Path(path).read_text(encoding="utf8"))
    rows = report["tasks"]["rows"]
    mapping = {r["id"]: r for r in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate task IDs")
    return mapping


def compare(before, after):
    shared = sorted(before.keys() & after.keys())
    if not shared:
        raise ValueError("No common tasks")
    print(f"Shared tasks: {len(shared)} | excluded: {len(before.keys() ^ after.keys())}")
    for label, rows in [("before", before), ("after", after)]:
        passed = sum(rows[k]["success"] for k in shared)
        calls = sum(rows[k]["model_calls"] for k in shared)
        print(f"{label}: {passed}/{len(shared)} passed, {calls} model calls")
    for k in shared:
        if before[k]["success"] != after[k]["success"]:
            print("fixed" if after[k]["success"] else "regressed", k)


if __name__ == "__main__":
    compare(index(sys.argv[1]), index(sys.argv[2]))
