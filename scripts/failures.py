#!/usr/bin/env python3
"""Why did trials fail? One block per failed trial, from Harbor's own records.

    python3 scripts/failures.py jobs/                  # every failed trial
    python3 scripts/failures.py jobs/ --task rope      # one task
    python3 scripts/failures.py jobs/ --summary        # counts of failure kinds per task

For each failed trial: the model and harness, the error Harbor recorded (such as
a timeout), and each failed test with the first line of its error. Reads the
same trusted files as scoreboard.py, plus the verifier's test report.
"""

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("scoreboard", str(ROOT / "scripts" / "scoreboard.py"))
scoreboard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scoreboard)


PYTEST_NOISE = re.compile(r"^(Use -v to get more diff|Full diff:|Omitting \d+ identical items|\.\.\.Full output truncated|(Differing|Left contains|Right contains) items?:$|$)")
EXCEPTION = re.compile(r"^[\w.]*(Error|Exception|Timeout)\b")


def error_line(trace):
    """The most informative part of a pytest trace's 'E ' lines.

    An exception's last line if there is one; otherwise the failed assertion with its
    first detail, such as "At index 0 diff: ...". pytest's hints are skipped."""
    lines = [line[1:].strip() for line in str(trace or "").splitlines() if line.startswith("E ")]
    lines = [line for line in lines if not PYTEST_NOISE.match(line)]
    exceptions = [line for line in lines if EXCEPTION.match(line) and not line.startswith("AssertionError")]
    if exceptions:
        return exceptions[-1][:200]
    return " | ".join(lines[:2])[:200]


def failed_tests(trial_dir):
    report = trial_dir / "verifier" / "ctrf.json"
    data = scoreboard.read_json(report)
    if data is None:
        return None
    tests = (data.get("results") or {}).get("tests") or []
    return [(t.get("name", "?").split("::")[-1], error_line(t.get("trace"))) for t in tests
            if t.get("status") not in ("passed", "skipped")]


def verifier_output(trial_dir, limit=200000):
    """The tail of the verifier's console output, if Harbor saved it as a plain file."""
    path = trial_dir / "verifier" / "test-stdout.txt"
    if path.is_symlink() or not path.is_file():
        return ""
    with open(str(path), "rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - limit))
        return handle.read().decode("utf-8", errors="replace")


def classify(record, failures, trial_dir=None):
    """A short label for why the trial failed."""
    if record["error"]:
        return record["error"]
    if failures is None:
        return "no test report"
    text = " ".join(line for _, line in failures)
    if not failures and trial_dir is not None:
        text = verifier_output(trial_dir)
        if re.search(r"ERROR collecting|errors? during collection", text) and not re.search(r"SyntaxError|IndentationError", text):
            return "tests could not load the solution"
    if re.search(r"FileNotFoundError|No such file|ModuleNotFoundError", text):
        return "solution missing"
    if re.search(r"SandboxTimeout|did not answer within", text):
        return "solution too slow"
    if re.search(r"SandboxError|exited while", text):
        return "solution crashed"
    if re.search(r"SyntaxError|IndentationError", text):
        return "syntax error"
    if failures:
        return "wrong answer"
    return "failed without a failing test"


def collect(directories):
    rows = []
    for directory in directories:
        for job in scoreboard.job_dirs(directory):
            for path, data in scoreboard.trial_results(job):
                record = scoreboard.trial_record(data)
                if record is None or record["passed"]:
                    continue
                failures = failed_tests(path.parent)
                rows.append({"record": record, "trial": path.parent, "failures": failures,
                             "kind": classify(record, failures, path.parent)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("jobs", nargs="+", help="Harbor job directories, or a directory of them")
    parser.add_argument("--task", help="only this task")
    parser.add_argument("--summary", action="store_true", help="counts of failure kinds per task")
    args = parser.parse_args()
    rows = [r for r in collect(args.jobs) if not args.task or r["record"]["task"] == args.task]
    if not rows:
        print("No failed trials found.")
        return 0
    if args.summary:
        by_task = defaultdict(Counter)
        for row in rows:
            by_task[row["record"]["task"]][row["kind"]] += 1
        kinds = sorted({row["kind"] for row in rows})
        print("| Task | " + " | ".join(kinds) + " |")
        print("|---|" + "---|" * len(kinds))
        for task in sorted(by_task):
            print("| %s | %s |" % (task, " | ".join(str(by_task[task][k] or "") for k in kinds)))
        return 0
    for row in sorted(rows, key=lambda r: (r["record"]["task"], scoreboard.config_name(r["record"]))):
        record = row["record"]
        print("%s  %s  [%s]  %s" % (record["task"], scoreboard.config_name(record), row["kind"], row["trial"].name))
        for name, line in (row["failures"] or [])[:6]:
            print("    %s: %s" % (name, line or "(no error line)"))
        if row["failures"] and len(row["failures"]) > 6:
            print("    ... and %d more" % (len(row["failures"]) - 6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
