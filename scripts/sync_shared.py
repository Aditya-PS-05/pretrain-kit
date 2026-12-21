#!/usr/bin/env python3
"""Copy the shared verifier files into tasks.

Every task carries its own copy of shared/judge.py and shared/test.sh in its
tests/ directory, because a task must be complete on its own.

    python3 scripts/sync_shared.py              # every task
    python3 scripts/sync_shared.py bpe-train    # named tasks
    python3 scripts/sync_shared.py --check      # change nothing; exit 1 if any copy differs
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = {"judge.py": 0o644, "test.sh": 0o755}


def stale(task):
    """Names of shared files whose copy in this task is missing or different."""
    return [name for name in SHARED
            if not (task / "tests" / name).is_file()
            or (task / "tests" / name).read_bytes() != (ROOT / "shared" / name).read_bytes()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tasks", nargs="*", help="task directory names (default: all)")
    parser.add_argument("--check", action="store_true", help="report differences without changing anything")
    args = parser.parse_args()
    names = args.tasks or sorted(p.parent.name for p in (ROOT / "tasks").glob("*/task.toml"))
    differing = 0
    for name in names:
        task = ROOT / "tasks" / name
        if not (task / "task.toml").is_file():
            sys.exit("no such task: " + name)
        for shared in stale(task):
            differing += 1
            if args.check:
                print("%s: tests/%s differs from shared/%s" % (name, shared, shared))
            else:
                target = task / "tests" / shared
                target.write_bytes((ROOT / "shared" / shared).read_bytes())
                os.chmod(str(target), SHARED[shared])
                print("%s: updated tests/%s" % (name, shared))
    if args.check and differing:
        return 1
    if not differing:
        print("shared files are up to date in %d task(s)" % len(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
