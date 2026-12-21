#!/usr/bin/env python3
"""Give every task the standard network policy.

    python3 scripts/set_network_policy.py            # every task
    python3 scripts/set_network_policy.py --check    # change nothing; exit 1 if a task differs

The policy, per phase of a trial:

    setup     [environment] network_mode = "public"     agents may install their tools
    agent     [agent]       network_mode = "allowlist"  only the model endpoint, which Harbor
                                                       adds for agents that run in the container
    grading   [verifier]    network_mode = "no-network"

Harbor enforces this with a firewall sidecar. During the agent's run and the
grading, the container cannot reach the internet or services on the host.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY = {"environment": "public", "agent": "allowlist", "verifier": "no-network"}


def section_bounds(text, name):
    """(start, end) of the body of [name] in a TOML text, or None."""
    match = re.search(r"^\[%s\]\s*$" % re.escape(name), text, re.M)
    if not match:
        return None
    following = re.search(r"^\[", text[match.end():], re.M)
    end = match.end() + following.start() if following else len(text)
    return match.end(), end


def current(text, name):
    bounds = section_bounds(text, name)
    if bounds is None:
        return None
    found = re.search(r'^network_mode\s*=\s*"([^"]*)"', text[bounds[0]:bounds[1]], re.M)
    return found.group(1) if found else None


def apply(text):
    for name, mode in POLICY.items():
        bounds = section_bounds(text, name)
        if bounds is None:
            text = text.rstrip("\n") + "\n\n[%s]\nnetwork_mode = \"%s\"\n" % (name, mode)
            continue
        start, end = bounds
        body = text[start:end]
        line = 'network_mode = "%s"' % mode
        if re.search(r"^network_mode\s*=.*$", body, re.M):
            body = re.sub(r"^network_mode\s*=.*$", line, body, count=1, flags=re.M)
        else:
            body = "\n" + line + body
        text = text[:start] + body + text[end:]
    return text


def differences(text):
    return ["[%s] network_mode is %r, should be %r" % (name, current(text, name), mode)
            for name, mode in POLICY.items() if current(text, name) != mode]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tasks", nargs="*", help="task directory names (default: all)")
    parser.add_argument("--check", action="store_true", help="report differences without changing anything")
    args = parser.parse_args()
    names = args.tasks or sorted(p.parent.name for p in (ROOT / "tasks").glob("*/task.toml"))
    differing = 0
    for name in names:
        path = ROOT / "tasks" / name / "task.toml"
        if not path.is_file():
            sys.exit("no such task: " + name)
        text = path.read_text()
        problems = differences(text)
        if not problems:
            continue
        differing += 1
        if args.check:
            for problem in problems:
                print("%s: %s" % (name, problem))
        else:
            updated = apply(text)
            assert not differences(updated), (name, differences(updated))
            path.write_text(updated)
            print("%s: network policy set" % name)
    if args.check and differing:
        return 1
    if not differing:
        print("network policy is standard in %d task(s)" % len(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
