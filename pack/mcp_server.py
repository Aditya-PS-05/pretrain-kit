#!/usr/bin/env python3
"""MCP front-end for ptk: the same operations as the command line, as tools.

    uvx --with "mcp>=2.4,<3" python pack/mcp_server.py        # serves over stdio

Use the command line instead when runs are long: most MCP clients give up on a
tool call after a minute or two.

Security: `compare_runs` and `verify_claim` execute the commands they are given,
in this process's working directory and with its privileges. That is the same
power as a shell. Connect this server only to an agent you would give a shell,
and only inside a sandbox or a project you are willing to let it change.
"""

import importlib.util
from pathlib import Path
from typing import Optional

from mcp.server.mcpserver import MCPServer

_PTK_PATH = Path(__file__).resolve().parent / "skills" / "experiment-integrity" / "scripts" / "ptk.py"
_spec = importlib.util.spec_from_file_location("ptk", str(_PTK_PATH))
ptk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ptk)

server = MCPServer(
    "ptk",
    instructions=(
        "Honest comparisons between training runs. Before saying one configuration is better "
        "than another, call compare_runs; before reporting the result, call verify_claim. "
        "Commands must contain {seed} and print a JSON object with the metric as their last line."
    ),
)


def _guarded(action):
    """Run a ptk operation, turning its user-facing errors into a readable tool result."""
    try:
        return action()
    except ptk.PtkError as exc:
        return "error: %s" % exc


@server.tool()
def compare_runs(
    baseline: str,
    candidate: str,
    metric: str,
    goal: str = "min",
    seeds: int = 5,
    budget_metric: Optional[str] = None,
    budget_tolerance: Optional[float] = None,
    timeout_s: Optional[float] = None,
    label: Optional[str] = None,
) -> str:
    """Compare two training commands over several paired seeds.

    Each command must contain {seed} and print a JSON object as its last output line
    holding `metric` and the budget fields. `budget_metric` names the field, or several
    separated by commas, that must be equal in both commands; leave it out for the
    project's own setting (steps unless the project says otherwise). `budget_tolerance`
    is how far apart they may be, as a fraction. Returns a per-seed table and
    a verdict: better, worse, no_evidence, unfair (unequal budget) or invalid (a run failed).
    Use goal="max" for accuracy-like metrics.
    """
    return _guarded(lambda: ptk.format_result(ptk.compare(
        baseline, candidate, metric, goal=goal, seeds=seeds,
        budget_metric=budget_metric, budget_tolerance=budget_tolerance, timeout=timeout_s, label=label,
    )))


@server.tool()
def verify_claim(claim_id: str, seeds: Optional[int] = None, timeout_s: Optional[float] = None) -> str:
    """Repeat an earlier comparison on seeds it has never used, to confirm the result is real."""
    return _guarded(lambda: ptk.format_result(ptk.verify(claim_id, seeds=seeds, timeout=timeout_s)))


@server.tool()
def guard_files(paths: list[str]) -> str:
    """Pin evaluation code and data files so later comparisons refuse to run if they change.

    A file that is already pinned and has changed is refused: restore it. Accepting a
    changed evaluation is for the person who owns the experiment, from the command line.
    """
    def action():
        guard = ptk.guard_add(paths, allow_repin=False)
        return "pinned %d file(s) under: %s" % (len(guard["hashes"]), ", ".join(guard["paths"]))
    return _guarded(action)


@server.tool()
def guard_check() -> str:
    """List pinned files whose contents have changed since they were pinned."""
    def action():
        changes = ptk.guard_changes()
        if not changes and not ptk.load_guard()["hashes"]:
            return "guard: NOTHING PINNED. Pin the evaluation and the data with guard_files."
        if not changes:
            return "guard: intact"
        return "guard: CHANGED\n" + "\n".join("%s: %s" % item for item in sorted(changes.items()))
    return _guarded(action)


@server.tool()
def report() -> str:
    """Table of every recorded claim and whether it replicated on fresh seeds."""
    return _guarded(ptk.report)


if __name__ == "__main__":
    server.run()
