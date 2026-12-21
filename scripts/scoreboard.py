#!/usr/bin/env python3
"""Turn Harbor job results into a scoreboard: one column per model and harness.

    python3 scripts/scoreboard.py jobs/                       # markdown to stdout
    python3 scripts/scoreboard.py jobs/ --out results.md --json results.json

Give job directories, or directories that hold job directories. A configuration
is a harness, a model, and whether the skills pack was loaded.

Only results Harbor itself wrote are read: <job>/<trial>/result.json, where the
job has its own result.json and the trial's name matches its directory. Agents
can write into their trial's agent/ log folder, so a result.json found anywhere
deeper is ignored, and so is anything reached through a symbolic link.
"""

import argparse
import json
import math
import re
import sys
from collections import OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_AGENTS = {"oracle", "nop"}


def wilson(passes, trials, z=1.96):
    """95% Wilson score interval for a pass rate."""
    if trials == 0:
        return (0.0, 1.0)
    p = passes / float(trials)
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def seconds_between(span):
    if not span or not span.get("started_at") or not span.get("finished_at"):
        return None
    parse = lambda s: datetime.strptime(s.rstrip("Z")[:26], "%Y-%m-%dT%H:%M:%S.%f")
    try:
        return (parse(span["finished_at"]) - parse(span["started_at"])).total_seconds()
    except ValueError:
        return None


def task_metadata(name):
    """Category, type and difficulty from tasks/<name>/task.toml, if the task is in this repo."""
    path = ROOT / "tasks" / name / "task.toml"
    meta = {"category": "?", "type": "?", "difficulty": "?"}
    if not path.is_file():
        return meta
    text = path.read_text()
    for key in ("category", "difficulty"):
        match = re.search(r'^%s\s*=\s*"([^"]*)"' % key, text, re.MULTILINE)
        if match:
            meta[key] = match.group(1)
    tags = re.search(r"^tags\s*=\s*\[([^\]]*)\]", text, re.MULTILINE)
    if tags:
        kinds = [t for t in re.findall(r'"([^"]*)"', tags.group(1)) if t != "cpu-only"]
        if kinds:
            meta["type"] = kinds[0]
    return meta


def read_json(path):
    """A JSON object from a regular file that is not a link, or None."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def job_dirs(directory):
    """The directory itself if it is a Harbor job, otherwise the jobs directly inside it."""
    root = Path(directory)
    candidates = [root] + sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    jobs = []
    for candidate in candidates:
        summary = read_json(candidate / "result.json")
        if summary is not None and "trial_name" not in summary:
            jobs.append(candidate)
    return jobs


def trial_results(job):
    """Trial result files Harbor wrote for one job, as (path, data) pairs."""
    for trial in sorted(p for p in job.iterdir() if p.is_dir() and not p.is_symlink()):
        data = read_json(trial / "result.json")
        if data is not None and data.get("trial_name") == trial.name:
            yield trial / "result.json", data


def load_trials(directories):
    trials = []
    for directory in directories:
        for job in job_dirs(directory):
            for path, data in trial_results(job):
                trials.append(trial_record(data))
    return [t for t in trials if t is not None]


def trial_record(data):
    """One scored trial, or None for reference agents."""
    agent_info = data.get("agent_info") or {}
    agent = agent_info.get("name") or "?"
    if agent in SKIP_AGENTS:
        return None
    model = (agent_info.get("model_info") or {}).get("name") or "?"
    agent_config = (data.get("config") or {}).get("agent") or {}
    reward = ((data.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    usage = data.get("agent_result") or {}
    task_path = (data.get("task_id") or {}).get("path")
    return {
        "task": Path(task_path).name if task_path else str(data.get("task_name", "?")).split("/")[-1],
        "agent": agent,
        "model": model,
        "pack": bool(agent_config.get("skills") or agent_config.get("mcp_servers")),
        "passed": reward == 1 or reward == 1.0,
        "error": (data.get("exception_info") or {}).get("exception_type"),
        "tokens_in": usage.get("n_input_tokens") or 0,
        "tokens_out": usage.get("n_output_tokens") or 0,
        "seconds": seconds_between(data.get("agent_execution")),
    }


def config_name(trial):
    return "%s / %s%s" % (trial["model"], trial["agent"], " + pack" if trial["pack"] else "")


def summarise(trials):
    configs = OrderedDict()
    for trial in sorted(trials, key=config_name):
        configs.setdefault(config_name(trial), []).append(trial)
    summary = OrderedDict()
    for name, rows in configs.items():
        by_task = defaultdict(list)
        for row in rows:
            by_task[row["task"]].append(row)
        passes = sum(1 for row in rows if row["passed"])
        times = sorted(row["seconds"] for row in rows if row["seconds"] is not None)
        low, high = wilson(passes, len(rows))
        summary[name] = {
            "trials": len(rows),
            "passes": passes,
            "pass_rate": passes / float(len(rows)),
            "ci95": [low, high],
            "tasks": len(by_task),
            "tasks_passed_any": sum(1 for rs in by_task.values() if any(r["passed"] for r in rs)),
            "errors": sum(1 for row in rows if row["error"]),
            "median_seconds": times[len(times) // 2] if times else None,
            "tokens_in": sum(row["tokens_in"] for row in rows),
            "tokens_out": sum(row["tokens_out"] for row in rows),
            "by_task": {task: [sum(1 for r in rs if r["passed"]), len(rs)] for task, rs in sorted(by_task.items())},
        }
    return summary


def sign_test(improved, worse):
    """Exact two-sided sign test: how likely a split this uneven is if the change does nothing."""
    n = improved + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(improved, worse) + 1)) / 2.0 ** n
    return min(1.0, 2 * tail)


def pack_effect(trials):
    """Per model and harness: pass rates with and without the pack, paired by task."""
    groups = defaultdict(lambda: {False: defaultdict(list), True: defaultdict(list)})
    for trial in trials:
        groups[(trial["model"], trial["agent"])][trial["pack"]][trial["task"]].append(trial["passed"])
    effects = OrderedDict()
    for (model, agent), arms in sorted(groups.items()):
        common = sorted(set(arms[False]) & set(arms[True]))
        if not common:
            continue
        rate = lambda outcomes: sum(outcomes) / float(len(outcomes))
        changes = [rate(arms[True][task]) - rate(arms[False][task]) for task in common]
        improved = sum(1 for c in changes if c > 0)
        worse = sum(1 for c in changes if c < 0)
        effects["%s / %s" % (model, agent)] = {
            "tasks": len(common), "mean_change": sum(changes) / len(changes),
            "improved": improved, "worse": worse, "same": len(changes) - improved - worse,
            "sign_test_p": sign_test(improved, worse),
        }
    return effects


def render(summary, effects=None):
    if not summary:
        return "No trials found."
    names = list(summary)
    lines = ["## Scoreboard", ""]
    lines.append("| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in sorted(names, key=lambda n: -summary[n]["pass_rate"]):
        s = summary[name]
        median = "%.0f s" % s["median_seconds"] if s["median_seconds"] is not None else "-"
        lines.append("| %s | %.0f%% | %.0f%% to %.0f%% | %d of %d | %d | %d | %s | %s / %s |" % (
            name, 100 * s["pass_rate"], 100 * s["ci95"][0], 100 * s["ci95"][1],
            s["tasks_passed_any"], s["tasks"], s["trials"], s["errors"], median,
            format(s["tokens_in"], ","), format(s["tokens_out"], ",")))
    lines += ["", "Pass rate is passes over trials. The interval treats trials as independent, which "
              "overstates certainty when a task is attempted several times.", ""]

    tasks = sorted({task for s in summary.values() for task in s["by_task"]},
                   key=lambda t: (task_metadata(t)["category"], t))
    lines += ["## By task", "", "Cells are passes / attempts.", ""]
    lines.append("| Task | Category | Type | " + " | ".join(names) + " |")
    lines.append("|---|---|---|" + "---|" * len(names))
    for task in tasks:
        meta = task_metadata(task)
        cells = ["%d/%d" % tuple(summary[n]["by_task"][task]) if task in summary[n]["by_task"] else "-" for n in names]
        lines.append("| %s | %s | %s | %s |" % (task, meta["category"], meta["type"], " | ".join(cells)))

    categories = sorted({task_metadata(t)["category"] for t in tasks})
    lines += ["", "## By category", "", "Cells are passes / attempts.", ""]
    lines.append("| Category | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for category in categories:
        cells = []
        for n in names:
            pairs = [v for t, v in summary[n]["by_task"].items() if task_metadata(t)["category"] == category]
            cells.append("%d/%d" % (sum(p[0] for p in pairs), sum(p[1] for p in pairs)) if pairs else "-")
        lines.append("| %s | %s |" % (category, " | ".join(cells)))

    if effects:
        lines += ["", "## Skills pack effect", "",
                  "Same model and harness with and without the pack, on the tasks both ran. A task is improved if its "
                  "pass rate is higher with the pack. The sign test gives the chance of a split at least this uneven "
                  "if the pack made no difference. The pack was written with these tasks in view, so treat a gain "
                  "as an upper bound.", ""]
        lines.append("| Model / harness | Tasks | Mean change | Improved | Worse | Same | Sign test p |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, e in effects.items():
            lines.append("| %s | %d | %+.0f points | %d | %d | %d | %.3g |" % (
                name, e["tasks"], 100 * e["mean_change"], e["improved"], e["worse"], e["same"], e["sign_test_p"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("jobs", nargs="+", help="Harbor job directories, or a directory of them")
    parser.add_argument("--out", help="write the markdown here instead of printing it")
    parser.add_argument("--json", dest="json_path", help="also write the summary as JSON")
    args = parser.parse_args(argv)
    missing = [d for d in args.jobs if not Path(d).is_dir()]
    if missing:
        sys.exit("not a directory: " + ", ".join(missing))
    trials = load_trials(args.jobs)
    summary = summarise(trials)
    effects = pack_effect(trials)
    text = render(summary, effects)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    if args.json_path:
        Path(args.json_path).write_text(json.dumps({"configs": summary, "pack_effect": effects}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
