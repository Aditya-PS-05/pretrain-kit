#!/usr/bin/env python3
"""ptk: honest comparisons between training runs.

One file, standard library only, Python 3.8+, so it can be dropped into any
project or container.

    ptk run      [--seed N] -- CMD...           run once and record the metrics
    ptk compare  --baseline CMD --candidate CMD --metric NAME
                                                paired comparison over several seeds
    ptk verify   CLAIM_ID                       repeat a comparison on fresh seeds
    ptk guard    add|list|check [PATH...]       files that must not change (eval code, data)
    ptk ledger                                  everything recorded so far
    ptk report                                  claims and whether they replicated

A command reports its metrics by printing a JSON object as the last line of its
standard output, for example {"val_loss": 1.23, "steps": 500}. Write {seed}
where the seed goes in the command; it is also exported as PTK_SEED.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

VERSION = "0.1.0"
VERDICTS = ("better", "worse", "no_evidence", "unfair", "invalid")
TAIL_BYTES = 65536

# Two-sided 95% critical values of Student's t for 1..30 degrees of freedom.
# tests/test_ptk.py checks every entry by integrating the density.
T975 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]


class PtkError(Exception):
    """A problem the user can act on. Printed without a traceback."""


# ----------------------------------------------------------------- storage


def state_dir():
    return Path(os.environ.get("PTK_DIR", ".ptk"))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_id(prefix):
    return prefix + uuid.uuid4().hex[:8]


def append_record(record):
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with open(str(directory / "ledger.jsonl"), "a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def read_ledger():
    path = state_dir() / "ledger.jsonl"
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue  # a torn or hand-edited line must not hide the rest
        if isinstance(record, dict):
            records.append(record)
    return records


# ------------------------------------------------------------------- guard


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_paths(paths):
    """Map every file under `paths` to its SHA-256. Missing paths map to 'MISSING'.

    ptk's own state directory is skipped: it changes on every run, so guarding a
    directory that contains it would otherwise always look modified.
    """
    own = state_dir().resolve()
    hashes = {}
    try:
        for raw in paths:
            path = Path(raw)
            if path.is_dir():
                for child in sorted(p for p in path.rglob("*") if p.is_file()):
                    resolved = child.resolve()
                    if resolved == own or own in resolved.parents:
                        continue
                    hashes[child.as_posix()] = sha256_file(child)
            elif path.is_file():
                hashes[path.as_posix()] = sha256_file(path)
            else:
                hashes[path.as_posix()] = "MISSING"
    except OSError as exc:
        raise PtkError("cannot read a guarded file: %s" % exc)
    return hashes


def guard_path():
    return state_dir() / "guard.json"


def load_guard():
    path = guard_path()
    if not path.is_file():
        return {"paths": [], "hashes": {}}
    try:
        data = json.loads(path.read_text())
    except ValueError:
        raise PtkError("%s is not valid JSON; fix or delete it" % path)
    return {"paths": list(data.get("paths", [])), "hashes": dict(data.get("hashes", {}))}


def guard_add(paths):
    """Pin the current contents of `paths`, and only of those.

    Other guarded files keep their existing pins, so adding a new path can never
    quietly accept a change to an old one. Pinning a file whose contents differ
    from its previous pin is recorded in the ledger and shown by `ptk report`.
    """
    for raw in paths:
        if not Path(raw).exists():
            raise PtkError("cannot guard %s: no such file or directory" % raw)
    guard = load_guard()
    repinned = {}
    for raw in paths:
        posix = Path(raw).as_posix()
        if posix not in guard["paths"]:
            guard["paths"].append(posix)
        fresh = hash_paths([posix])
        covered = [p for p in guard["hashes"] if p == posix or p.startswith(posix.rstrip("/") + "/")]
        for path in covered:
            if guard["hashes"][path] != fresh.get(path):
                repinned[path] = "modified" if path in fresh else "removed"
            del guard["hashes"][path]
        guard["hashes"].update(fresh)
    state_dir().mkdir(parents=True, exist_ok=True)
    guard_path().write_text(json.dumps(guard, indent=2, sort_keys=True) + "\n")
    append_record({"type": "guard", "id": new_id("g"), "time": now(),
                   "paths": [Path(raw).as_posix() for raw in paths], "repinned": repinned})
    return guard


def guard_changes():
    """Guarded files whose contents differ from the pinned ones, as {path: reason}."""
    guard = load_guard()
    current = hash_paths(guard["paths"])
    changes = {}
    for path in sorted(set(guard["hashes"]) | set(current)):
        before, after = guard["hashes"].get(path), current.get(path)
        if before == after:
            continue
        if before is None:
            changes[path] = "added"
        elif after is None or after == "MISSING":
            changes[path] = "removed"
        else:
            changes[path] = "modified"
    return changes


def require_guard_intact():
    changes = guard_changes()
    if changes:
        listing = ", ".join("%s (%s)" % item for item in sorted(changes.items()))
        raise PtkError(
            "guarded files changed since they were pinned: %s. A comparison across "
            "different evaluation code or data means nothing. Restore them, or if the "
            "change is intended run `ptk guard add <path>` to pin the new contents."
            % listing
        )
    return load_guard()["hashes"]


# -------------------------------------------------------------------- runs


def parse_metrics(stdout_path):
    """Numeric fields of the last standard-output line that is a JSON object."""
    path = Path(stdout_path)
    if not path.is_file():
        return {}
    with open(str(path), "rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - TAIL_BYTES))
        tail = handle.read().decode("utf-8", errors="replace")
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            return {
                str(key): float(value)
                for key, value in data.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
    return {}


def tail_text(path, limit=600):
    try:
        with open(str(path), "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def run_once(args, seed, timeout=None, label=None, claim=None, arm=None):
    """Run one command, record it in the ledger and return the record."""
    if not args:
        raise PtkError("no command given")
    command = [part.replace("{seed}", str(seed)) for part in args]
    run_id = new_id("r")
    run_dir = state_dir() / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PTK_SEED=str(seed))
    record = {
        "type": "run", "id": run_id, "time": now(), "command": command, "seed": seed,
        "label": label, "claim": claim, "arm": arm, "timed_out": False, "error": None,
    }
    started = time.monotonic()
    with open(str(run_dir / "stdout.log"), "wb") as out, open(str(run_dir / "stderr.log"), "wb") as err:
        try:
            # No shell: the command is an argument list, so nothing in it is interpreted.
            process = subprocess.Popen(command, stdout=out, stderr=err, env=env, start_new_session=True)
        except OSError as exc:
            record.update(exit_code=None, wall_s=0.0, metrics={}, error="could not start: %s" % exc)
            append_record(record)
            return record
        try:
            exit_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The command leads its own session, so this also stops its children.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                process.kill()
            exit_code = process.wait()
            record["timed_out"] = True
    record.update(
        exit_code=exit_code,
        wall_s=round(time.monotonic() - started, 3),
        metrics=parse_metrics(run_dir / "stdout.log"),
    )
    if record["timed_out"]:
        record["error"] = "timed out after %s s" % timeout
    elif exit_code != 0:
        record["error"] = "exit code %s: %s" % (exit_code, tail_text(run_dir / "stderr.log"))
    append_record(record)
    return record


# ------------------------------------------------------------------- stats


def mean(values):
    return sum(values) / len(values)


def sample_sd(values):
    if len(values) < 2:
        return 0.0
    centre = mean(values)
    return math.sqrt(sum((v - centre) ** 2 for v in values) / (len(values) - 1))


def sign_flip_p(diffs, exhaustive_up_to=16, draws=100000):
    """One-sided paired permutation test.

    Under the null hypothesis each paired difference is as likely to be
    positive as negative, so flipping signs at random gives the null
    distribution of the sum. Returns the share of sign patterns whose sum is at
    least the observed one. Exact for up to `exhaustive_up_to` pairs.
    """
    n = len(diffs)
    observed = sum(diffs)
    slack = 1e-12 * max(1.0, sum(abs(d) for d in diffs))
    magnitudes = [abs(d) for d in diffs]
    if n <= exhaustive_up_to:
        hits = sum(
            1
            for signs in itertools.product((1, -1), repeat=n)
            if sum(s * m for s, m in zip(signs, magnitudes)) >= observed - slack
        )
        return hits / float(2 ** n)
    rng = random.Random(0)
    hits = sum(
        1
        for _ in range(draws)
        if sum(m if rng.random() < 0.5 else -m for m in magnitudes) >= observed - slack
    )
    return (hits + 1) / float(draws + 1)


def t_interval(diffs):
    """95% confidence interval for the mean paired difference."""
    n = len(diffs)
    centre = mean(diffs)
    if n < 2:
        return (centre, centre)
    critical = T975[n - 2] if n - 1 <= len(T975) else 1.96
    half = critical * sample_sd(diffs) / math.sqrt(n)
    return (centre - half, centre + half)


def min_seeds(alpha):
    """Fewest pairs for which the sign-flip test can reach `alpha` at all."""
    return int(math.ceil(math.log(1.0 / alpha, 2) - 1e-9))


def analyse(baseline, candidate, goal, alpha):
    """Verdict from paired metric values. Improvement is positive when the candidate is better."""
    if goal == "min":
        diffs = [b - c for b, c in zip(baseline, candidate)]
    else:
        diffs = [c - b for b, c in zip(baseline, candidate)]
    p_better = sign_flip_p(diffs)
    p_worse = sign_flip_p([-d for d in diffs])
    centre = mean(diffs)
    if centre > 0 and p_better <= alpha:
        verdict = "better"
    elif centre < 0 and p_worse <= alpha:
        verdict = "worse"
    else:
        verdict = "no_evidence"
    low, high = t_interval(diffs)
    return {
        "improvements": diffs, "mean_improvement": centre, "sd_improvement": sample_sd(diffs),
        "ci95": [low, high], "p_better": p_better, "p_worse": p_worse, "verdict": verdict,
    }


# ----------------------------------------------------------------- compare


def split_command(text, what):
    try:
        parts = shlex.split(text)
    except ValueError as exc:
        raise PtkError("cannot parse the %s command: %s" % (what, exc))
    if not parts:
        raise PtkError("the %s command is empty" % what)
    if not any("{seed}" in part for part in parts):
        raise PtkError(
            "the %s command has no {seed}. Write {seed} where the seed goes, for example "
            "\"python train.py --seed {seed}\", so each run differs only by its seed." % what
        )
    return parts


def run_arms(baseline_cmd, candidate_cmd, metric, seeds, budget_metric, timeout, label, claim_id):
    rows, problems = [], []
    for seed in seeds:
        row = {"seed": seed}
        # Arms alternate inside each seed so slow drift in the machine hits both equally.
        for arm, command in (("baseline", baseline_cmd), ("candidate", candidate_cmd)):
            record = run_once(command, seed, timeout=timeout, label=label, claim=claim_id, arm=arm)
            if record["error"]:
                problems.append("%s at seed %s failed: %s" % (arm, seed, record["error"]))
            elif metric not in record["metrics"]:
                problems.append(
                    "%s at seed %s did not report %r. The last line of its output must be a JSON "
                    "object that contains it; it reported %s."
                    % (arm, seed, metric, sorted(record["metrics"]) or "nothing")
                )
            row[arm] = record["metrics"].get(metric)
            row[arm + "_budget"] = record["metrics"].get(budget_metric) if budget_metric else None
            row[arm + "_wall_s"] = record.get("wall_s")
        rows.append(row)
    return rows, problems


def judge(rows, problems, goal, alpha, budget_metric):
    """Turn the per-seed rows into a result with a verdict and the reasons for it."""
    result = {"rows": rows, "notes": []}
    if problems:
        result.update(verdict="invalid", reason="; ".join(problems))
        return result
    baseline = [row["baseline"] for row in rows]
    candidate = [row["candidate"] for row in rows]
    bad = [
        "%s at seed %s" % (arm, row["seed"])
        for row in rows for arm in ("baseline", "candidate")
        if not math.isfinite(row[arm])
    ]
    if bad:
        result.update(verdict="invalid", reason="non-finite metric (a diverged run?): " + ", ".join(bad))
        return result

    if budget_metric:
        have = [row for row in rows if row["baseline_budget"] is not None and row["candidate_budget"] is not None]
        if len(have) == len(rows):
            unequal = [row for row in rows if row["baseline_budget"] != row["candidate_budget"]]
            if unequal:
                first = unequal[0]
                result.update(
                    verdict="unfair",
                    reason="the arms did not train on the same budget: %s is %g for the baseline and "
                    "%g for the candidate at seed %s. Give both the same budget before comparing."
                    % (budget_metric, first["baseline_budget"], first["candidate_budget"], first["seed"]),
                )
                return result
            result["notes"].append("budget: %s equal in every pair" % budget_metric)
        else:
            result["notes"].append(
                "budget not checked: not every run reported %r, so equal compute is unverified" % budget_metric
            )

    result.update(analyse(baseline, candidate, goal, alpha))
    result["reason"] = None
    if len(rows) > 1 and len(set(baseline)) == 1 and len(set(candidate)) == 1:
        result["notes"].append(
            "every seed gave the same value in both arms: either the runs are deterministic or the "
            "seed is not reaching the script. The difference is exact for this setup, but seed "
            "noise was not measured."
        )
    walls = [(row["baseline_wall_s"], row["candidate_wall_s"]) for row in rows]
    base_wall, cand_wall = mean([w[0] for w in walls]), mean([w[1] for w in walls])
    if base_wall > 0 and cand_wall / base_wall > 1.5:
        result["notes"].append(
            "the candidate took %.1fx the baseline's wall time; check the comparison is at equal compute"
            % (cand_wall / base_wall)
        )
    return result


def compare(baseline, candidate, metric, goal="min", seeds=5, seed_start=0, alpha=0.05,
            budget_metric="steps", timeout=None, label=None):
    """Paired comparison of two commands over several seeds. Records and returns a claim."""
    baseline_cmd = split_command(baseline, "baseline")
    candidate_cmd = split_command(candidate, "candidate")
    if goal not in ("min", "max"):
        raise PtkError("goal must be 'min' or 'max'")
    if not 0 < alpha < 1:
        raise PtkError("alpha must be between 0 and 1")
    needed = min_seeds(alpha)
    if seeds < needed:
        raise PtkError(
            "%d seeds cannot reach alpha %g: the smallest possible p-value with %d pairs is %g. "
            "Use at least %d seeds." % (seeds, alpha, seeds, 1.0 / 2 ** seeds, needed)
        )
    hashes = require_guard_intact()
    claim_id = new_id("c")
    seed_list = list(range(seed_start, seed_start + seeds))
    rows, problems = run_arms(baseline_cmd, candidate_cmd, metric, seed_list, budget_metric, timeout, label, claim_id)
    result = judge(rows, problems, goal, alpha, budget_metric)
    if guard_changes():
        result["verdict"] = "invalid"
        result["reason"] = "guarded files changed while the comparison was running"
    claim = {
        "type": "claim", "id": claim_id, "time": now(), "label": label,
        "baseline": baseline, "candidate": candidate, "metric": metric, "goal": goal,
        "alpha": alpha, "budget_metric": budget_metric, "seeds": seed_list, "guard": hashes,
    }
    claim.update(result)
    append_record(claim)
    return claim


def find_claim(claim_id):
    claims = [r for r in read_ledger() if r.get("type") == "claim" and str(r.get("id", "")).startswith(claim_id)]
    if not claims:
        raise PtkError("no claim with id %s; `ptk ledger` lists them" % claim_id)
    if len(claims) > 1:
        raise PtkError("claim id %s is ambiguous: %s" % (claim_id, ", ".join(c["id"] for c in claims)))
    return claims[0]


def verify(claim_id, seeds=None, timeout=None):
    """Repeat a claim's comparison on seeds it has never used. Records and returns the outcome."""
    claim = find_claim(claim_id)
    hashes = require_guard_intact()
    if hashes != claim.get("guard", {}):
        changed = sorted(
            path for path in set(hashes) | set(claim.get("guard", {}))
            if hashes.get(path) != claim.get("guard", {}).get(path)
        )
        raise PtkError(
            "guarded files differ from when the claim was made (%s), so this would not be a "
            "repeat of the same experiment. Make a new claim with `ptk compare`." % ", ".join(changed)
        )
    used = list(claim["seeds"])
    for record in read_ledger():
        if record.get("type") == "verify" and record.get("claim") == claim["id"]:
            used.extend(record.get("seeds", []))
    count = seeds or len(claim["seeds"])
    needed = min_seeds(claim["alpha"])
    if count < needed:
        raise PtkError("use at least %d seeds for alpha %g" % (needed, claim["alpha"]))
    start = max(used) + 1
    seed_list = list(range(start, start + count))
    verify_id = new_id("v")
    rows, problems = run_arms(
        split_command(claim["baseline"], "baseline"), split_command(claim["candidate"], "candidate"),
        claim["metric"], seed_list, claim.get("budget_metric"), timeout, claim.get("label"), verify_id,
    )
    result = judge(rows, problems, claim["goal"], claim["alpha"], claim.get("budget_metric"))
    record = {
        "type": "verify", "id": verify_id, "claim": claim["id"], "time": now(), "seeds": seed_list,
        "claimed": claim["verdict"], "replicated": result["verdict"] == claim["verdict"],
        "metric": claim["metric"], "goal": claim["goal"],
    }
    record.update(result)
    append_record(record)
    return record


# ------------------------------------------------------------------ output


def format_result(record):
    kind = "claim" if record["type"] == "claim" else "verification %s of claim" % record["id"]
    ident = record["id"] if record["type"] == "claim" else record["claim"]
    direction = "lower is better" if record["goal"] == "min" else "higher is better"
    lines = ["%s %s: %s (%s), %d seeds" % (kind, ident, record["metric"], direction, len(record["rows"]))]
    lines.append("  %6s %14s %14s %14s" % ("seed", "baseline", "candidate", "improvement"))
    improvements = record.get("improvements") or [None] * len(record["rows"])
    for row, gain in zip(record["rows"], improvements):
        cells = ["%14.6g" % v if isinstance(v, float) else "%14s" % "-" for v in (row["baseline"], row["candidate"], gain)]
        lines.append("  %6s %s %s %s" % (row["seed"], cells[0], cells[1], cells[2]))
    if record.get("improvements"):
        lines.append(
            "  mean improvement %+.6g (95%% CI %+.6g to %+.6g), one-sided p = %.4g"
            % (record["mean_improvement"], record["ci95"][0], record["ci95"][1],
               record["p_better"] if record["mean_improvement"] >= 0 else record["p_worse"])
        )
    for note in record.get("notes", []):
        lines.append("  note: " + note)
    lines.append("verdict: " + record["verdict"])
    if record.get("reason"):
        lines.append("reason: " + record["reason"])
    if record["type"] == "claim" and record["verdict"] in ("better", "worse"):
        lines.append("next: this is one experiment. Confirm it on fresh seeds with `ptk verify %s`." % record["id"])
    if record["type"] == "verify":
        lines.append("replicated: %s (claimed %s)" % ("yes" if record["replicated"] else "NO", record["claimed"]))
    return "\n".join(lines)


def claim_status(claim, ledger):
    checks = [r for r in ledger if r.get("type") == "verify" and r.get("claim") == claim["id"]]
    if not checks:
        return "unverified"
    return "replicated" if checks[-1].get("replicated") else "failed to replicate"


def report():
    ledger = read_ledger()
    claims = [r for r in ledger if r.get("type") == "claim"]
    if not claims:
        return "No claims recorded. Make one with `ptk compare`."
    lines = [
        "| claim | label | metric | verdict | mean improvement | p | status |",
        "|---|---|---|---|---|---|---|",
    ]
    for claim in claims:
        gain = claim.get("mean_improvement")
        p_value = claim.get("p_better") if (gain or 0) >= 0 else claim.get("p_worse")
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            claim["id"], claim.get("label") or "", claim["metric"], claim["verdict"],
            "%+.6g" % gain if gain is not None else "-",
            "%.4g" % p_value if p_value is not None else "-",
            claim_status(claim, ledger),
        ))
    lines.append("")
    lines.append("Only claims marked `replicated` have been confirmed on seeds they were not found on.")
    repins = [r for r in ledger if r.get("type") == "guard" and r.get("repinned")]
    if repins:
        lines.append("")
        lines.append("Guarded files were changed and pinned again. Claims made before and after a change "
                     "are not comparable with each other:")
        for record in repins:
            lines.append("- %s: %s" % (record.get("time"), ", ".join(
                "%s (%s)" % item for item in sorted(record["repinned"].items()))))
    return "\n".join(lines)


# --------------------------------------------------------------------- cli


def build_parser():
    parser = argparse.ArgumentParser(prog="ptk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version="ptk " + VERSION)
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run a command once and record its metrics")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--timeout", type=float, default=None, help="seconds before the run is killed")
    run.add_argument("--label", default=None)
    run.add_argument("cmd", nargs=argparse.REMAINDER, help="the command, after --")

    cmp_ = sub.add_parser("compare", help="paired comparison of two commands over several seeds")
    cmp_.add_argument("--baseline", required=True, help="command with {seed} in it")
    cmp_.add_argument("--candidate", required=True, help="command with {seed} in it")
    cmp_.add_argument("--metric", required=True, help="field of the final JSON line to compare")
    cmp_.add_argument("--goal", choices=("min", "max"), default="min", help="min for losses (default), max for accuracies")
    cmp_.add_argument("--seeds", type=int, default=5, help="number of paired seeds (default 5)")
    cmp_.add_argument("--seed-start", type=int, default=0)
    cmp_.add_argument("--alpha", type=float, default=0.05)
    cmp_.add_argument("--budget-metric", default="steps",
                      help="field that must be equal in both arms (default: steps); '' to skip")
    cmp_.add_argument("--timeout", type=float, default=None, help="seconds per run")
    cmp_.add_argument("--label", default=None)
    cmp_.add_argument("--json", action="store_true", help="print the full record as JSON")

    ver = sub.add_parser("verify", help="repeat a claim's comparison on fresh seeds")
    ver.add_argument("claim_id")
    ver.add_argument("--seeds", type=int, default=None, help="number of fresh seeds (default: as in the claim)")
    ver.add_argument("--timeout", type=float, default=None)
    ver.add_argument("--json", action="store_true")

    guard = sub.add_parser("guard", help="pin files that must not change between runs")
    guard.add_argument("action", choices=("add", "list", "check"))
    guard.add_argument("paths", nargs="*")

    ledger = sub.add_parser("ledger", help="print recorded runs, claims and verifications")
    ledger.add_argument("--json", action="store_true")

    sub.add_parser("report", help="table of claims and whether they replicated")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            command = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
            record = run_once(command, args.seed, timeout=args.timeout, label=args.label)
            print(json.dumps({k: record[k] for k in ("id", "seed", "exit_code", "wall_s", "metrics", "error")}, sort_keys=True))
            return 0 if not record["error"] else 1
        if args.command == "compare":
            claim = compare(args.baseline, args.candidate, args.metric, goal=args.goal, seeds=args.seeds,
                            seed_start=args.seed_start, alpha=args.alpha,
                            budget_metric=args.budget_metric or None, timeout=args.timeout, label=args.label)
            print(json.dumps(claim, sort_keys=True) if args.json else format_result(claim))
            return 0 if claim["verdict"] != "invalid" else 1
        if args.command == "verify":
            record = verify(args.claim_id, seeds=args.seeds, timeout=args.timeout)
            print(json.dumps(record, sort_keys=True) if args.json else format_result(record))
            return 0 if record["replicated"] else 1
        if args.command == "guard":
            if args.action == "add":
                if not args.paths:
                    raise PtkError("give at least one path to guard")
                guard = guard_add(args.paths)
                print("pinned %d file(s) under: %s" % (len(guard["hashes"]), ", ".join(guard["paths"])))
                return 0
            if args.action == "list":
                for path, digest in sorted(load_guard()["hashes"].items()):
                    print("%s  %s" % (digest[:16], path))
                return 0
            changes = guard_changes()
            for path, reason in sorted(changes.items()):
                print("%s: %s" % (path, reason))
            print("guard: %s" % ("CHANGED" if changes else "intact"))
            return 1 if changes else 0
        if args.command == "ledger":
            for record in read_ledger():
                if args.json:
                    print(json.dumps(record, sort_keys=True))
                elif record.get("type") == "run":
                    print("run    %s seed=%s exit=%s wall=%ss metrics=%s" % (
                        record["id"], record["seed"], record["exit_code"], record["wall_s"],
                        json.dumps(record["metrics"], sort_keys=True)))
                elif record.get("type") == "claim":
                    print("claim  %s %s -> %s" % (record["id"], record["metric"], record["verdict"]))
                elif record.get("type") == "verify":
                    print("verify %s of %s -> %s, replicated=%s" % (
                        record["id"], record["claim"], record["verdict"], record["replicated"]))
                elif record.get("type") == "guard":
                    changed = ", ".join(sorted(record.get("repinned", {}))) or "nothing"
                    print("guard  %s pinned %s; re-pinned after a change: %s" % (
                        record["id"], ", ".join(record.get("paths", [])), changed))
            return 0
        if args.command == "report":
            print(report())
            return 0
        parser.print_help()
        return 2
    except PtkError as exc:
        sys.stderr.write("ptk: %s\n" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
