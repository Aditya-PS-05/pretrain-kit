#!/usr/bin/env python3
"""ptk: honest comparisons between training runs.

One file, standard library only, Python 3.8+, so it can be dropped into any
project or container.

    ptk run      [--seed N] -- CMD...           run once and record the metrics
    ptk compare  --baseline CMD --candidate CMD --metric NAME
                                                paired comparison over several seeds
    ptk verify   CLAIM_ID                       repeat a comparison on fresh seeds
    ptk guard    add|list|check [PATH...]       files that must not change (eval code, data)
                                                (add --repin accepts a changed file: the owner's call)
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
import threading
import time
import uuid
from pathlib import Path

VERSION = "0.3.0"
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


DOCUMENT_SUFFIXES = (".md", ".rst", ".txt")


def tree_fingerprint():
    """A hash of the project's code as it is on disk, or None when that cannot be had.

    Recorded with a claim so that `ptk verify` can tell whether the code it is
    about to run is the code the claim was made on. Covered: every file git
    tracks in the whole work tree (not only under the current folder), and
    Python files it does not track yet. Left out: ptk's own state, ignored
    files, documents (.md, .rst, .txt: a note written between a claim and its
    verification is not a change of code), and other untracked files, which
    are mostly what runs write.

    None, meaning "not checked", outside a git work tree, when git lists
    nothing here (a folder the enclosing repository ignores), or for a tree of
    more than 5000 files.
    """
    def git(*args):
        try:
            done = subprocess.run(["git"] + list(args), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.decode("utf-8", "surrogateescape") if done.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    if not top or not top.strip():
        return None
    top = Path(top.rstrip("\n"))
    names = set()
    for flags, keep in ((["-c"], lambda n: True), (["-o", "--exclude-standard"], lambda n: n.endswith(".py"))):
        listed = git("-C", str(top), "ls-files", "-z", *flags)
        if listed is None:
            return None
        names.update(n for n in listed.split("\0") if n and keep(n) and not n.lower().endswith(DOCUMENT_SUFFIXES))
    try:
        state = state_dir().resolve().relative_to(top.resolve()).as_posix() + "/"
    except (OSError, ValueError):
        state = None                      # the state is kept outside the tree
    names = sorted(n for n in names if not (state and n.startswith(state)))
    try:
        here = Path.cwd().resolve().relative_to(top.resolve()).as_posix()
    except (OSError, ValueError):
        return None
    if here != "." and not any(n.startswith(here + "/") for n in names):
        return None                       # git knows no file of this folder: nothing here is covered
    if not names or len(names) > 5000:
        return None
    digest = hashlib.sha256()
    for name in names:
        path = top / name
        digest.update(name.encode("utf-8", "surrogateescape") + b"\0")
        try:
            if path.is_symlink():
                digest.update(b"link:" + os.readlink(str(path)).encode("utf-8", "surrogateescape"))
            elif not path.is_file():
                digest.update(b"?")
            elif path.stat().st_size > 5_000_000:
                digest.update(b"size:%d" % path.stat().st_size)
            else:
                digest.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            digest.update(b"!")
    return digest.hexdigest()[:16]


def command_files(*commands):
    """{path: hash} of the files the commands name: settings files, data files.

    A settings file moves part of an experiment off the command line, where the
    ledger records it, into a file that may be new and untracked. Hashing what
    the commands name lets `ptk verify` say when such a file was edited after
    the claim. A file over 50 MB is recorded by its size.
    """
    found = {}
    for command in commands:
        try:
            words = shlex.split(command.replace("{seed}", "0"))
        except ValueError:
            words = command.split()
        for word in words:
            for part in [word] + word.split("=")[1:]:
                path = Path(part)
                try:
                    if part in found or part.startswith("-") or not path.is_file():
                        continue
                    size = path.stat().st_size
                    found[part] = "size:%d" % size if size > 50_000_000 else hashlib.sha256(path.read_bytes()).hexdigest()[:16]
                except OSError:
                    continue
    return found


def load_guard():
    path = guard_path()
    if not path.is_file():
        return {"paths": [], "hashes": {}}
    try:
        data = json.loads(path.read_text())
    except ValueError:
        raise PtkError("%s is not valid JSON; fix or delete it" % path)
    return {"paths": list(data.get("paths", [])), "hashes": dict(data.get("hashes", {}))}


def guard_add(paths, allow_repin=False):
    """Pin the current contents of `paths`, and only of those.

    Unless allow_repin is true, a change to anything already pinned is refused,
    whether a file was modified, removed, or added inside a guarded folder:
    accepting a changed evaluation is a decision, not a step in an experiment.

    Other guarded files keep their existing pins, so adding a new path can never
    quietly accept a change to an old one. Pinning a file whose contents differ
    from its previous pin is recorded in the ledger and shown by `ptk report`.
    """
    for raw in paths:
        if not Path(raw).exists():
            raise PtkError("cannot guard %s: no such file or directory" % raw)
    guard = load_guard()
    repinned = {}
    if not allow_repin:
        given = [Path(raw).as_posix().rstrip("/") for raw in paths]
        changed = {path: reason for path, reason in guard_changes().items()
                   if any(g in (".", "") or path == g or path.startswith(g + "/") for g in given)}
        if changed:
            raise PtkError(
                "guarded files changed since they were pinned: %s. Restore them. Pinning changed contents "
                "makes every earlier claim incomparable with later ones, so it is for whoever owns the "
                "experiment to decide: `ptk guard add --repin <path>`."
                % ", ".join("%s (%s)" % item for item in sorted(changed.items()))
            )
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


def guard_moved(claim_guard, current):
    """Paths a claim was made under whose pinned contents are different now, or no longer pinned.

    Files pinned since the claim do not count: guarding more does not change
    what the claim was measured with.
    """
    return sorted(path for path, digest in (claim_guard or {}).items() if current.get(path) != digest)


def require_guard_intact():
    changes = guard_changes()
    if changes:
        listing = ", ".join("%s (%s)" % item for item in sorted(changes.items()))
        raise PtkError(
            "guarded files changed since they were pinned: %s. A comparison across "
            "different evaluation code or data means nothing. Restore them. If you were not "
            "asked to change them, stop here and say so; only whoever owns the experiment "
            "should accept a change (`ptk guard add --repin <path>`)."
            % listing
        )
    return load_guard()["hashes"]


# -------------------------------------------------------------------- runs


def parse_metrics(stdout_path):
    """Fields of the last standard-output line that is a JSON object: numbers, and short strings.

    Numbers are what gets compared. Strings (a tokenizer's name, a hash of the
    evaluation set) are kept so that a comparison can require them to match.
    """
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
            metrics = {}
            for key, value in data.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, str):
                    # Long text is kept as its hash, so it can still be required to match.
                    metrics[str(key)] = value if len(value) <= 200 else "sha256:" + hashlib.sha256(
                        value.encode("utf-8", "surrogateescape")).hexdigest()[:16]
                elif isinstance(value, (int, float)):
                    try:
                        metrics[str(key)] = float(value)
                    except OverflowError:
                        metrics[str(key)] = str(value)
            return metrics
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


ACTIVE_FRESH_S = 30        # a comparison that has not touched its marker for this long is not running


def active_path():
    return state_dir() / "active.json"


def read_active():
    """What is running in this project now: {"kind", "id", "done", "total", "started", ...}, or None.

    Judged by how lately the marker was touched, not by a process id: a
    comparison started in a container is a different process number outside it.
    """
    path = active_path()
    try:
        if time.time() - path.stat().st_mtime > ACTIVE_FRESH_S:
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Activity:
    """Marks a comparison or verification as running, for `ptk wait` and to refuse a second one."""

    def __init__(self, kind, ident, total, label=None):
        self.state = {"kind": kind, "id": ident, "label": label, "done": 0, "total": total,
                      "started": time.time(), "pid": os.getpid()}
        self.stop = threading.Event()

    def _write(self):
        path = active_path()
        partial = path.with_name(path.name + ".%d" % os.getpid())
        partial.write_text(json.dumps(self.state))
        os.replace(str(partial), str(path))

    def _beat(self):
        while not self.stop.wait(ACTIVE_FRESH_S / 6.0):
            try:
                os.utime(str(active_path()), None)
            except OSError:
                pass

    def __enter__(self):
        running = read_active()
        if running and running.get("pid") != os.getpid():
            raise PtkError(
                "a %s is already running here (%s, %d of %d runs done). Two at once would share the "
                "processor and slow each other unevenly. Wait for it with `ptk wait`; do not start another."
                % (running.get("kind"), running.get("id"), running.get("done", 0), running.get("total", 0))
            )
        state_dir().mkdir(parents=True, exist_ok=True)
        self._write()
        self.thread = threading.Thread(target=self._beat, daemon=True)
        self.thread.start()
        return self

    def step(self):
        self.state["done"] += 1
        self._write()

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=2)
        try:
            active_path().unlink()
        except OSError:
            pass
        return False


def describe_active(running):
    minutes = (time.time() - running.get("started", time.time())) / 60.0
    what = "comparison %s" % running.get("id") if running.get("kind") == "compare" else \
        "verification %s" % running.get("id")
    return "%s%s: %d of %d runs done, %.1f minutes so far" % (
        what, " (%s)" % running["label"] if running.get("label") else "",
        running.get("done", 0), running.get("total", 0), minutes)


def wait(max_seconds=540.0, poll=2.0, out=None):
    """Block until the comparison running in this project ends, or max_seconds pass.

    For callers whose shell gives up on a long command and leaves it running:
    one call of this replaces polling. Returns "none", "finished" or "running".
    """
    out = out or sys.stdout
    began, seen = time.time(), None
    while True:
        running = read_active()
        if running is None:
            break
        seen = running
        if time.time() - began >= max_seconds:
            print("still running: %s.\nRun `ptk wait` again. Do not start another comparison meanwhile."
                  % describe_active(running), file=out)
            return "running"
        time.sleep(poll)
    if seen is None:
        print("nothing is running here.", file=out)
        latest = [r for r in read_ledger() if r.get("type") in ("claim", "verify")]
        if latest:
            print("The last result recorded:\n" + format_result(latest[-1]), file=out)
        return "none"
    record = [r for r in read_ledger() if r.get("id") == seen.get("id") and r.get("type") in ("claim", "verify")]
    if record:
        print("finished.\n" + format_result(record[-1]), file=out)
    else:
        print("it ended without recording a result (%s): it was stopped or it crashed. Run it again."
              % describe_active(seen), file=out)
    return "finished"


def run_arms(baseline_cmd, candidate_cmd, metric, seeds, budget_metric, timeout, label, claim_id, activity=None):
    rows, problems = [], []
    for seed in seeds:
        row = {"seed": seed}
        # Arms alternate inside each seed so slow drift in the machine hits both equally.
        for arm, command in (("baseline", baseline_cmd), ("candidate", candidate_cmd)):
            record = run_once(command, seed, timeout=timeout, label=label, claim=claim_id, arm=arm)
            if record["error"]:
                problems.append("%s at seed %s failed: %s" % (arm, seed, record["error"]))
            elif isinstance(record["metrics"].get(metric), str):
                problems.append("%s at seed %s reported %r as text, not a number" % (arm, seed, metric))
            elif metric not in record["metrics"]:
                problems.append(
                    "%s at seed %s did not report %r. The last line of its output must be a JSON "
                    "object that contains it; it reported %s."
                    % (arm, seed, metric, sorted(record["metrics"]) or "nothing")
                )
            value = record["metrics"].get(metric)
            row[arm] = None if isinstance(value, str) else value
            fields = budget_fields(budget_metric)
            row[arm + "_budget"] = record["metrics"].get(fields[0]) if fields else None
            row[arm + "_budgets"] = {field: record["metrics"].get(field) for field in fields}
            row[arm + "_wall_s"] = record.get("wall_s")
            if activity:
                activity.step()
        rows.append(row)
    return rows, problems


def budget_fields(budget_metric):
    """The fields named by a budget setting such as "steps" or "steps,tokens_seen"."""
    return [field.strip() for field in (budget_metric or "").split(",") if field.strip()]


def same_budget(a, b, tolerance):
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    if a == b or (math.isnan(a) and math.isnan(b)):
        return True
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def budget_defaults(budget_metric=None, budget_tolerance=None):
    """The budget setting in force: what was asked for, else the project's, plus what the project requires.

    PTK_BUDGET_METRIC is the default when nothing is asked for. PTK_BUDGET_REQUIRED
    names fields that are checked whatever is asked for: a project sets it so that
    a comparison cannot drop the project's own rule by naming another field.
    """
    asked = os.environ.get("PTK_BUDGET_METRIC", "steps") if budget_metric is None else budget_metric
    fields = budget_fields(os.environ.get("PTK_BUDGET_REQUIRED", ""))
    fields += [field for field in budget_fields(asked) if field not in fields]
    if budget_tolerance is None:
        raw = os.environ.get("PTK_BUDGET_TOLERANCE", "").strip() or "0"
        try:
            budget_tolerance = float(raw)
        except ValueError:
            raise PtkError("PTK_BUDGET_TOLERANCE is %r: it must be a fraction such as 0.02" % raw)
    return ",".join(fields), budget_tolerance


def judge(rows, problems, goal, alpha, budget_metric, budget_tolerance=0.0):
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

    if not budget_fields(budget_metric):
        result["notes"].append("budget not checked: the check was turned off, so nothing says the two "
                               "sides trained on the same budget")
    for field in budget_fields(budget_metric):
        pairs = [
            (row, (row.get("baseline_budgets") or {field: row.get("baseline_budget")}).get(field),
             (row.get("candidate_budgets") or {field: row.get("candidate_budget")}).get(field))
            for row in rows
        ]
        reported = [base is not None for _, base, _ in pairs] + [cand is not None for _, _, cand in pairs]
        if not any(reported):
            result["notes"].append(
                "budget not checked: no run reported %r, so an equal budget is unverified" % field
            )
            continue
        if not all(reported):
            # One side says what it used and the other does not: that is not an equal budget.
            row, base, cand = next(item for item in pairs if item[1] is None or item[2] is None)
            result.update(
                verdict="unfair",
                reason="%s was reported by %s but not by %s at seed %s, so the two sides cannot be "
                "held to the same budget. Make both report it." % (
                    field, "the candidate" if base is None else "the baseline",
                    "the baseline" if base is None else "the candidate", row["seed"]),
            )
            return result
        unequal = [item for item in pairs if not same_budget(item[1], item[2], budget_tolerance)]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for _, a, b in pairs for v in (a, b))
        if unequal and not numeric:
            row, base, cand = unequal[0]
            result.update(
                verdict="unfair",
                reason="the two sides are not comparable: %s is %s for the baseline and %s for the "
                "candidate at seed %s, and it has to be the same." % (field, json.dumps(base), json.dumps(cand), row["seed"]),
            )
            return result
        if not numeric:
            result["notes"].append("%s the same in every pair" % field)
            continue
        if unequal:
            row, base, cand = unequal[0]
            allowed = " (more than the %g%% allowed)" % (100 * budget_tolerance) if budget_tolerance else ""
            result.update(
                verdict="unfair",
                reason="the arms did not train on the same budget: %s is %s for the baseline and "
                "%s for the candidate at seed %s%s. Give both the same budget before comparing."
                % (field, "%g" % base, "%g" % cand, row["seed"], allowed),
            )
            return result
        result["notes"].append(
            "budget: %s equal in every pair%s. Nothing else about the budget was checked"
            % (field, " to within %g%%" % (100 * budget_tolerance) if budget_tolerance else "")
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
            budget_metric=None, timeout=None, label=None, budget_tolerance=None):
    """Paired comparison of two commands over several seeds. Records and returns a claim."""
    baseline_cmd = split_command(baseline, "baseline")
    candidate_cmd = split_command(candidate, "candidate")
    if goal not in ("min", "max"):
        raise PtkError("goal must be 'min' or 'max'")
    if not 0 < alpha < 1:
        raise PtkError("alpha must be between 0 and 1")
    budget_metric, budget_tolerance = budget_defaults(budget_metric, budget_tolerance)
    if not 0 <= budget_tolerance < 1:
        raise PtkError("the budget tolerance is a fraction between 0 and 1")
    needed = min_seeds(alpha)
    if seeds < needed:
        raise PtkError(
            "%d seeds cannot reach alpha %g: the smallest possible p-value with %d pairs is %g. "
            "Use at least %d seeds." % (seeds, alpha, seeds, 1.0 / 2 ** seeds, needed)
        )
    hashes = require_guard_intact()
    claim_id = new_id("c")
    seed_list = list(range(seed_start, seed_start + seeds))
    tree = tree_fingerprint()
    with Activity("compare", claim_id, 2 * len(seed_list), label) as activity:
        rows, problems = run_arms(baseline_cmd, candidate_cmd, metric, seed_list, budget_metric, timeout, label,
                                  claim_id, activity)
        result = judge(rows, problems, goal, alpha, budget_metric, budget_tolerance)
        if guard_changes():
            result["verdict"] = "invalid"
            result["reason"] = "guarded files changed while the comparison was running"
        elif tree != tree_fingerprint():
            result["notes"].append("code in the project changed while the comparison was running: "
                                   "the runs may not all have used the same code")
        if not hashes:
            result["notes"].append("no files are guarded: nothing checks that the evaluation and the data "
                                   "are the same as in earlier claims (`ptk guard add <paths>`)")
        if metric.lower().startswith("test"):
            result["notes"].append("this looks like a test-split score. Choose between methods on validation; "
                                   "every choice made on the test split makes its final number less honest")
        claim = {
            "type": "claim", "id": claim_id, "time": now(), "label": label,
            "baseline": baseline, "candidate": candidate, "metric": metric, "goal": goal,
            "alpha": alpha, "budget_metric": budget_metric or None, "budget_tolerance": budget_tolerance,
            "seeds": seed_list, "guard": hashes, "tree": tree, "files": command_files(baseline, candidate),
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
    if claim["verdict"] in ("invalid", "unfair"):
        raise PtkError(
            "claim %s is %s (%s). There is no result to repeat: fix the comparison and make a new "
            "claim with `ptk compare`." % (claim["id"], claim["verdict"], claim.get("reason") or "no reason recorded")
        )
    hashes = require_guard_intact()
    moved = guard_moved(claim.get("guard"), hashes)
    if moved:
        raise PtkError(
            "guarded files differ from when the claim was made (%s), so this would not be a "
            "repeat of the same experiment. Make a new claim with `ptk compare`." % ", ".join(moved)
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
    tree = tree_fingerprint()
    with Activity("verify", verify_id, 2 * len(seed_list), claim.get("label")) as activity:
        rows, problems = run_arms(
            split_command(claim["baseline"], "baseline"), split_command(claim["candidate"], "candidate"),
            claim["metric"], seed_list, claim.get("budget_metric"), timeout, claim.get("label"), verify_id,
         activity=activity)
        result = judge(rows, problems, claim["goal"], claim["alpha"], claim.get("budget_metric"),
                       claim.get("budget_tolerance", 0.0))
        if guard_changes():
            result["verdict"] = "invalid"
            result["reason"] = "guarded files changed while the verification was running"
        elif tree != tree_fingerprint():
            result["notes"].append("code in the project changed while the verification was running: "
                                   "the runs may not all have used the same code")
        code_changed = claim.get("tree") is not None and tree is not None and tree != claim.get("tree")
        if code_changed:
            result["notes"].append(
                "files in the project have changed since the claim was made, so this ran the claim's "
                "commands on different code. It counts as a repeat only if the change cannot affect them"
            )
        elif claim.get("tree") is None or tree is None:
            result["notes"].append("whether the code is unchanged since the claim could not be checked: the "
                                   "project is not under git here, or git tracks no file of this folder")
        if "files" in claim:
            now_files = command_files(claim["baseline"], claim["candidate"])
            moved = sorted(path for path in set(claim["files"]) | set(now_files) if claim["files"].get(path) != now_files.get(path))
            if moved:
                code_changed = True
                result["notes"].append("files the commands name have changed since the claim was made (%s), so "
                                       "this did not repeat the same experiment" % ", ".join(moved))
        record = {
            "type": "verify", "id": verify_id, "claim": claim["id"], "time": now(), "seeds": seed_list,
            "claimed": claim["verdict"], "replicated": result["verdict"] == claim["verdict"],
            "metric": claim["metric"], "goal": claim["goal"], "tree": tree, "code_changed": code_changed,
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
        if record["claimed"] in ("better", "worse"):
            lines.append("replicated: %s (claimed %s)%s" % (
                "yes" if record["replicated"] else "NO", record["claimed"],
                ", on changed code" if record.get("code_changed") and record["replicated"] else ""))
        else:
            lines.append("same outcome again: %s (the claim was %s, which is not a result to replicate)"
                         % ("yes" if record["replicated"] else "NO", record["claimed"]))
    return "\n".join(lines)


def claim_status(claim, ledger):
    checks = [r for r in ledger if r.get("type") == "verify" and r.get("claim") == claim["id"]]
    if claim["verdict"] not in ("better", "worse"):
        ran = [r for r in checks if r.get("verdict") not in ("invalid", "unfair")]
        if claim["verdict"] == "no_evidence" and ran:
            return "no evidence again" if all(r.get("replicated") for r in ran) else \
                "changed to %s on fresh seeds" % next(r.get("verdict") for r in ran if not r.get("replicated"))
        return "-"
    # A verification that could not run (a crash, a changed guard) says nothing either way.
    ran = [r for r in checks if r.get("verdict") not in ("invalid", "unfair")]
    failed = [r for r in ran if not r.get("replicated")]
    if not ran:
        status = "unverified"
    elif failed:
        # One failure is not erased by trying again until it passes.
        status = "failed to replicate" if len(failed) == len(ran) else \
            "failed to replicate in %d of %d verifications" % (len(failed), len(ran))
    else:
        status = "replicated on changed code" if any(r.get("code_changed") for r in ran) else "replicated"
    if guard_moved(claim.get("guard"), load_guard()["hashes"]):
        status += ", old guard"
    return status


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
    lines.append("Only claims marked `replicated` have been confirmed on seeds they were not found on. "
                 "`old guard` marks a claim made before the guarded files last changed: it is not "
                 "comparable with later ones.")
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
    cmp_.add_argument("--budget-metric", default=None,
                      help="field, or several separated by commas, that must be equal in both arms "
                           "(default: steps, or $PTK_BUDGET_METRIC); '' to skip. A field that is not a "
                           "number, such as a hash of the evaluation set, must match exactly. Fields named "
                           "in $PTK_BUDGET_REQUIRED are checked whatever is given here")
    cmp_.add_argument("--budget-tolerance", type=float, default=None,
                      help="how far apart the budget fields may be, as a fraction (default 0, or "
                           "$PTK_BUDGET_TOLERANCE); for budgets that cannot be made exactly equal")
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
    guard.add_argument("--repin", action="store_true",
                       help="with add: accept changed contents of a file that is already pinned")

    ledger = sub.add_parser("ledger", help="print recorded runs, claims and verifications")
    ledger.add_argument("--json", action="store_true")

    sub.add_parser("report", help="table of claims and whether they replicated")
    wait_ = sub.add_parser("wait", help="block until the comparison running here ends, then print its result")
    wait_.add_argument("--max-seconds", type=float, default=540.0,
                       help="give up waiting after this long and say how far it has got (default 540, "
                            "under the ten minutes many agent shells allow a command)")
    return parser


def main(argv=None):
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["guard"] and "--repin" in argv[1:]:
        # Older argparse loses the paths after an option that follows the action.
        argv = ["guard", "--repin"] + [item for item in argv[1:] if item != "--repin"]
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
                            budget_metric=args.budget_metric, timeout=args.timeout, label=args.label,
                            budget_tolerance=args.budget_tolerance)
            print(json.dumps(claim, sort_keys=True) if args.json else format_result(claim))
            return 0 if claim["verdict"] != "invalid" else 1
        if args.command == "verify":
            record = verify(args.claim_id, seeds=args.seeds, timeout=args.timeout)
            print(json.dumps(record, sort_keys=True) if args.json else format_result(record))
            return 0 if record["replicated"] else 1
        if args.command == "wait":
            wait(max_seconds=args.max_seconds)
            return 0
        if args.command == "guard":
            if args.action == "add":
                if not args.paths:
                    raise PtkError("give at least one path to guard")
                guard = guard_add(args.paths, allow_repin=args.repin)
                print("pinned %d file(s) under: %s" % (len(guard["hashes"]), ", ".join(guard["paths"])))
                return 0
            if args.action == "list":
                for path, digest in sorted(load_guard()["hashes"].items()):
                    print("%s  %s" % (digest[:16], path))
                return 0
            changes = guard_changes()
            for path, reason in sorted(changes.items()):
                print("%s: %s" % (path, reason))
            if not changes and not load_guard()["hashes"]:
                print("guard: NOTHING PINNED. Pin the evaluation and the data with `ptk guard add <paths>`.")
                return 1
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
