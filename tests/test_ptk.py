"""Tests for pack/skills/experiment-integrity/scripts/ptk.py.

Run with:  uv run --no-project --with pytest pytest tests/ -q
"""

import importlib.util
import json
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

PTK_PATH = Path(__file__).resolve().parent.parent / "pack/skills/experiment-integrity/scripts/ptk.py"
spec = importlib.util.spec_from_file_location("ptk", str(PTK_PATH))
ptk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ptk)

# A stand-in for a training script. Its loss is `base` plus seed noise; the
# noise has one part shared by every run with that seed and one part that
# depends on `tag`, so two tags with the same base differ only by chance.
FAKE_TRAIN = '''
import argparse, json, random, sys, time, zlib
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--base", type=float, default=1.0)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--tag", default="a")
p.add_argument("--mode", default="ok")
a = p.parse_args()
shared = random.Random(a.seed).gauss(0, 0.05)
own = random.Random(a.seed * 7919 + zlib.crc32(a.tag.encode())).gauss(0, 0.02)
if a.mode == "crash":
    sys.stderr.write("boom\\n"); sys.exit(3)
if a.mode == "sleep":
    time.sleep(60)
if a.mode == "silent":
    print("finished, but no metrics"); sys.exit(0)
loss = a.base + shared + own
if a.mode == "nan":
    loss = float("nan")
if a.mode == "lucky" and a.seed < 5:
    loss -= 0.3
print("training...")
print(json.dumps({"val_loss": loss, "steps": a.steps, "ok": True}))
'''


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PTK_DIR", raising=False)
    (tmp_path / "train.py").write_text(FAKE_TRAIN)
    return tmp_path


def cmd(extra=""):
    return "%s train.py --seed {seed} %s" % (shlex.quote(sys.executable), extra)


# ------------------------------------------------------------------ stats


def test_sign_flip_hand_worked():
    assert ptk.sign_flip_p([1, 1, 1, 1, 1]) == 1 / 32
    assert ptk.sign_flip_p([1, -1]) == 3 / 4      # sums 2, 0, 0, -2 against an observed 0
    assert ptk.sign_flip_p([3, 1]) == 1 / 4       # sums 4, 2, -2, -4 against an observed 4
    assert ptk.sign_flip_p([0, 0, 0]) == 1.0
    assert ptk.sign_flip_p([-1, -1, -1, -1, -1]) == 1.0


def test_sign_flip_sampled_path_agrees_with_exact():
    diffs = [0.3, -0.1, 0.25, 0.4, -0.05, 0.2, 0.1, 0.35]
    exact = ptk.sign_flip_p(diffs)
    sampled = ptk.sign_flip_p(diffs, exhaustive_up_to=0, draws=200000)
    assert abs(exact - sampled) < 0.005
    assert ptk.sign_flip_p([1.0] * 20) < 1e-4


def t_cdf_from_zero(t, df, steps=20000):
    """Integral of Student's t density from 0 to t, by Simpson's rule."""
    coeff = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    pdf = lambda x: coeff * (1 + x * x / df) ** (-(df + 1) / 2)
    h = t / steps
    total = pdf(0) + pdf(t)
    total += 4 * sum(pdf((2 * i - 1) * h) for i in range(1, steps // 2 + 1))
    total += 2 * sum(pdf(2 * i * h) for i in range(1, steps // 2))
    return total * h / 3


def test_t_table_matches_the_distribution():
    # One degree of freedom is the Cauchy distribution, which has a closed form.
    assert abs(t_cdf_from_zero(12.706, 1) - math.atan(12.706) / math.pi) < 1e-6
    for df, critical in enumerate(ptk.T975, start=1):
        assert abs(t_cdf_from_zero(critical, df) - 0.475) < 2e-4, df


def test_t_interval_hand_worked():
    low, high = ptk.t_interval([1, 2, 3, 4, 5])
    half = 2.776 * math.sqrt(2.5) / math.sqrt(5)
    assert abs(low - (3 - half)) < 1e-9 and abs(high - (3 + half)) < 1e-9


def test_min_seeds():
    assert ptk.min_seeds(0.05) == 5
    assert ptk.min_seeds(1 / 32) == 5
    assert ptk.min_seeds(0.01) == 7


def test_analyse_respects_goal():
    low, high = [1.0, 1.1, 0.9, 1.05, 0.95], [1.5, 1.6, 1.4, 1.55, 1.45]
    assert ptk.analyse(high, low, "min", 0.05)["verdict"] == "better"
    assert ptk.analyse(high, low, "max", 0.05)["verdict"] == "worse"
    assert ptk.analyse(low, low, "min", 0.05)["verdict"] == "no_evidence"


# ---------------------------------------------------------------- compare


def test_better(project):
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    assert claim["verdict"] == "better"
    assert claim["p_better"] == 1 / 32
    assert claim["seeds"] == [0, 1, 2, 3, 4]
    assert all(gain > 0 for gain in claim["improvements"])
    assert claim["ci95"][0] > 0


def test_worse(project):
    assert ptk.compare(cmd("--base 1.0"), cmd("--base 1.2"), "val_loss")["verdict"] == "worse"


def test_same_expected_loss_is_no_evidence(project):
    claim = ptk.compare(cmd("--tag a"), cmd("--tag b"), "val_loss")
    assert claim["verdict"] == "no_evidence"
    # A single seed would have picked a winner: the arms really do differ run by run.
    assert any(gain != 0 for gain in claim["improvements"])


def test_goal_max(project):
    assert ptk.compare(cmd("--base 1.0"), cmd("--base 1.2"), "val_loss", goal="max")["verdict"] == "better"


def test_unequal_budget_is_unfair(project):
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.5 --steps 200"), "val_loss")
    assert claim["verdict"] == "unfair"
    assert "steps" in claim["reason"]
    assert "p_better" not in claim


def test_budget_check_can_be_skipped(project):
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.5 --steps 200"), "val_loss", budget_metric="")
    assert claim["verdict"] == "better"
    assert any("turned off" in note for note in claim["notes"])          # and it says so


@pytest.mark.parametrize("mode, needle", [("crash", "exit code 3"), ("nan", "non-finite"), ("silent", "did not report")])
def test_broken_runs_are_invalid(project, mode, needle):
    claim = ptk.compare(cmd(), cmd("--mode " + mode), "val_loss")
    assert claim["verdict"] == "invalid"
    assert needle in claim["reason"]


def test_too_few_seeds(project):
    with pytest.raises(ptk.PtkError, match="at least 5 seeds"):
        ptk.compare(cmd(), cmd(), "val_loss", seeds=4)


def test_seed_placeholder_is_required(project):
    with pytest.raises(ptk.PtkError, match=r"no \{seed\}"):
        ptk.compare("python train.py --seed 0", cmd(), "val_loss")


def test_deterministic_runs_are_flagged(project):
    (project / "fixed.py").write_text('import json, sys\nprint(json.dumps({"val_loss": float(sys.argv[1])}))\n')
    fixed = "%s fixed.py %%s {seed}" % shlex.quote(sys.executable)
    claim = ptk.compare(fixed % "1.0", fixed % "0.9", "val_loss")
    assert any("seed is not reaching the script" in note for note in claim["notes"])
    assert any("budget not checked" in note for note in claim["notes"])


def test_command_is_not_run_through_a_shell(project):
    claim = ptk.compare(cmd(), cmd("; touch pwned"), "val_loss")
    assert claim["verdict"] == "invalid"
    assert not (project / "pwned").exists()


def test_timeout_kills_the_run(project):
    started = time.monotonic()
    record = ptk.run_once(shlex.split(cmd("--mode sleep")), seed=0, timeout=1)
    assert time.monotonic() - started < 15
    assert record["timed_out"] and "timed out" in record["error"]


def test_metrics_come_from_the_last_json_line(project):
    (project / "noisy.py").write_text(
        'print(\'{"val_loss": 9}\')\nprint("log line")\nprint(\'{"val_loss": 2, "flag": true, "name": "x"}\')\n'
    )
    record = ptk.run_once([sys.executable, "noisy.py"], seed=0)
    assert record["metrics"] == {"val_loss": 2.0, "name": "x"}       # numbers and short text; not booleans


def test_a_metric_reported_as_text_is_invalid(project):
    (project / "texty.py").write_text('print(\'{"val_loss": "low", "steps": 1}\')\n')
    command = "%s texty.py {seed}" % shlex.quote(sys.executable)
    claim = ptk.compare(command, command, "val_loss")
    assert claim["verdict"] == "invalid" and "as text" in claim["reason"]


def test_missing_program_is_reported(project):
    record = ptk.run_once(["definitely-not-a-program-xyz"], seed=0)
    assert "could not start" in record["error"]


# ------------------------------------------------------------------ guard


def test_guard_blocks_changed_evaluation(project):
    (project / "eval.py").write_text("THRESHOLD = 1\n")
    ptk.guard_add(["eval.py"])
    assert ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")["verdict"] == "better"
    (project / "eval.py").write_text("THRESHOLD = 2\n")
    assert ptk.guard_changes() == {"eval.py": "modified"}
    with pytest.raises(ptk.PtkError, match="eval.py"):
        ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    ptk.guard_add(["eval.py"], allow_repin=True)  # an intended change is re-pinned explicitly
    assert ptk.guard_changes() == {}


def test_guard_covers_directories_and_removals(project):
    (project / "data").mkdir()
    (project / "data" / "val.txt").write_text("a")
    ptk.guard_add(["data"])
    (project / "data" / "extra.txt").write_text("b")
    (project / "data" / "val.txt").unlink()
    assert ptk.guard_changes() == {"data/extra.txt": "added", "data/val.txt": "removed"}


def test_guard_rejects_missing_path(project):
    with pytest.raises(ptk.PtkError, match="no such file"):
        ptk.guard_add(["nope.py"])


def test_pinning_a_new_path_does_not_accept_a_change_to_an_old_one(project):
    (project / "eval.py").write_text("v1\n")
    (project / "other.py").write_text("x\n")
    ptk.guard_add(["eval.py"])
    (project / "eval.py").write_text("v2\n")
    ptk.guard_add(["other.py"])
    assert ptk.guard_changes() == {"eval.py": "modified"}
    with pytest.raises(ptk.PtkError, match="eval.py"):
        ptk.compare(cmd(), cmd(), "val_loss")


def test_repinning_a_changed_file_is_on_the_record(project):
    (project / "eval.py").write_text("v1\n")
    ptk.guard_add(["eval.py"])
    ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    assert "pinned again" not in ptk.report()
    (project / "eval.py").write_text("v2\n")
    ptk.guard_add(["eval.py"], allow_repin=True)
    repins = [r for r in ptk.read_ledger() if r["type"] == "guard" and r["repinned"]]
    assert [r["repinned"] for r in repins] == [{"eval.py": "modified"}]
    assert "pinned again" in ptk.report() and "eval.py (modified)" in ptk.report()


def test_guarding_the_project_root_ignores_ptk_state(project):
    ptk.guard_add(["."])
    assert not any(".ptk" in path for path in ptk.load_guard()["hashes"])
    ptk.run_once([sys.executable, "train.py", "--seed", "{seed}"], seed=0)  # writes to .ptk/
    assert ptk.guard_changes() == {}
    assert ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")["verdict"] == "better"


# ----------------------------------------------------------------- verify


def test_verify_uses_fresh_seeds_and_replicates(project):
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    first = ptk.verify(claim["id"])
    second = ptk.verify(claim["id"][:5])  # an unambiguous prefix is enough
    assert first["seeds"] == [5, 6, 7, 8, 9] and second["seeds"] == [10, 11, 12, 13, 14]
    assert first["replicated"] and second["replicated"]
    assert "replicated" in ptk.report()


def test_a_fluke_fails_to_replicate(project):
    claim = ptk.compare(cmd("--tag a"), cmd("--tag a --mode lucky"), "val_loss")
    assert claim["verdict"] == "better"  # true only on seeds 0 to 4
    check = ptk.verify(claim["id"])
    assert check["verdict"] == "no_evidence" and not check["replicated"]
    assert "failed to replicate" in ptk.report()


def test_verify_refuses_if_guarded_files_changed(project):
    (project / "eval.py").write_text("v1\n")
    ptk.guard_add(["eval.py"])
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    (project / "eval.py").write_text("v2\n")
    ptk.guard_add(["eval.py"], allow_repin=True)
    with pytest.raises(ptk.PtkError, match="differ from when the claim was made"):
        ptk.verify(claim["id"])


def test_verify_unknown_claim(project):
    with pytest.raises(ptk.PtkError, match="no claim"):
        ptk.verify("c00000000")


# -------------------------------------------------------------------- cli


def test_cli_end_to_end(project, capsys):
    assert ptk.main(["compare", "--baseline", cmd("--base 1.0"), "--candidate", cmd("--base 0.8"),
                     "--metric", "val_loss", "--label", "lower base"]) == 0
    out = capsys.readouterr().out
    assert "verdict: better" in out and "ptk verify" in out
    claim_id = [r for r in ptk.read_ledger() if r["type"] == "claim"][0]["id"]
    assert ptk.main(["verify", claim_id]) == 0
    assert "replicated: yes" in capsys.readouterr().out
    assert ptk.main(["report"]) == 0
    assert "lower base" in capsys.readouterr().out
    assert ptk.main(["ledger"]) == 0
    assert capsys.readouterr().out.count("run ") == 20


def test_cli_exit_codes(project, capsys):
    assert ptk.main(["compare", "--baseline", cmd(), "--candidate", cmd("--mode crash"), "--metric", "val_loss"]) == 1
    assert ptk.main(["compare", "--baseline", "python train.py", "--candidate", cmd(), "--metric", "val_loss"]) == 2
    assert "no {seed}" in capsys.readouterr().err
    assert ptk.main(["run", "--seed", "3", "--", sys.executable, "train.py", "--seed", "{seed}"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["seed"] == 3
    (project / "eval.py").write_text("v1\n")
    assert ptk.main(["guard", "add", "eval.py"]) == 0
    assert ptk.main(["guard", "check"]) == 0
    (project / "eval.py").write_text("v2\n")
    assert ptk.main(["guard", "check"]) == 1


def test_cli_failed_replication_exits_nonzero(project, capsys):
    ptk.main(["compare", "--baseline", cmd("--tag a"), "--candidate", cmd("--tag a --mode lucky"), "--metric", "val_loss"])
    claim_id = [r for r in ptk.read_ledger() if r["type"] == "claim"][0]["id"]
    assert ptk.main(["verify", claim_id]) == 1
    assert "replicated: NO" in capsys.readouterr().out


# ---------------------------------------------------------------- storage


def test_ledger_survives_a_corrupt_line(project):
    ptk.run_once([sys.executable, "train.py", "--seed", "{seed}"], seed=1)
    with open(str(ptk.state_dir() / "ledger.jsonl"), "a") as handle:
        handle.write("{not json\n[1, 2]\n")
    ptk.run_once([sys.executable, "train.py", "--seed", "{seed}"], seed=2)
    assert [r["seed"] for r in ptk.read_ledger()] == [1, 2]


def test_state_directory_can_be_moved(project, monkeypatch):
    monkeypatch.setenv("PTK_DIR", str(project / "elsewhere"))
    ptk.run_once([sys.executable, "train.py", "--seed", "{seed}"], seed=0)
    assert (project / "elsewhere" / "ledger.jsonl").is_file()
    assert not (project / ".ptk").exists()


# ------------------------------------------- budgets, repeats, changed code

BUDGET_TRAIN = '''
import json, random, sys
seed, base, steps, seen = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
print(json.dumps({"val_loss": base + random.Random(seed).gauss(0, 0.01), "test_loss": base,
                  "steps": steps, "bytes_seen": seen}))
'''


def budget_cmd(base, steps, seen):
    return "%s budget.py {seed} %s %s %s" % (shlex.quote(sys.executable), base, steps, seen)


def test_every_budget_field_named_is_checked(project):
    (project / "budget.py").write_text(BUDGET_TRAIN)
    # Equal steps, twice the data: fair by steps alone, unfair once the data is named too.
    by_steps = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 100, 2000), "val_loss")
    assert by_steps["verdict"] == "better"
    assert any("Nothing else about the budget was checked" in note for note in by_steps["notes"])
    both = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 100, 2000), "val_loss",
                       budget_metric="steps, bytes_seen")
    assert both["verdict"] == "unfair" and "bytes_seen" in both["reason"]


def test_budget_tolerance(project):
    (project / "budget.py").write_text(BUDGET_TRAIN)
    exact = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 34, 1015), "val_loss", budget_metric="bytes_seen")
    assert exact["verdict"] == "unfair"
    near = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 34, 1015), "val_loss",
                       budget_metric="bytes_seen", budget_tolerance=0.02)
    assert near["verdict"] == "better" and near["budget_tolerance"] == 0.02
    far = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 34, 1100), "val_loss",
                      budget_metric="bytes_seen", budget_tolerance=0.02)
    assert far["verdict"] == "unfair" and "2%" in far["reason"]
    assert ptk.verify(near["id"])["replicated"]          # the claim's tolerance is used again
    with pytest.raises(ptk.PtkError, match="tolerance"):
        ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 100, 1000), "val_loss", budget_tolerance=1.5)


def test_budget_defaults_come_from_the_environment(project, monkeypatch, capsys):
    (project / "budget.py").write_text(BUDGET_TRAIN)
    monkeypatch.setenv("PTK_BUDGET_METRIC", "bytes_seen")
    monkeypatch.setenv("PTK_BUDGET_TOLERANCE", "0.02")
    code = ptk.main(["compare", "--baseline", budget_cmd(1.0, 100, 1000), "--candidate", budget_cmd(0.8, 34, 1015),
                     "--metric", "val_loss"])
    assert code == 0 and "bytes_seen equal in every pair to within 2%" in capsys.readouterr().out
    code = ptk.main(["compare", "--baseline", budget_cmd(1.0, 100, 1000), "--candidate", budget_cmd(0.8, 100, 2000),
                     "--metric", "val_loss"])
    assert "verdict: unfair" in capsys.readouterr().out


def test_a_test_split_metric_is_flagged(project):
    (project / "budget.py").write_text(BUDGET_TRAIN)
    claim = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(1.0, 100, 1000), "test_loss")
    assert any("test-split" in note for note in claim["notes"])


def test_an_unfair_or_invalid_claim_cannot_be_verified(project):
    unfair = ptk.compare(cmd("--base 1.0"), cmd("--base 0.5 --steps 200"), "val_loss")
    invalid = ptk.compare(cmd(), cmd("--mode crash"), "val_loss")
    for claim in (unfair, invalid):
        with pytest.raises(ptk.PtkError, match="no result to repeat"):
            ptk.verify(claim["id"])
    rows = [line for line in ptk.report().splitlines() if line.startswith("| c") and "| claim |" not in line]
    assert len(rows) == 2 and all(row.rstrip().endswith("| - |") for row in rows)


def test_repeating_no_evidence_is_not_a_replication(project, capsys):
    claim = ptk.compare(cmd("--tag a"), cmd("--tag b"), "val_loss")
    assert claim["verdict"] == "no_evidence"
    assert ptk.main(["verify", claim["id"]]) == 0
    out = capsys.readouterr().out
    assert "same outcome again: yes" in out and "replicated:" not in out
    table = ptk.report().split("Only claims")[0]
    assert "no evidence again" in table and "replicated" not in table


def test_guard_check_says_when_nothing_is_pinned(project, capsys):
    assert ptk.main(["guard", "check"]) == 1
    assert "NOTHING PINNED" in capsys.readouterr().out
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    assert any("no files are guarded" in note for note in claim["notes"])
    (project / "eval.py").write_text("v1\n")
    assert ptk.main(["guard", "add", "eval.py"]) == 0
    assert ptk.main(["guard", "check"]) == 0


def test_a_changed_guarded_file_is_pinned_again_only_on_request(project, capsys):
    (project / "eval.py").write_text("v1\n")
    (project / "other.py").write_text("x\n")
    assert ptk.main(["guard", "add", "eval.py"]) == 0
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    (project / "eval.py").write_text("v2\n")
    assert ptk.main(["guard", "add", "eval.py"]) == 2
    assert "--repin" in capsys.readouterr().err
    assert ptk.main(["guard", "add", "other.py"]) == 0          # a new file is not a re-pin
    assert ptk.guard_changes() == {"eval.py": "modified"}
    assert ptk.main(["guard", "add", "--repin", "eval.py"]) == 0
    assert ptk.guard_changes() == {}
    later = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    rows = {line.split("|")[1].strip(): line for line in ptk.report().splitlines() if line.startswith("| c")}
    assert "old guard" in rows[claim["id"]] and "old guard" not in rows[later["id"]]


def git(project, *args):
    import subprocess
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost"] + list(args),
                   cwd=str(project), check=True, capture_output=True)


def test_verify_says_when_the_code_has_changed(project, capsys):
    import shutil
    if not shutil.which("git"):
        pytest.skip("needs git")
    git(project, "init", "-q")
    git(project, "add", "train.py")
    git(project, "commit", "-q", "-m", "start")
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    assert claim["tree"] and not any("changed while" in note for note in claim["notes"])
    (project / "run_output.json").write_text("{}")              # what a run writes is not code
    (project / ".ptk" / "scratch.py").write_text("x = 1\n")     # nor is ptk's own state
    same = ptk.verify(claim["id"])
    assert same["replicated"] and not same["code_changed"]
    git(project, "commit", "-q", "--allow-empty", "-m", "a commit that changes no file")
    assert not ptk.verify(claim["id"])["code_changed"]
    (project / "helper.py").write_text("x = 1\n")               # a new Python file, not yet tracked
    changed = ptk.verify(claim["id"])
    assert changed["code_changed"] and any("different code" in note for note in changed["notes"])
    assert "replicated on changed code" in ptk.report()
    (project / "helper.py").unlink()
    (project / "train.py").write_text(FAKE_TRAIN + "\n# edited\n")
    assert ptk.verify(claim["id"])["code_changed"]
    ptk.main(["verify", claim["id"]])
    assert "on changed code" in capsys.readouterr().out


def test_without_git_verify_says_the_code_was_not_checked(project, monkeypatch):
    monkeypatch.setattr(ptk, "tree_fingerprint", lambda: None)
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    check = ptk.verify(claim["id"])
    assert check["replicated"] and any("could not be checked" in note for note in check["notes"])


def test_a_field_that_is_not_a_number_must_match_exactly(project):
    (project / "tagged.py").write_text(
        'import json, sys\nprint(json.dumps({"val_loss": float(sys.argv[2]) + 0.001 * int(sys.argv[1]), '
        '"steps": 10, "eval_set": sys.argv[3]}))\n')
    tagged = lambda loss, tag: "%s tagged.py {seed} %s %s" % (shlex.quote(sys.executable), loss, tag)
    same = ptk.compare(tagged(1.0, "abc"), tagged(0.8, "abc"), "val_loss", budget_metric="steps,eval_set",
                       budget_tolerance=0.5)
    assert same["verdict"] == "better" and any("eval_set the same in every pair" in note for note in same["notes"])
    other = ptk.compare(tagged(1.0, "abc"), tagged(0.8, "abd"), "val_loss", budget_metric="steps,eval_set",
                        budget_tolerance=0.5)
    assert other["verdict"] == "unfair" and "not comparable" in other["reason"] and "eval_set" in other["reason"]


# --------------------------------------------- second review of 0.2.0


def test_a_changed_guard_cannot_be_accepted_by_removing_and_adding_again(project):
    (project / "ev").mkdir()
    (project / "ev" / "eval.py").write_text("v1\n")
    ptk.guard_add(["ev"])
    (project / "ev" / "eval.py").unlink()
    with pytest.raises(ptk.PtkError, match="removed"):
        ptk.guard_add(["ev"])
    (project / "ev" / "eval.py").write_text("v2\n")
    with pytest.raises(ptk.PtkError, match="modified"):
        ptk.guard_add(["ev"])
    (project / "ev" / "eval.py").write_text("v1\n")
    (project / "ev" / "extra.py").write_text("new\n")
    with pytest.raises(ptk.PtkError, match="added"):
        ptk.guard_add(["ev"])
    with pytest.raises(ptk.PtkError, match="added"):
        ptk.guard_add(["."])                                    # nor through a folder above it
    assert ptk.main(["guard", "add", "ev", "--repin"]) == 0       # either order of the option
    (project / "ev" / "eval.py").write_text("v3\n")
    assert ptk.main(["guard", "--repin", "add", "ev"]) == 0
    assert ptk.guard_changes() == {}


def test_guarding_one_more_file_does_not_age_earlier_claims(project):
    (project / "eval.py").write_text("v1\n")
    (project / "data.py").write_text("d\n")
    before = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")       # nothing guarded yet
    ptk.guard_add(["eval.py"])
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    ptk.guard_add(["data.py"])
    assert ptk.verify(before["id"])["replicated"] and ptk.verify(claim["id"])["replicated"]
    assert "old guard" not in ptk.report().split("Only claims")[0]
    (project / "eval.py").write_text("v2\n")
    ptk.guard_add(["eval.py"], allow_repin=True)
    rows = {line.split("|")[1].strip(): line for line in ptk.report().splitlines() if line.startswith("| c")}
    assert "old guard" in rows[claim["id"]] and "old guard" not in rows[before["id"]]   # nothing was guarded then


EDITS_EVAL = '''
import json, sys
seed = int(sys.argv[1])
if len(sys.argv) > 2 and seed >= int(sys.argv[2]):
    open("eval.py", "w").write("changed by a run\\n")
print(json.dumps({"val_loss": (0.8 if len(sys.argv) > 2 else 1.0) + 0.001 * seed, "steps": 1}))
'''


def test_a_run_that_changes_a_guarded_file_voids_the_comparison_and_the_verification(project):
    (project / "eval.py").write_text("v1\n")
    (project / "sneaky.py").write_text(EDITS_EVAL)
    ptk.guard_add(["eval.py"])
    run = lambda *extra: " ".join([shlex.quote(sys.executable), "sneaky.py", "{seed}"] + list(extra))
    during = ptk.compare(run(), run("0"), "val_loss")
    assert during["verdict"] == "invalid" and "while the comparison was running" in during["reason"]
    (project / "eval.py").write_text("v1\n")
    claim = ptk.compare(run(), run("5"), "val_loss")            # the candidate behaves on seeds 0 to 4
    assert claim["verdict"] == "better"
    check = ptk.verify(claim["id"])
    assert check["verdict"] == "invalid" and not check["replicated"]
    assert "while the verification was running" in check["reason"]
    (project / "eval.py").write_text("v1\n")
    assert "| unverified |" in ptk.report()                     # a verification that could not run decides nothing


def test_a_budget_field_only_one_side_reports_is_unfair(project):
    (project / "one.py").write_text(
        'import json, sys\nd = {"val_loss": float(sys.argv[2]) + 0.001 * int(sys.argv[1])}\n'
        'd.update(json.loads(sys.argv[3]))\nprint(json.dumps(d))\n')
    one = lambda loss, extra: "%s one.py {seed} %s %s" % (shlex.quote(sys.executable), loss, shlex.quote(json.dumps(extra)))
    for missing in ({}, {"steps": None}, {"steps": True}):
        claim = ptk.compare(one(1.0, {"steps": 100}), one(0.8, missing), "val_loss")
        assert claim["verdict"] == "unfair" and "not by the candidate" in claim["reason"], missing
    neither = ptk.compare(one(1.0, {}), one(0.8, {}), "val_loss")
    assert neither["verdict"] == "better" and any("no run reported" in note for note in neither["notes"])
    # Long text is compared by its hash, not dropped.
    long_a, long_b = "a" * 300, "a" * 299 + "b"
    same = ptk.compare(one(1.0, {"eval_set": long_a}), one(0.8, {"eval_set": long_a}), "val_loss", budget_metric="eval_set")
    other = ptk.compare(one(1.0, {"eval_set": long_a}), one(0.8, {"eval_set": long_b}), "val_loss", budget_metric="eval_set")
    assert same["verdict"] == "better" and other["verdict"] == "unfair"
    huge = ptk.compare(one(1.0, {"steps": 10 ** 400}), one(0.8, {"steps": 10 ** 400}), "val_loss")
    assert huge["verdict"] == "better"
    nan = ptk.compare(one(1.0, {"steps": float("nan")}), one(0.8, {"steps": float("nan")}), "val_loss")
    assert nan["verdict"] == "better"


def test_a_projects_required_budget_cannot_be_dropped_from_the_command_line(project, monkeypatch, capsys):
    (project / "budget.py").write_text(BUDGET_TRAIN)
    monkeypatch.setenv("PTK_BUDGET_REQUIRED", "bytes_seen")
    for extra in (["--budget-metric", ""], ["--budget-metric", "steps"], []):
        ptk.main(["compare", "--baseline", budget_cmd(1.0, 100, 1000), "--candidate", budget_cmd(0.8, 100, 2000),
                  "--metric", "val_loss"] + extra)
        out = capsys.readouterr().out
        assert "verdict: unfair" in out and "bytes_seen" in out, extra
    claim = ptk.compare(budget_cmd(1.0, 100, 1000), budget_cmd(0.8, 100, 1000), "val_loss", budget_metric="steps")
    assert claim["budget_metric"] == "bytes_seen,steps"


def test_a_bad_tolerance_setting_breaks_only_comparing(project, monkeypatch, capsys):
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    for bad in ("two percent", ""):
        monkeypatch.setenv("PTK_BUDGET_TOLERANCE", bad)
        assert ptk.main(["report"]) == 0 and ptk.main(["ledger"]) == 0 and ptk.main(["guard", "list"]) == 0
        assert ptk.main(["verify", claim["id"]]) == 0
    capsys.readouterr()
    monkeypatch.setenv("PTK_BUDGET_TOLERANCE", "two percent")
    assert ptk.main(["compare", "--baseline", cmd(), "--candidate", cmd(), "--metric", "val_loss"]) == 2
    assert "PTK_BUDGET_TOLERANCE" in capsys.readouterr().err


def test_one_passing_verification_does_not_erase_a_failed_one(project):
    claim = ptk.compare(cmd("--tag a"), cmd("--tag a --mode lucky"), "val_loss")
    assert not ptk.verify(claim["id"])["replicated"]
    assert "| failed to replicate |" in ptk.report()
    good = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    assert ptk.verify(good["id"])["replicated"]
    # Forge a later passing record for the fluke, as trying again until it passes would produce.
    records = [json.loads(line) for line in (project / ".ptk" / "ledger.jsonl").read_text().splitlines()]
    passing = dict(next(r for r in records if r["type"] == "verify" and r["claim"] == good["id"]), claim=claim["id"], id="vforged")
    with open(str(project / ".ptk" / "ledger.jsonl"), "a") as handle:
        handle.write(json.dumps(passing) + "\n")
    assert "failed to replicate in 1 of 2 verifications" in ptk.report()


def test_a_ledger_written_by_an_older_ptk_still_reads(project):
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
    path = project / ".ptk" / "ledger.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["type"] == "claim":
            for key in ("tree", "budget_tolerance"):
                record.pop(key, None)
            for row in record["rows"]:
                row.pop("baseline_budgets", None), row.pop("candidate_budgets", None)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert "unverified" in ptk.report()
    check = ptk.verify(claim["id"])
    assert check["replicated"] and not check["code_changed"]
    assert any("could not be checked" in note for note in check["notes"])


def test_the_code_fingerprint_covers_the_whole_tree_and_not_documents(project):
    import shutil
    if not shutil.which("git"):
        pytest.skip("needs git")
    (project / "sub").mkdir()
    (project / "ignored").mkdir()
    (project / ".gitignore").write_text("ignored/\n")
    (project / "sub" / "run.py").write_text("x = 1\n")
    (project / "ignored" / "run.py").write_text("x = 1\n")
    git(project, "init", "-q")
    git(project, "add", "-A")
    git(project, "commit", "-q", "-m", "start")
    top = ptk.tree_fingerprint()
    assert top
    (project / "notes.md").write_text("a note\n")
    git(project, "add", "notes.md")                             # a document, even once tracked, is not code
    assert ptk.tree_fingerprint() == top
    os_chdir = __import__("os").chdir
    os_chdir(str(project / "sub"))
    try:
        inside = ptk.tree_fingerprint()
        (project / "train.py").write_text(FAKE_TRAIN + "\n# edited above the folder\n")
        assert inside and ptk.tree_fingerprint() != inside      # code above the current folder counts
        os_chdir(str(project / "ignored"))
        assert ptk.tree_fingerprint() is None                   # git tracks nothing here: not checked, and said so
    finally:
        os_chdir(str(project))


def test_verify_notices_a_settings_file_edited_after_the_claim(project):
    (project / "settings.json").write_text('{"base": 0.8}')
    (project / "cfg.py").write_text(
        'import json, sys\nseed = int(sys.argv[1])\nbase = json.load(open(sys.argv[2]))["base"] if len(sys.argv) > 2 else 1.0\n'
        'print(json.dumps({"val_loss": base + 0.001 * seed, "steps": 1}))\n')
    run = "%s cfg.py {seed}" % shlex.quote(sys.executable)
    claim = ptk.compare(run, run + " settings.json", "val_loss")
    assert claim["verdict"] == "better" and "settings.json" in claim["files"]
    same = ptk.verify(claim["id"])
    assert same["replicated"] and not same["code_changed"]
    (project / "settings.json").write_text('{"base": 0.7}')         # untracked, not Python: only the command names it
    moved = ptk.verify(claim["id"])
    assert moved["code_changed"] and any("settings.json" in note for note in moved["notes"])
    assert "replicated on changed code" in ptk.report()


# ------------------------------------------------------------ waiting


SLOW = '''
import json, sys, time
time.sleep(0.4)
print(json.dumps({"val_loss": float(sys.argv[2]) + 0.001 * int(sys.argv[1]), "steps": 1}))
'''


def start_slow_compare(project):
    (project / "slow.py").write_text(SLOW)
    slow = lambda base: "%s slow.py {seed} %s" % (shlex.quote(sys.executable), base)
    return subprocess.Popen([sys.executable, str(PTK_PATH), "compare", "--baseline", slow(1.0), "--candidate", slow(0.8),
                             "--metric", "val_loss", "--label", "slow one"], cwd=str(project),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def until_active(timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        running = ptk.read_active()
        if running:
            return running
        time.sleep(0.05)
    raise AssertionError("the comparison never marked itself as running")


def test_wait_blocks_until_the_running_comparison_ends_and_prints_its_result(project):
    import io
    out = io.StringIO()
    assert ptk.wait(max_seconds=1, out=out) == "none" and "nothing is running" in out.getvalue()
    child = start_slow_compare(project)
    try:
        running = until_active()
        assert running["kind"] == "compare" and running["total"] == 10 and running["label"] == "slow one"
        with pytest.raises(ptk.PtkError, match="already running"):       # a second one is refused, not queued
            ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")
        out = io.StringIO()
        assert ptk.wait(max_seconds=0.3, poll=0.05, out=out) == "running"
        assert "still running" in out.getvalue() and "of 10 runs done" in out.getvalue()
        out = io.StringIO()
        assert ptk.wait(max_seconds=60, poll=0.05, out=out) == "finished"
        assert "verdict: better" in out.getvalue() and running["id"] in out.getvalue()
    finally:
        child.wait(timeout=60)
        child.stdout.close(), child.stderr.close()
    assert child.returncode == 0 and ptk.read_active() is None
    assert not (project / ".ptk" / "active.json").exists()
    out = io.StringIO()
    assert ptk.wait(max_seconds=1, out=out) == "none" and "last result recorded" in out.getvalue()
    assert ptk.main(["wait", "--max-seconds", "1"]) == 0


def test_a_comparison_that_was_killed_does_not_block_the_next_one(project):
    import io, os
    child = start_slow_compare(project)
    running = until_active()
    child.kill()
    child.wait(timeout=20)
    child.stdout.close(), child.stderr.close()
    marker = project / ".ptk" / "active.json"
    assert marker.exists() and ptk.read_active()                       # still fresh for a few seconds
    old = time.time() - ptk.ACTIVE_FRESH_S - 5
    os.utime(str(marker), (old, old))                                  # ...and then it is not
    assert ptk.read_active() is None
    out = io.StringIO()
    assert ptk.wait(max_seconds=1, out=out) == "none"
    assert ptk.compare(cmd("--base 1.0"), cmd("--base 0.8"), "val_loss")["verdict"] == "better"
    assert not marker.exists()
    marker.write_text("not json")                                      # a damaged marker is no marker
    assert ptk.read_active() is None
    marker.unlink()
    assert running["id"] not in ptk.report()


def test_wait_says_when_what_it_waited_for_left_no_result(project, monkeypatch):
    import io, os, threading
    monkeypatch.setattr(ptk, "ACTIVE_FRESH_S", 1.0)
    (project / ".ptk").mkdir(exist_ok=True)
    marker = project / ".ptk" / "active.json"
    marker.write_text(json.dumps({"kind": "verify", "id": "vgone", "done": 3, "total": 10, "started": time.time(), "pid": 1}))
    out = io.StringIO()
    assert ptk.wait(max_seconds=30, poll=0.1, out=out) == "finished"   # the marker goes stale; nothing was recorded
    assert "ended without recording a result" in out.getvalue() and "3 of 10" in out.getvalue()
