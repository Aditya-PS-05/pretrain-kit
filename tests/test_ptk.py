"""Tests for pack/skills/experiment-integrity/scripts/ptk.py.

Run with:  uv run --no-project --with pytest pytest tests/ -q
"""

import importlib.util
import json
import math
import shlex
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
    claim = ptk.compare(cmd("--base 1.0"), cmd("--base 0.5 --steps 200"), "val_loss", budget_metric=None)
    assert claim["verdict"] == "better"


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
    assert record["metrics"] == {"val_loss": 2.0}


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
    ptk.guard_add(["eval.py"])  # an intended change is re-pinned explicitly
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
    ptk.guard_add(["eval.py"])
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
    ptk.guard_add(["eval.py"])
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
