"""Tests for scripts/scoreboard.py."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/scoreboard.py"
spec = importlib.util.spec_from_file_location("scoreboard", str(SCRIPT))
scoreboard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoreboard)


def trial(directory, name, task, agent, model, reward, skills=None, error=None):
    path = directory / name
    path.mkdir(parents=True)
    (path / "result.json").write_text(json.dumps({
        "trial_name": name,
        "task_name": "pretrain-kit/" + task,
        "task_id": {"path": "tasks/" + task},
        "agent_info": {"name": agent, "model_info": {"name": model} if model else None},
        "config": {"agent": {"skills": skills or []}},
        "agent_result": {"n_input_tokens": 1000, "n_output_tokens": 100},
        "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
        "exception_info": {"exception_type": error} if error else None,
        "agent_execution": {"started_at": "2026-12-21T10:00:00.000000Z", "finished_at": "2026-12-21T10:01:30.500000Z"},
    }))


def test_wilson_known_values():
    low, high = scoreboard.wilson(5, 10)
    assert abs(low - 0.2366) < 5e-4 and abs(high - 0.7634) < 5e-4
    low, high = scoreboard.wilson(0, 10)
    assert low == 0.0 and abs(high - 0.2775) < 5e-4
    assert scoreboard.wilson(0, 0) == (0.0, 1.0)


def job_summary(job):
    job.mkdir(parents=True, exist_ok=True)
    (job / "result.json").write_text(json.dumps({"n_total_trials": 1, "stats": {}}))


def test_summary_groups_by_model_harness_and_pack(tmp_path):
    job = tmp_path / "job"
    job_summary(job)
    trial(job, "a1", "bpe-train", "opencode", "m1", 1.0)
    trial(job, "a2", "bpe-train", "opencode", "m1", 0.0)
    trial(job, "a3", "rope", "opencode", "m1", 0.0)
    trial(job, "b1", "bpe-train", "opencode", "m1", 1.0, skills=["pack/skills"])
    trial(job, "c1", "bpe-train", "pi", "m2", None, error="AgentTimeoutError")
    trial(job, "o1", "bpe-train", "oracle", None, 1.0)  # reference runs are not scored
    (job / "junk").mkdir()
    (job / "junk" / "result.json").write_text("{not json")

    summary = scoreboard.summarise(scoreboard.load_trials([str(tmp_path)]))
    assert set(summary) == {"m1 / opencode", "m1 / opencode + pack", "m2 / pi"}
    plain = summary["m1 / opencode"]
    assert (plain["trials"], plain["passes"], plain["tasks"], plain["tasks_passed_any"]) == (3, 1, 2, 1)
    assert plain["by_task"] == {"bpe-train": [1, 2], "rope": [0, 1]}
    assert plain["median_seconds"] == 90.5 and plain["tokens_in"] == 3000
    assert summary["m2 / pi"]["errors"] == 1 and summary["m2 / pi"]["passes"] == 0

    text = scoreboard.render(summary)
    assert "| m1 / opencode + pack | 100% |" in text
    assert "| bpe-train | tokenizers | implement-from-spec |" in text


def test_empty_directory(tmp_path):
    assert scoreboard.render(scoreboard.summarise(scoreboard.load_trials([str(tmp_path)]))) == "No trials found."


def test_only_results_harbor_wrote_are_counted(tmp_path):
    job = tmp_path / "jobs" / "run1"
    job_summary(job)
    trial(job, "t1", "bpe-train", "opencode", "m1", 0.0)
    # An agent can write into its trial's agent/ folder, which is a live mount of this directory.
    planted = job / "t1" / "agent"
    trial(planted, "fake1", "bpe-train", "opencode", "m1", 1.0)
    trial(planted / "deeper", "fake2", "rope", "opencode", "m1", 1.0)
    job_summary(planted / "fakejob")
    trial(planted / "fakejob", "fake3", "rope", "opencode", "m1", 1.0)
    # A trial whose name does not match its directory, and one reached through a link.
    trial(job, "t2", "rope", "opencode", "m1", 1.0)
    (job / "t2" / "result.json").write_text((job / "t2" / "result.json").read_text().replace('"t2"', '"other"'))
    (job / "t3").symlink_to(job / "t1", target_is_directory=True)
    for root in (tmp_path / "jobs", job):  # a folder of jobs, or one job
        summary = scoreboard.summarise(scoreboard.load_trials([str(root)]))
        assert list(summary) == ["m1 / opencode"]
        assert (summary["m1 / opencode"]["trials"], summary["m1 / opencode"]["passes"]) == (1, 0)


def test_a_planted_job_summary_deep_inside_is_ignored(tmp_path):
    root = tmp_path / "jobs"
    job_summary(root / "run1")
    trial(root / "run1", "t1", "bpe-train", "pi", "m2", 0.0)
    fake_root = root / "run1" / "t1" / "agent" / "x"
    job_summary(fake_root)
    trial(fake_root, "f1", "bpe-train", "pi", "m2", 1.0)
    summary = scoreboard.summarise(scoreboard.load_trials([str(root)]))
    assert summary["m2 / pi"]["passes"] == 0


def test_sign_test_known_values():
    assert scoreboard.sign_test(5, 0) == 2 / 32.0
    assert scoreboard.sign_test(0, 0) == 1.0
    assert scoreboard.sign_test(3, 3) == 1.0
    assert abs(scoreboard.sign_test(9, 1) - 2 * 11 / 1024.0) < 1e-12


def test_pack_effect_pairs_tasks(tmp_path):
    job = tmp_path / "job"
    job_summary(job)
    outcomes = {  # task: (without pack, with pack)
        "a": ([0.0, 0.0], [1.0, 1.0]), "b": ([0.0], [1.0]), "c": ([1.0], [1.0]), "d": ([1.0, 1.0], [1.0, 0.0]),
        "only-without": ([1.0], None),
    }
    n = 0
    for task, (off, on) in outcomes.items():
        for reward in off:
            n += 1
            trial(job, "t%d" % n, task, "pi", "m1", reward)
        for reward in on or []:
            n += 1
            trial(job, "t%d" % n, task, "pi", "m1", reward, skills=["pack/skills"])
    effects = scoreboard.pack_effect(scoreboard.load_trials([str(job)]))
    e = effects["m1 / pi"]
    assert (e["tasks"], e["improved"], e["worse"], e["same"]) == (4, 2, 1, 1)
    assert abs(e["mean_change"] - (1 + 1 + 0 - 0.5) / 4) < 1e-12
    assert e["sign_test_p"] == 1.0
    text = scoreboard.render(scoreboard.summarise(scoreboard.load_trials([str(job)])), effects)
    assert "| m1 / pi | 4 | +38 points | 2 | 1 | 1 | 1 |" in text
