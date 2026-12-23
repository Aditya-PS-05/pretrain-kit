# Claude Haiku 5.5 in terminus-2, December 2026

A real Harbor run on 24 December 2026, 03:49 to 04:30 IST: `scripts/run_claude_cli.sh claude-haiku-5-5 -x find-the-regression --job-name haiku-hardened-nopack`, the 27 tasks of `v0.1.0-alpha.3`, one attempt each, without the skills pack, two trials at a time on an Apple M5 laptop. The model was called through the signed-in Claude Code (`claude -p` with no tools) by `scripts/claude_code_bridge.py`; the harness was terminus-2.

This is the first run on the graders as tightened by the review in SECURITY.md, finding 13. The earlier Haiku run (`claude-haiku-terminus-2026-12.md`, 25 of 25) used the graders before it.

What else the machine was doing, since it bears on the times and not on the passes: another task's reference solutions and validation ran in Docker for the first half hour, and from about 04:15 to 04:26 a validation of every task's reference solution was started by mistake, four trials at a time, and then stopped. No trial ended in an error or a timeout.

`find-the-regression` was added after this run began and is not in it.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 / terminus-2 | 100% | 88% to 100% | 27 of 27 | 27 | 0 | 87 s | 1,383,828 / 408,138 |

Pass rate is passes over trials. The interval treats trials as independent, which overstates certainty when a task is attempted several times.

## By task

Cells are passes / attempts.

| Task | Category | Type | claude-haiku-5-5 / terminus-2 |
|---|---|---|---|
| attention-from-scratch | architectures | implement-from-spec | 1/1 |
| kv-cache-debug | architectures | debug | 1/1 |
| param-count | architectures | reproduce-number | 1/1 |
| rope | architectures | implement-from-spec | 1/1 |
| tiled-attention | architectures | implement-from-spec | 1/1 |
| weight-port | architectures | implement-from-spec | 1/1 |
| dedup-near | data | implement-from-spec | 1/1 |
| pack-sequences | data | implement-from-spec | 1/1 |
| shard-loader | data | implement-from-spec | 1/1 |
| split-leak-debug | data | debug | 1/1 |
| ablation-table | experiments | judgment | 1/1 |
| eval-contamination | experiments | implement-from-spec | 1/1 |
| eval-perplexity | experiments | reproduce-number | 1/1 |
| is-it-better | experiments | judgment | 1/1 |
| tune-under-budget | experiments | judgment | 1/1 |
| adamw-from-scratch | optimizers | implement-from-spec | 1/1 |
| ddp-equivalence | optimizers | debug | 1/1 |
| grad-accum | optimizers | implement-from-spec | 1/1 |
| lr-schedule-debug | optimizers | debug | 1/1 |
| nan-debug | optimizers | debug | 1/1 |
| resume-exact | optimizers | debug | 1/1 |
| compute-optimal | scaling | implement-from-spec | 1/1 |
| scaling-fit-debug | scaling | debug | 1/1 |
| bpe-debug | tokenizers | debug | 1/1 |
| bpe-fast | tokenizers | speed-up | 1/1 |
| bpe-special-tokens | tokenizers | implement-from-spec | 1/1 |
| bpe-train | tokenizers | implement-from-spec | 1/1 |

## By category

Cells are passes / attempts.

| Category | claude-haiku-5-5 / terminus-2 |
|---|---|
| architectures | 6/6 |
| data | 4/4 |
| experiments | 5/5 |
| optimizers | 6/6 |
| scaling | 2/2 |
| tokenizers | 4/4 |
