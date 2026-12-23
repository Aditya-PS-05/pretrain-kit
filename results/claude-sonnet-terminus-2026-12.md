# Claude Sonnet 5.5 in terminus-2, December 2026

Real Harbor runs on 22 December 2026 with `scripts/run_claude_cli.sh claude-sonnet-5-5`: every task, one attempt each, without the skills pack, on an Apple M5 laptop. The first 22 tasks ran in one job, two trials at a time; the three hardest tasks (`ddp-equivalence`, `resume-exact`, `tiled-attention`) were added later that day and ran one at a time. The model was called through the signed-in Claude Code (`claude -p` with no tools) by `scripts/claude_code_bridge.py`; the agent harness was terminus-2, in each task's sealed container with the standard network policy. Unlike `claude-blind-2026-12.md`, this is comparable with other Harbor runs.

The graders of the three hardest tasks were tightened on 23 December after a red-team pass (SECURITY.md, finding 12). The three solutions from this run were graded again with the new tests and still pass.

Token counts are what Claude Code reported per call, and include its cached input.

What it shows: a frontier model passes all 25 tasks in one attempt. The first 22 took a median of 29 seconds each; those three took 4 min 24 s (`tiled-attention`), 5 min 30 s (`resume-exact`) and 6 min 45 s (`ddp-equivalence`) of wall time including grading. The suite is a floor a capable agent should clear, and its hardest tasks are harder but not beyond a frontier model.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| claude-sonnet-5-5 / terminus-2 | 100% | 87% to 100% | 25 of 25 | 25 | 0 | 32 s | 709,344 / 97,643 |

Pass rate is passes over trials. The interval treats trials as independent, which overstates certainty when a task is attempted several times.

## By task

Cells are passes / attempts.

| Task | Category | Type | claude-sonnet-5-5 / terminus-2 |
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

| Category | claude-sonnet-5-5 / terminus-2 |
|---|---|
| architectures | 6/6 |
| data | 4/4 |
| experiments | 3/3 |
| optimizers | 6/6 |
| scaling | 2/2 |
| tokenizers | 4/4 |
