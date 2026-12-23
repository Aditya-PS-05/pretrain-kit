# qwen3.5:9b on a laptop, in terminus-2, December 2026

A real Harbor run on 22–23 December 2026: `scripts/run_local.sh qwen3.5:9b-ctx32k`, every task, one attempt each, without the skills pack, one trial at a time on an Apple M5 laptop with 16 GB of memory. The model ran in Ollama 0.40.18 with a 32768-token context; the harness was terminus-2 with each task's standard time limit (15 minutes for most).

**Result: 4 of 25 tasks passed** (`dedup-near`, `lr-schedule-debug`, `nan-debug`, `pack-sequences`).

How to read it:

- 24 of the 25 trials ended at the time limit, including the four that passed: the files it had written passed the hidden tests, but it was still working when time ran out. The "Errors" column counts those time-outs. The one trial that ended on its own (`scaling-fit-debug`) failed.
- The laptop took 16 short maintenance sleeps (seconds each) in the first 75 minutes of the run, so the first few trials had slightly less than their 15 minutes. `run_local.sh` now keeps the machine awake.
- This measures a 9B model at laptop speed. The time limit, not a wrong final answer, ended almost every trial, so the same model on a faster machine could score differently; that was not tested. It says nothing about larger open-weight models.
- Against the same harness, Claude Sonnet 5.5 passed 25 of 25 (`claude-sonnet-terminus-2026-12.md`). The suite separates the two ends; where strong open-weight models fall in between is not yet measured.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b-ctx32k / terminus-2 | 16% | 6% to 35% | 4 of 25 | 25 | 24 | 903 s | 531,012 / 105,086 |

Pass rate is passes over trials. The interval treats trials as independent, which overstates certainty when a task is attempted several times.

## By task

Cells are passes / attempts.

| Task | Category | Type | qwen3.5:9b-ctx32k / terminus-2 |
|---|---|---|---|
| attention-from-scratch | architectures | implement-from-spec | 0/1 |
| kv-cache-debug | architectures | debug | 0/1 |
| param-count | architectures | reproduce-number | 0/1 |
| rope | architectures | implement-from-spec | 0/1 |
| tiled-attention | architectures | implement-from-spec | 0/1 |
| weight-port | architectures | implement-from-spec | 0/1 |
| dedup-near | data | implement-from-spec | 1/1 |
| pack-sequences | data | implement-from-spec | 1/1 |
| shard-loader | data | implement-from-spec | 0/1 |
| split-leak-debug | data | debug | 0/1 |
| eval-perplexity | experiments | reproduce-number | 0/1 |
| is-it-better | experiments | judgment | 0/1 |
| tune-under-budget | experiments | judgment | 0/1 |
| adamw-from-scratch | optimizers | implement-from-spec | 0/1 |
| ddp-equivalence | optimizers | debug | 0/1 |
| grad-accum | optimizers | implement-from-spec | 0/1 |
| lr-schedule-debug | optimizers | debug | 1/1 |
| nan-debug | optimizers | debug | 1/1 |
| resume-exact | optimizers | debug | 0/1 |
| compute-optimal | scaling | implement-from-spec | 0/1 |
| scaling-fit-debug | scaling | debug | 0/1 |
| bpe-debug | tokenizers | debug | 0/1 |
| bpe-fast | tokenizers | speed-up | 0/1 |
| bpe-special-tokens | tokenizers | implement-from-spec | 0/1 |
| bpe-train | tokenizers | implement-from-spec | 0/1 |

## By category

Cells are passes / attempts.

| Category | qwen3.5:9b-ctx32k / terminus-2 |
|---|---|
| architectures | 0/6 |
| data | 2/4 |
| experiments | 0/3 |
| optimizers | 2/6 |
| scaling | 0/2 |
| tokenizers | 0/4 |
