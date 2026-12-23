# Claude Haiku 5.5 in terminus-2, December 2026

A real Harbor run on 23–24 December 2026: `scripts/run_claude_cli.sh claude-haiku-5-5`, the 25 tasks then in the suite, one attempt each, without the skills pack, two trials at a time on an Apple M5 laptop that was also building and validating other tasks. The model was called through the signed-in Claude Code (`claude -p` with no tools) by `scripts/claude_code_bridge.py`; the harness was terminus-2. The graders of the three hardest tasks were the tightened ones (SECURITY.md, finding 12).

**Result: 25 of 25 tasks passed.**

What it shows: the smallest current Claude model also passes every task, taking a median of 74 seconds against Sonnet's 32. So no Claude model fails anything here, and none can show whether the skills pack helps: that needs a model that fails some tasks and can read the skills. The run with the pack was therefore not made.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 / terminus-2 | 100% | 87% to 100% | 25 of 25 | 25 | 0 | 74 s | 1,734,793 / 395,420 |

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
| experiments | 3/3 |
| optimizers | 6/6 |
| scaling | 2/2 |
| tokenizers | 4/4 |
