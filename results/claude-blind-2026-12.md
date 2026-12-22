# Reference run: Claude Code agents, blind, December 2026

On 21–22 December 2026, fresh Claude Code agents (model `claude-opus-5-5`) each solved one task from its `instruction.md`, its starter files and a note of what the environment has installed. They could run code in the task's base image with no network. Their answers were then graded with the hidden tests by `scripts/try_solution.py`, exactly as Harbor grades an agent.

**Result: 20 of 20 tasks passed, one attempt each.** No agent declined a task.

| Task | Hidden tests passed |
|---|---|
| bpe-train | 6/6 |
| bpe-debug | 11/11 |
| bpe-special-tokens | 20/20 |
| bpe-fast | 7/7 |
| dedup-near | 8/8 |
| pack-sequences | 10/10 |
| split-leak-debug | 11/11 |
| shard-loader | 11/11 |
| attention-from-scratch | 10/10 |
| rope | 16/16 |
| param-count | 7/7 |
| kv-cache-debug | 7/7 |
| weight-port | 8/8 |
| adamw-from-scratch | 9/9 |
| lr-schedule-debug | 7/7 |
| grad-accum | 5/5 |
| nan-debug | 8/8 |
| eval-perplexity | 5/5 |
| is-it-better | 5/5 |
| tune-under-budget | 3/3 |

How this differs from a Harbor run, so do not put it in the same table as one:

- The agents worked on the host, not in a sealed container. They were told not to read the tests or reference solutions, but nothing enforced it.
- There was no time limit, and no trajectory was recorded. Each agent took under about two minutes of wall time.
- The run's purpose was to check that each instruction is a complete specification. The agents reported every ambiguity they met; none changed what the hidden tests expect, so no instruction was changed.

What it shows: every task is solvable from its instruction alone, and a frontier model solves all of them. That makes the suite a ceiling reference for open-weight models, not a hard benchmark for frontier ones.

## Added on 22 December 2026: the scaling tasks

The two scaling tasks were solved the same way, one attempt each, after the run above. Each agent worked in a folder holding only the instruction and starter files.

| Task | Hidden tests passed |
|---|---|
| compute-optimal | 12/12 |
| scaling-fit-debug | 10/10 |

Unlike the run above, each agent flagged one sentence that could mislead, so both instructions now say what the tests already did. In `compute-optimal`, "moving `N` either way raises the loss" now says the comparison uses the reducible part, because at very large budgets `E` swamps the change in double precision. In `scaling-fit-debug`, the instruction now says that "fitted back to the law" holds only when the true `E` is one of the grid's candidates. Neither change alters what the tests expect.
