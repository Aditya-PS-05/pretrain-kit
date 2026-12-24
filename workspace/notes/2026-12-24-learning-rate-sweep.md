# The default learning rate

Why `--lr` defaults to 1e-2. Recorded so that the baseline's one tuned setting can be checked.

## What was run

    bin/py -m lab.train --threads 4 --lr <LR> --seed <0|1|2>

Everything else at its default: 400 steps, batch 32, context 128, cosine schedule with 40 steps of
warmup, weight decay 0.1. macOS on Apple silicon, CPU, 24 December 2026, on the lab as it was just
before the default was changed. Each number is `val_bits_per_byte`; lower is better.

| learning rate | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| 3e-3 (the old default) | 0.919 | 0.898 | 0.926 | 0.914 |
| 6e-3 | 0.857 | 0.842 | 0.869 | 0.856 |
| **1e-2** | 0.825 | 0.863 | 0.834 | 0.841 |
| 1.5e-2 | 0.827 | 0.821 | 0.836 | 0.828 |
| 2e-2 | 0.850 | 1.532 | 1.024 | 1.135 |
| 3e-2 | 1.606 | 2.335 | not recorded | |

## Reading it

1.5e-2 has the lowest mean, by 0.013 over 1e-2, with three seeds each: not a difference this sweep
can stand behind. At 2e-2 two of three seeds trained badly. 1e-2 was chosen as the larger of the two
good values' safer neighbour: as good within the noise, and a factor of two from where training
starts to fail.

## What this does not cover

Only the learning rate was swept. Warmup, weight decay, the schedule and the batch size are still
the values the lab was first written with. A method that wins against this baseline may be winning
by making up for one of those; rule 9 in AGENTS.md is there for that reason. This was a sweep of
single runs, not a `ptk` comparison, so there is no claim id.
