# The learning rate in configs/stories-laptop.json

Why that config says `"lr": 0.008`. Recorded so that the real-text baseline's one tuned setting can be checked.

## What was run

    bin/py -m lab.train --threads 4 --data data/tinystories-valid.txt --d-model 128 --n-layer 4 \
        --context 256 --steps 800 --warmup 80 --lr <LR> --seed <0|1|2>

The rest at the lab's defaults (batch 32, cosine schedule, weight decay 0.1, byte tokenizer): the
settings of the config, with the learning rate varied. An 857,000-parameter model; 800 steps read
6.6 MB of the 17 MB training split. macOS on Apple silicon, CPU, 24 December 2026. Each number is
`val_bits_per_byte` on the first megabyte of the validation split; lower is better.

| learning rate | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| 2e-3 | 2.033 | 2.017 | 2.035 | 2.028 |
| 4e-3 | 1.776 | 1.734 | 1.757 | 1.756 |
| **8e-3** | 1.675 | 1.677 | 1.676 | 1.676 |
| 1.2e-2 | 1.673 | 1.750 | 1.684 | 1.702 |

## Reading it

Up to 8e-3 each doubling helped by far more than the spread between seeds. At 1.2e-2 the mean is
worse and the seeds no longer agree (a spread of 0.08, against 0.002 at 8e-3), which is what the
edge of stable training looks like. 8e-3 is the best value tried and has a worse value on both
sides. The grid is coarse: nothing between 8e-3 and 1.2e-2 was run, and 1.6e-2 and above were not
run at all.

The same sweep at 400 steps (`--steps 400 --warmup 40`) agrees on the choice and shows how much
the length of the run matters:

| learning rate | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| 4e-3 | 2.596 | 2.539 | 2.577 | 2.571 |
| 8e-3 | 2.426 | 2.470 | 2.410 | 2.435 |
| 1.2e-2 | 3.262 | 3.100 | 2.706 | 3.023 |

## What this does not cover

Warmup, weight decay, the schedule, the batch size and the model's shape were not swept. The
model is still improving fast at 800 steps (2.44 bits per byte at 400 steps, 1.68 at 800), so a
method that only speeds up early training will look good here: check a win at a longer run too. These
were single runs, not `ptk` comparisons, so there is no claim id.
