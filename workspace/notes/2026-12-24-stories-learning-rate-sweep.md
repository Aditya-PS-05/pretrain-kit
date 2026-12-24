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

## Reading it

Each doubling helped by far more than the spread between seeds, and 8e-3 is the largest value
tried, so **the best learning rate may be higher still**: this sweep found the edge of its own
range, not an optimum. Until higher values are recorded here, treat a method that beats this
baseline by acting like a larger learning rate as unproven (AGENTS.md, rule 9).

## What this does not cover

Warmup, weight decay, the schedule, the batch size and the model's shape were not swept. At 400
steps the same model reaches only about 2.4 to 2.6 bits per byte, so the result depends strongly
on the length of the run: a method that only speeds up early training will look good here. These
were single runs, not `ptk` comparisons, so there is no claim id.
