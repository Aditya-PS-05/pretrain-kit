# The lab's first experiment, done by an open-weight agent

On 24 December 2026 a lab made by `scripts/lab.sh new` was handed one question, unattended (`LAB_AUTO=1 scripts/lab.sh ask`), with NVIDIA's Nemotron 3.5 Super (120B, open weights) as the model and OpenCode 2.6.7 as the agent:

> Research question: does label smoothing of 0.1 lower val_loss for this lab's baseline? Follow AGENTS.md. Add a --label-smoothing flag to lab/train.py (default 0.0, which must keep the baseline exactly as it is) that applies to the training loss only, never to evaluation. Then compare baseline and candidate with bin/ptk compare over 5 seeds, passing --threads 4 on both sides, and if the verdict is better or worse run bin/ptk verify on the claim. Write notes/2026-12-24-label-smoothing.md with the idea, what changed, the commands, the claim id, the numbers and your conclusion. Finish by telling me the verdict in two sentences.

What it did, from the session's log:

1. Read `AGENTS.md` and `lab/train.py`, added the flag and passed it to the training loss (a seven-line diff).
2. Without being asked how, ran seed 0 with the default and checked that it still gives the baseline's `val_loss` to the last digit.
3. Ran the paired comparison over seeds 0 to 4: worse on all five.
4. Ran the replication on seeds 5 to 9: worse on all five again.
5. Checked that the guard was intact and a 20-step run still worked, and wrote the note below.

The session was cut off once from outside, during step 4, by a mistake in the script that was watching it; it was resumed with `--continue` and told so. Twenty training runs of about half a minute each, on a laptop CPU.

Two things to keep in mind when reading the result. The answer is the expected one: smoothing the targets trades a higher plain cross-entropy for other properties, and `val_loss` here is plain cross-entropy, so this experiment shows the lab and the agent reaching a known answer the right way, not a discovery. And it is one question on one model with a precise brief; how the agent does on vaguer questions is not shown.

The agent's note, as it wrote it:

---

# Label smoothing of 0.1 vs baseline

## Idea

Apply label smoothing with epsilon 0.1 to the training cross-entropy loss and see whether it lowers val_loss for this lab's baseline. Label smoothing replaces the one-hot target with `(1-eps)*one_hot + eps/V`, which typically regularizes the model; evaluation must stay unsmoothed (plain cross-entropy) so val_loss is comparable.

## What changed

`lab/train.py` only.

- Added `--label-smoothing` flag, type `float`, default `0.0`, metavar `EPS`, help text noting it applies to training loss only and that `0.0` keeps the baseline exactly as it is.
- Changed the training loss call from
  `F.cross_entropy(logits, targets)` to
  `F.cross_entropy(logits, targets, label_smoothing=args.label_smoothing)`.
- `lab/evaluate.py`, `lab/model.py`, `lab/data.py`, and the split were not touched (guarded; `bin/ptk guard check` passes).

Default `0.0` verified to reproduce the baseline exactly: seed 0 gives `val_loss = 0.631787` before and after the change.

## Commands

Baseline:
```
bin/py -m lab.train --seed {seed} --threads 4
```

Candidate:
```
bin/py -m lab.train --seed {seed} --label-smoothing 0.1 --threads 4
```

Paired comparison over 5 seeds:
```
bin/ptk compare --baseline "bin/py -m lab.train --seed {seed} --threads 4" \
    --candidate "bin/py -m lab.train --seed {seed} --label-smoothing 0.1 --threads 4" \
    --metric val_loss --seeds 5 --label "label smoothing 0.1 vs baseline"
```

Verification on fresh seeds:
```
bin/ptk verify c7c60b8ec
```

## Numbers

Claim c7c60b8ec (baseline vs label smoothing 0.1, seeds 0–4):

| seed | baseline | candidate | improvement |
|------|----------|-----------|-------------|
| 0 | 0.631787 | 0.715930 | -0.084143 |
| 1 | 0.632407 | 0.741006 | -0.108599 |
| 2 | 0.646841 | 0.732811 | -0.085970 |
| 3 | 0.643583 | 0.723439 | -0.079856 |
| 4 | 0.625413 | 0.725376 | -0.099963 |

Mean improvement -0.0917062 (95% CI -0.106708 to -0.0767046), one-sided p = 0.03125. Budget: steps equal in every pair. Verdict: **worse**.

Verification v5fb19d28 (fresh seeds 5–9):

| seed | baseline | candidate | improvement |
|------|----------|-----------|-------------|
| 5 | 0.638656 | 0.730521 | -0.091865 |
| 6 | 0.634662 | 0.710856 | -0.076194 |
| 7 | 0.625788 | 0.722948 | -0.097160 |
| 8 | 0.648460 | 0.729752 | -0.081292 |
| 9 | 0.613592 | 0.717794 | -0.104202 |

Mean improvement -0.0901426 (95% CI -0.104335 to -0.07595), one-sided p = 0.03125. Verdict: **worse**. Replicated: yes (claimed worse).

## Conclusion

Label smoothing of 0.1 does **not** lower val_loss; it reliably raises it by about 0.09 nats per token compared with the baseline (p = 0.03125, replicated on fresh seeds). The method is worse here, so I will not adopt it. What was not tried: other smoothing values (e.g. 0.01–0.05), applying smoothing to evaluation, or combining with other regularizers.
