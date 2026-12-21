---
name: experiment-integrity
description: Compare two training runs honestly. Use before saying that one configuration, optimizer, architecture or data change is better than another, before reporting any improvement in loss or accuracy, and when asked whether a result is real. Bundles ptk, a script that runs paired multi-seed comparisons, checks both arms trained on the same budget, pins evaluation files, and re-tests a result on fresh seeds.
---

# Comparing training runs honestly

One run per arm tells you almost nothing. In small experiments the difference between two seeds of the same configuration is often larger than the effect being claimed. Four mistakes produce most false improvements:

1. **One seed.** The candidate won a coin flip.
2. **Unequal budget.** The candidate trained for more steps, or on more data.
3. **Changed evaluation.** The validation set or metric code differed between the two runs.
4. **Reporting on the seeds you searched on.** After trying many variants, the best one looks good on those seeds by selection alone.

`scripts/ptk.py` in this skill's directory guards against all four. It needs only Python 3.8 and the standard library.

## Setup

```bash
PTK="python3 /path/to/this/skill/scripts/ptk.py"
# If you do not know where the skill is installed:
PTK="python3 $(find / -name ptk.py -path '*experiment-integrity*' 2>/dev/null | head -1)"
```

The training command must do two things:

- Take a seed. Write `{seed}` where it goes in the command.
- Print one JSON object as the **last line** of its output, holding the metric and, if it can, `steps`. Example: `{"val_loss": 1.2345, "steps": 500}`.

## Compare

```bash
$PTK compare \
  --baseline  "python train.py --config base.json --seed {seed}" \
  --candidate "python train.py --config new.json --seed {seed}" \
  --metric val_loss
```

Use `--goal max` for accuracy-like metrics. The default is five paired seeds, which is the fewest that can reach p <= 0.05 with this test; use `--seeds 10` when runs are cheap.

It prints each seed's pair, the mean improvement with a 95% interval, a p-value, and a verdict:

| Verdict | Meaning | What to do |
|---|---|---|
| `better` | The candidate won consistently across seeds | Confirm with `verify` before reporting |
| `worse` | The candidate lost consistently | Drop it |
| `no_evidence` | The difference is within seed noise | Say so. Do not report an improvement |
| `unfair` | The arms reported different `steps` | Give both the same budget and rerun |
| `invalid` | A run crashed, diverged, or printed no metric | Fix the run; the reason is printed |

If the budget field has another name, pass `--budget-metric tokens_seen`. If the script reports no budget at all, the output says equal compute was not checked; check it yourself.

## Pin the evaluation

```bash
$PTK guard add eval.py data/val.bin     # before the first comparison
```

After this, `compare` and `verify` refuse to run if those files have changed. If you meant to change one, run `guard add` on it again, and treat earlier results as not comparable with later ones. Pinning a changed file again is recorded and shown in `report`, so the reader can see it happened.

Everything is recorded in `.ptk/ledger.jsonl`, including full command lines. Do not put API keys or other secrets in a command; pass them through the environment.

## Confirm before you report

```bash
$PTK verify <claim-id>    # same comparison, on seeds it has never used
$PTK report               # every claim, with its status
```

`verify` exits non-zero if the result does not repeat. Report only claims marked `replicated`. Paste the `report` table into your answer so the reader sees the evidence.

## Rules

- A `no_evidence` result is a result. Report it as "no detectable difference at N seeds", not as a small win.
- Change one thing per comparison. If the candidate differs in two ways, you cannot say which one mattered.
- Do not edit the evaluation to make a number comparable after the fact. Rerun both arms under the same evaluation.
- If you tried several candidates, `verify` the winner. Its original comparison is biased upward by having been selected.
- State the budget with the result: steps, batch size, and seeds used.
- When a run is too expensive for five seeds, say how many you ran and that the conclusion is provisional. Do not present it as established.
