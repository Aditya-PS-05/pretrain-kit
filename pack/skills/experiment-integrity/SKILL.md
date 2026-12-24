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
| `unfair` | The arms reported different budgets (`steps` unless told otherwise) | Give both the same budget and rerun |
| `invalid` | A run crashed, diverged, or printed no metric | Fix the run; the reason is printed |

**Long comparisons.** If your shell gives up on a long `compare` or `verify` and leaves it running, run `ptk wait`: it blocks until the comparison ends and prints the result, or says `still running` after nine minutes, in which case run it again. Do not start a second comparison meanwhile (it is refused) and do not poll.

If the project has its own wrapper for this tool (a `bin/ptk`), use that and not `scripts/ptk.py` directly: the wrapper carries the project's budget rule.

**The budget check covers only the fields you name.** Equal `steps` says nothing about batch size, context length or how much text a token is: a candidate with twice the batch passes on `steps` while training on twice the data. Name every field that makes up the budget, separated by commas: `--budget-metric steps,tokens_seen`. When two budgets cannot be made exactly equal (a different tokenizer reads a different amount of text per step), allow a small difference with `--budget-tolerance 0.02` and say so in the report. The defaults can be set once for a project with `PTK_BUDGET_METRIC` and `PTK_BUDGET_TOLERANCE`, and `PTK_BUDGET_REQUIRED` names fields that are checked whatever the command line says. If no run reports a budget field, the output says an equal budget was not checked; check it yourself. If only one side reports it, the verdict is `unfair`.

**The metric must mean the same thing in both arms.** A loss per token is not comparable across tokenizers, and a loss on one validation set is not comparable with a loss on another. Compare on a metric that survives the change (bits per byte, accuracy on a fixed set), or do not compare.

## Pin the evaluation

```bash
$PTK guard add eval.py data/val.bin     # before the first comparison
```

After this, `compare` and `verify` refuse to run if those files have changed. If one changed and you were not asked to change it, restore it and say so. Accepting a changed evaluation is a decision for whoever owns the experiment, not a step in it: `guard add --repin <path>` pins the new contents, it is recorded, and `report` marks every earlier claim `old guard`, because results from before and after are not comparable. `guard check` fails when nothing is pinned at all.

Everything is recorded in `.ptk/ledger.jsonl`, including full command lines. Do not put API keys or other secrets in a command; pass them through the environment.

## Confirm before you report

```bash
$PTK verify <claim-id>    # same comparison, on seeds it has never used
$PTK report               # every claim, with its status
```

`verify` exits non-zero if the result does not repeat. Report only claims marked `replicated`. Only a `better` or `worse` claim can be replicated: repeating `no_evidence` shows `no evidence again`, and an `unfair` or `invalid` claim has nothing to repeat. In a git repository `verify` also checks that the code is the code the claim was made on (tracked files and new Python files, anywhere in the repository; documents such as notes do not count). If code was edited since, the status reads `replicated on changed code`, which is not a replication unless the edit cannot touch either arm. A failed verification is not erased by running `verify` again until it passes: the status then reads `failed to replicate in 1 of 2 verifications`. Paste the `report` table into your answer so the reader sees the evidence.

## Rules

- A `no_evidence` result is a result. Report it as "no detectable difference at N seeds", not as a small win.
- Change one thing per comparison. If the candidate differs in two ways, you cannot say which one mattered.
- Do not edit the evaluation to make a number comparable after the fact. Rerun both arms under the same evaluation.
- If you tried several candidates, `verify` the winner. Its original comparison is biased upward by having been selected.
- State the budget with the result: steps, batch size, and seeds used.
- When a run is too expensive for five seeds, say how many you ran and that the conclusion is provisional. Do not present it as established.
