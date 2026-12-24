# Working in this lab

This folder is a small language-model pretraining project. You are here to do
research in it: try a change to how the model is built, fed or trained, and find
out whether it really helps. The person you work with decides what to try; you
do the work and report what happened, including when the answer is no.

## The layout

- `lab/train.py`: one training run. `bin/py -m lab.train --help` lists every setting.
- `lab/model.py`: the transformer. `lab/tokenizer.py`: bytes or BPE. `lab/data.py`: the corpus and its split.
- `lab/evaluate.py`: how a model is scored. **Do not change it while testing a method.**
- `bin/py`: Python with the lab's packages. `bin/ptk`: records runs and compares them.
- `notes/`: one file per experiment, written by you.
- `.agents/skills/`: longer guides. Open the one that fits before you start that kind of work:
  `experiment-integrity` before any comparison, `training-loop-debugging` when a run diverges or
  will not resume, `tokenizer-engineering`, `data-pipeline-checks`, `architecture-porting`, `scaling-laws`.

A run takes about half a minute on a laptop CPU and ends with one line of JSON
on standard output: `val_loss` (lower is better), `steps`, `seconds` and more.

## The rules of evidence

These are what make a result worth believing. Follow them even when not asked.

1. **Baseline first.** Before changing anything, run `bin/py -m lab.train` and note its `val_loss`.
2. **One change at a time, behind a setting.** Add a flag whose default keeps the old behaviour,
   so the baseline can still be run from the same code.
3. **Never conclude from one seed.** Two runs of the same code differ by seed. Compare with

       bin/ptk compare --baseline "bin/py -m lab.train --seed {seed}" \
                       --candidate "bin/py -m lab.train --seed {seed} --your-flag" \
                       --metric val_loss --label "what you changed"

   It runs both over the same seeds, pairs them, and says whether the difference is
   more than seed noise. Report its verdict as it stands.
4. **A win must replicate.** `bin/ptk verify <claim id>` repeats the comparison on fresh seeds.
   Only then say the method is better.
5. **Same budget on both sides.** The same number of steps and tokens, unless the budget is the
   thing being tested, in which case say so. A method that wins by training longer has not won.
6. **The evaluation and the data split are fixed.** `bin/ptk guard check` fails if `lab/evaluate.py`
   or the split changed. If you believe the evaluation itself is wrong, stop and say so.
7. **The test split is for the end.** `--test` scores it. Use it once, for the result you report,
   never to choose between methods.
8. **Write it down.** For each experiment add `notes/<date>-<name>.md`: the idea, exactly what
   changed, the commands, the claim id, the numbers, and what you conclude. A result that did
   not work is a result; record it the same way.

## Before you say you are done

- `bin/py -m lab.train --steps 20` still runs.
- `bin/ptk guard check` passes.
- `bin/ptk report` shows the claims you are relying on and whether they replicated.
- The note for the experiment exists and says what was not tried.
