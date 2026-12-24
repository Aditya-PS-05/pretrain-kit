# Working in this lab

This folder is a small language-model pretraining project. You are here to do
research in it: try a change to how the model is built, fed or trained, and find
out whether it really helps. The person you work with decides what to try; you
do the work and report what happened, including when the answer is no.

## The layout

- `lab/train.py`: one training run. `bin/py -m lab.train --help` lists every setting.
- `lab/model.py`: the transformer. `lab/tokenizer.py`: bytes or BPE. `lab/data.py`: the corpus and its split.
- `lab/evaluate.py`: how a model is scored. **Do not change it.**
- `bin/py`: Python with the lab's packages. `bin/ptk`: records runs and compares them.
- `configs/`: settings files for `--config`. `data/`: downloaded corpora, if the person fetched any.
  A config is the baseline for its own corpus: compare a method against the same config, and
  never a run on one corpus against a run on another (`eval_set` differs, and `bin/ptk` refuses).
- `notes/`: one file per experiment, written by you.
- `.agents/skills/`: longer guides. Open the one that fits before you start that kind of work:
  `experiment-integrity` before any comparison, `training-loop-debugging` when a run diverges or
  will not resume, `tokenizer-engineering`, `data-pipeline-checks`, `architecture-porting`, `scaling-laws`.

A run with the default settings takes about a quarter of a minute on a laptop CPU (minutes with
`configs/stories-laptop.json`) and ends with one line of JSON on standard output. The fields that matter:

- `val_bits_per_byte`: **the number to compare methods on.** Lower is better, and it means the
  same thing whatever the tokenizer. (`val_loss` is per token: never compare it across tokenizers.)
- `bytes_seen`: how much training text the run read. **This is the budget.**
- `train_loss` against `val_loss`: the generalisation gap, both measured on the finished model.
- `eval_set`: a hash of the validation text. Two runs are comparable only if it is the same.

## The rules of evidence

These are what make a result worth believing. Follow them even when not asked.

1. **Baseline first.** Before changing anything, run `bin/py -m lab.train` and note its `val_bits_per_byte`.
   The baseline is the full run: the default settings, or a whole config file. A shortened run
   (`--steps 20`) is for checking that code still works. Never compare at a shortened length:
   a model that has barely trained tells you nothing about the method.
2. **One change at a time, behind a setting.** Add a flag whose default keeps the old behaviour,
   so the baseline can still be run from the same code. Check it: the default must still give the
   baseline's number to the last digit.
3. **Never conclude from one seed.** Two runs of the same code differ by seed. Compare with

       bin/ptk compare --baseline "bin/py -m lab.train --seed {seed}" \
                       --candidate "bin/py -m lab.train --seed {seed} --your-flag" \
                       --metric val_bits_per_byte --label "what you changed"

   It runs both over the same seeds, pairs them, and says whether the difference is
   more than seed noise. Report its verdict as it stands.
   **Look at the seeds of a loss too.** If the candidate matches the baseline on some seeds and is far
   worse on others, it is unstable at these settings, not shown to be worse: say that, and say what
   you did not check.
4. **A win must replicate.** `bin/ptk verify <claim id>` repeats the comparison on fresh seeds.
   Only then say the method is better. Do not edit code between the claim and its verification:
   `ptk` notices, and marks the result `replicated on changed code`. Writing the note in between
   is fine: documents do not count as code.
5. **Same budget on both sides.** `bin/ptk` refuses a comparison whose two sides read different
   amounts of training text (`bytes_seen`, within 2%) or were scored on different text (`eval_set`).
   No option turns that off. Always use `bin/ptk`, never the `ptk.py` inside the skill folder:
   only `bin/ptk` applies this lab's rule. So a bigger batch or a longer context needs
   fewer steps, and a tokenizer that packs more text into a token needs fewer still: set `--steps`
   on the candidate until `bytes_seen` matches. A method that wins by reading more has not won.
   `bytes_seen` is not the whole budget: a bigger model at equal text costs more compute. Say so
   when that is what you changed, and report `parameters` and `train_seconds` for both sides.
6. **The evaluation, the data and the tokenizer code are fixed.** `bin/ptk guard check` fails if
   `lab/evaluate.py`, `lab/data.py` or `lab/tokenizer.py` changed. If you believe one of them is
   wrong, or your idea needs a change there, stop and say so: that is the person's decision, and
   you must not pin a changed file yourself. To try a new tokenizer or data method, add it in a
   new file and select it with a flag.
7. **Hold everything else still.** The same `--config`, `--data`, `--threads`, `--documents`,
   `--train-bytes`, `--eval-bytes`, `--amp` and device on both sides, unless that setting is the one
   thing being tested. Do not compare runs whose `eval_set` differs. Do not edit a config file
   between a claim and its verification: `ptk` notices that too.
8. **The test split is for the end.** `--test` scores it. Use it once, for the result you report,
   never to choose between methods.
9. **Tuning is not a method.** If the idea is a new setting of an existing knob (learning rate,
   warmup, weight decay), say that plainly. When a new method needs its own setting tuned, give the
   baseline the same number of tries, or the comparison is against a weaker opponent.
10. **Write it down.** For each experiment add `notes/<date>-<name>.md`: the idea, exactly what
    changed, the commands, the claim id, the numbers, and what you conclude. A result that did
    not work is a result; record it the same way.

## When a comparison takes longer than your shell allows

On real text a comparison takes many minutes, and your shell may give up on the command and
leave it running in the background. Then:

- Run `bin/ptk wait`. It blocks until the comparison ends and prints the result. If it says
  `still running`, run `bin/ptk wait` again. That is the whole procedure.
- Do not start the comparison again: `bin/ptk` refuses a second one while the first runs.
- Do not poll by reading files or re-running checks while you wait. There is nothing to do until
  the verdict arrives.

## Before you say you are done

- `bin/py -m lab.train --steps 20` still runs.
- `bin/ptk guard check` passes.
- `bin/ptk report` shows the claims you are relying on and whether they replicated.
- The note for the experiment exists and says what was not tried.

## What you can and cannot run

You may read and edit the lab's files with your file tools, except the guarded three
(`lab/evaluate.py`, `lab/data.py`, `lab/tokenizer.py`), `bin/`, `.ptk/`, `.agents/`,
`requirements.txt`, `opencode.jsonc` and this file. You may run `bin/py -m lab.<module>`,
`bin/ptk compare|verify|wait|report|ledger|guard check|guard list|--version`, and
`git status|diff|log|add|commit`.

To read or search files, use your file tools: they have no limits inside the lab. The shell readers
`ls`, `cat`, `head`, `tail`, `grep` and `wc` are allowed for the lab's files and for piping a tool's
output (`... 2>&1 | tail -1`), with paths relative to the lab's top folder: `ls lab`, never
`ls /lab/lab` or any other full path, even when the lab's folder is `/lab`. They are refused when a
path is absolute, starts with `~` or `..`, or is given to an option, and also, as a side effect, when
a search pattern contains ` /` or ` ~`.

Other commands may be refused. Do not try to get round a refusal: say what you needed and why.
