# A lab for pretraining research

A small language-model pretraining project, made to be changed: by you, and by
a coding agent running on an open-weight model. The point is to try a new way
of building, feeding or training the model and find out honestly whether it helps.

    bin/py -m lab.train                 # the baseline: about half a minute on a laptop CPU
    bin/py -m lab.train --help          # every setting

A run ends with one line of JSON: `val_loss` (lower is better), `steps`, `seconds` and more.

## What is here

| File | What it is |
|---|---|
| `lab/train.py` | One training run: optimizer, schedule, the loop, the result line |
| `lab/model.py` | A small decoder-only transformer |
| `lab/tokenizer.py` | Bytes, or byte-pair encoding |
| `lab/data.py` | The corpus and its split into train, validation and test |
| `lab/evaluate.py` | How a model is scored. Pinned: see below |
| `bin/py`, `bin/ptk` | Python with the lab's packages; the tool that records and compares runs |
| `AGENTS.md` | The rules the agent works by |
| `notes/` | One file per experiment |

The built-in corpus is a synthetic language: sentences whose verb agrees with a
subject several words back, brackets that close in order, and sums that are right.
It needs no download, a small model learns it in a minute, and there is enough
structure for a better method to show as a lower loss. For real text, pass
`--data file.txt` with documents separated by blank lines.

## Comparing two methods

One run against one run tells you nothing: the same code gives different losses
for different seeds. `ptk` runs both sides over the same seeds and says whether
the difference is more than that noise:

    bin/ptk compare --baseline  "bin/py -m lab.train --seed {seed}" \
                    --candidate "bin/py -m lab.train --seed {seed} --schedule constant" \
                    --metric val_loss --label "constant schedule"
    bin/ptk verify <claim id>           # repeat a win on fresh seeds before believing it
    bin/ptk report                      # every claim and whether it replicated

`bin/ptk guard check` fails if `lab/evaluate.py` or `lab/data.py` changed, because
a comparison made with a changed evaluation or split is not a comparison.

## Bigger than a laptop

Everything is a setting: `--d-model`, `--n-layer`, `--context`, `--steps`,
`--batch-size`, `--tokenizer bpe --vocab-size 4096`, `--data`. On a machine with
a GPU the same commands use it (`--device auto`). Evaluation scores the first
200,000 tokens of the validation split, so it stays quick on a large corpus.

## What this is not

It is a place to test ideas at small scale, with honest bookkeeping. A method
that wins here on a synthetic corpus and a 400,000-parameter model has earned a
test at a larger scale, not a claim about large models.
