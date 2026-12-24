# A lab for pretraining research

A small language-model pretraining project, made to be changed: by you, and by
a coding agent running on an open-weight model. The point is to try a new way
of building, feeding or training the model and find out honestly whether it helps.

    bin/py -m lab.train                 # the baseline: about a quarter of a minute on a laptop CPU
    bin/py -m lab.train --help          # every setting

A run ends with one line of JSON. The number to compare methods on is `val_bits_per_byte`:
the bits the model needs per byte of validation text. Lower is better, and unlike a loss per
token it means the same thing whatever the tokenizer. `bytes_seen` is how much training text
the run read, which is the budget a comparison holds equal. `bin/py -m lab.train --help` and
the top of `lab/train.py` describe the rest.

## What is here

| File | What it is |
|---|---|
| `lab/train.py` | One training run: optimizer, schedule, the loop, the result line |
| `lab/model.py` | A small decoder-only transformer; positions are a learned table or rotary (`--positions`) |
| `lab/tokenizer.py` | Bytes, or byte-pair encoding |
| `lab/data.py` | The corpus and its split into train, validation and test |
| `lab/evaluate.py` | How a model is scored. Pinned, with `lab/data.py` and `lab/tokenizer.py`: see below |
| `configs/` | Settings files: `bin/py -m lab.train --config configs/<name>.json` |
| `bin/py`, `bin/ptk` | Python with the lab's packages; the tool that records and compares runs |
| `AGENTS.md` | The rules the agent works by |
| `notes/` | One file per experiment |

The built-in corpus is a synthetic language: sentences whose verb agrees with a
subject several words back, brackets that close in order, and sums that are right.
It needs no download, a small model learns it in a minute, and there is enough
structure for a better method to show as a lower loss.

## Real text

`--data file.txt` trains on a text file of your own: documents separated by blank
lines, or by lines holding only `<|endoftext|>` if the file has any. The split into train, validation and
test is by document, from a hash of each document's text, so it is the same on
every machine.

From the kit's repository, `scripts/lab.sh data <lab> <name>` downloads a public
corpus into the lab's `data/` folder (which git ignores), at a fixed revision and
checked by SHA-256, so that everyone who names a corpus has the same bytes:

| Name | Size | What | Config |
|---|---|---|---|
| `tinyshakespeare` | 1 MB | Shakespeare's plays. A first look; a model memorises it | |
| `tinystories-valid` | 19 MB | 22,000 short stories in simple English | `configs/stories-quick.json` (half a minute a run), `configs/stories-quick-rotary.json` (the same with rotary positions: the stronger baseline), `configs/stories-laptop.json` (two to three minutes, a larger model) |
| `tinystories` | 1.9 GB | 2.1 million of the same | `configs/stories-gpu.json` |

A config file is a JSON object of `lab.train` options. Options on the command
line win over the file (`--no-amp` turns off an `"amp": true`), so a comparison
is the config plus the one thing changed:

    bin/ptk compare --metric val_bits_per_byte \
      --baseline  "bin/py -m lab.train --config configs/stories-laptop.json --seed {seed}" \
      --candidate "bin/py -m lab.train --config configs/stories-laptop.json --seed {seed} --dropout 0.1"

A result on one corpus says nothing about another: `eval_set` differs, and
`bin/ptk` refuses to compare across them.

## Comparing two methods

One run against one run tells you nothing: the same code gives different losses
for different seeds. `ptk` runs both sides over the same seeds and says whether
the difference is more than that noise:

    bin/ptk compare --baseline  "bin/py -m lab.train --seed {seed}" \
                    --candidate "bin/py -m lab.train --seed {seed} --schedule constant" \
                    --metric val_bits_per_byte --label "constant schedule"
    bin/ptk verify <claim id>           # repeat a win on fresh seeds before believing it
    bin/ptk wait                        # block until the comparison now running ends, then print its result
    bin/ptk report                      # every claim and whether it replicated

In this lab `bin/ptk` calls a comparison unfair unless both sides read the same amount
of training text (`bytes_seen`, within 2%). Equal steps is not enough: a doubled batch or a
tokenizer that packs more text into a token reads more per step. What it does not check is
compute at equal text, so a bigger model still needs your judgement.

`bin/ptk guard check` fails if `lab/evaluate.py`, `lab/data.py` or `lab/tokenizer.py`
changed, because a comparison made with a changed evaluation, split or token is not a
comparison. The validation and test documents of the built-in corpus are the same
whatever `--documents` is; each run prints a hash of what it scored as `eval_set`.

The default learning rate was chosen by a sweep (3e-3 to 3e-2, three seeds each; the numbers
are in `notes/2026-12-24-learning-rate-sweep.md`), so the baseline is not a weak opponent on
that one setting. The other defaults were not swept.

A seed gives the same numbers only in the same place: the same platform, device and
`--threads`, which each run records. Runs made on a Mac and runs made in the lab's Linux
container differ in the last digits, so make both sides of a comparison, and its
verification, in one place. `requirements.txt` pins the packages to the container's versions.

## Bigger than a laptop

Everything is a setting: `--d-model`, `--n-layer`, `--context`, `--steps`,
`--batch-size`, `--tokenizer bpe --vocab-size 4096`, `--data`. On a machine with
a CUDA GPU the same commands use it (`--device auto`). On Apple silicon `auto` stays on the CPU, because the GPU backend there (`--device mps`) does not repeat a seed exactly. Evaluation scores the first
megabyte of the validation split (`--eval-bytes`), cut in the text so that every
tokenizer scores the same documents, and so it stays quick on a large corpus.

`configs/stories-gpu.json` is a starting point for one GPU: a 10-million-parameter
model on the full TinyStories file, in 16-bit floats (`--amp`). It has been checked
to start and to learn for a few steps, on a CPU and on Apple's GPU backend. It has
**not** been run on a CUDA GPU by the kit's authors, and none of its settings were
tuned: sweep at least the learning rate before you compare a method against it.
Loading text costs memory and time: a 194 MB file took 0.8 GB and 15 seconds
here, which puts the whole 1.9 GB at roughly 5 GB and two to three minutes for
every run (an estimate from the smaller file, not a measurement). `--train-bytes`
trains on the first part of the training split only; the config uses 500 MB. The BPE tokenizer here is
plain Python and too slow for a gigabyte: stay with bytes at that size, or bring
your own tokenizer.

## What this is not

It is a place to test ideas at small scale, with honest bookkeeping. A method
that wins here on a synthetic corpus and a 370,000-parameter model has earned a
test at a larger scale, not a claim about large models. The same holds one step
up: TinyStories is real English but a narrow, machine-written kind.
