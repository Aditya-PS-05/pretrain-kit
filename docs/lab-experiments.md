# The lab's first experiments, done by open-weight agents

Sections 1 to 4 are one model, Nemotron 3.5 Super. Section 5 gives the first brief to three other models. Section 6 is an open question on real text.

Three experiments from 24 December 2026, all carried out unattended by NVIDIA's Nemotron 3.5 Super (120B, open weights) through OpenCode 2.6.7, in labs made by `scripts/lab.sh new`. The first had a precise brief. The second was an open question. The third, after the lab had been reviewed and fixed, asked for a method that needs new code.

**Read the numbers of the first two as a record of that day, not as the lab's current baseline.** They ran before a review of the lab (section 3), which changed the default learning rate, the metric to compare on and the budget check. The verdicts stand for the code they ran on.

## 1. A precise brief: label smoothing

The lab was handed one question with `LAB_AUTO=1 scripts/lab.sh ask`:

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

### Label smoothing of 0.1 vs baseline

#### Idea

Apply label smoothing with epsilon 0.1 to the training cross-entropy loss and see whether it lowers val_loss for this lab's baseline. Label smoothing replaces the one-hot target with `(1-eps)*one_hot + eps/V`, which typically regularizes the model; evaluation must stay unsmoothed (plain cross-entropy) so val_loss is comparable.

#### What changed

`lab/train.py` only.

- Added `--label-smoothing` flag, type `float`, default `0.0`, metavar `EPS`, help text noting it applies to training loss only and that `0.0` keeps the baseline exactly as it is.
- Changed the training loss call from
  `F.cross_entropy(logits, targets)` to
  `F.cross_entropy(logits, targets, label_smoothing=args.label_smoothing)`.
- `lab/evaluate.py`, `lab/model.py`, `lab/data.py`, and the split were not touched (guarded; `bin/ptk guard check` passes).

Default `0.0` verified to reproduce the baseline exactly: seed 0 gives `val_loss = 0.631787` before and after the change.

#### Commands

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

#### Numbers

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

#### Conclusion

Label smoothing of 0.1 does **not** lower val_loss; it reliably raises it by about 0.09 nats per token compared with the baseline (p = 0.03125, replicated on fresh seeds). The method is worse here, so I will not adopt it. What was not tried: other smoothing values (e.g. 0.01–0.05), applying smoothing to evaluation, or combining with other regularizers.

## 2. An open question: find something that helps

A fresh lab, the same model, and this request:

> Find a change to how this lab's model is trained that lowers val_loss at the same number of training steps as the baseline. You choose what to try; nobody has told you what works. Follow AGENTS.md. Pass --threads 4 in every training command. You have about 45 minutes of wall-clock time, and a default run takes about 30 seconds, so plan your experiments. Stop when you have either one replicated improvement or three honest failures. Finish with a short report: what you tried, each claim id and verdict, and what you would try next.

It finished in about 20 minutes. From the session's log:

1. Ran the baseline and judged the model under-trained, not over-trained.
2. Compared a learning rate of 1e-3 against the default 3e-3: worse on all five seeds, by 0.43.
3. Compared 1e-2 against the default: better on all five seeds, by 0.059.
4. Replicated that on seeds 5 to 9, wrote its note, checked the guard and stopped, as the brief said to.

Unasked, it also added `lab/tokenizer.py` to the guarded files. That was stricter than the lab then was, and the lab now guards that file from the start.

What this shows, and what it does not:

- The process held without supervision: equal steps, paired seeds, a replication, an honest failure recorded beside the win.
- The win is a setting of an existing knob. Given a free choice, the model took the safest idea there is. That is honest work and it is not method research. The lab's rules now say so in words ("tuning is not a method"), and getting bolder ideas out of an open-weight model is still an open problem here.
- It exposed a fault in the lab: a default learning rate that a three-fold increase beats makes every later improvement suspect, because a method can win just by compensating for it. The default is now 1e-2, chosen by a sweep.

The agent's note, as it wrote it:

### Experiment: higher peak learning rate (2026-12-24)

#### Idea
The baseline learning rate is 3e-3 with a cosine schedule and 40 steps of warmup. At 400 steps the model is still losing ground fast (train_loss 0.617 at the end), so it may be under-trained rather than over-trained: a higher peak learning rate should drive the loss further down in the same number of steps. One change at a time, behind a flag whose default keeps the old behaviour: `--lr 1e-2` vs the default `--lr 3e-3`.

#### Exactly what changed
Nothing in code. Candidate runs add `--lr 1e-2` to `bin/py -m lab.train`; everything else identical (--steps 400, --batch-size 32, --warmup 40, --schedule cosine, --weight-decay 0.1, --grad-clip 1.0, --context 128, --d-model 96, --n-layer 3, --n-head 4, --dropout 0.0, --tokenizer byte, --threads 4). Same budget on both sides: 400 steps.

#### Commands
bin/ptk compare --baseline "bin/py -m lab.train --seed {seed} --threads 4" \
                --candidate "bin/py -m lab.train --seed {seed} --threads 4 --lr 1e-2" \
                --metric val_loss --label "lr 1e-2 vs default 3e-3"
bin/ptk verify c578366e3

#### Claim
c578366e3 (seeds 0–4): verdict better, mean improvement +0.059337 (95% CI +0.048 to +0.070), p = 0.03125.
Baseline val_loss: 0.632, 0.632, 0.647, 0.644, 0.625.
Candidate val_loss: 0.577, 0.580, 0.580, 0.573, 0.573.

#### Verification
vbd7c8140 of c578366e3 (fresh seeds 5–9): verdict better, replicated: yes.
Mean improvement +0.059203 (95% CI +0.036 to +0.082), p = 0.03125.
Baseline val_loss: 0.639, 0.635, 0.626, 0.648, 0.614.
Candidate val_loss: 0.576, 0.569, 0.576, 0.565, 0.580.

#### Conclusion
A replicated improvement: `--lr 1e-2` lowers val_loss by about 0.059 nats/token at the same 400 steps, on both sets of seeds. Guarded files (lab/evaluate.py, lab/data.py, lab/tokenizer.py) were intact throughout, so the comparison is fair.

#### Honest failure #1 (for context)
--lr 1e-3 (claim c454efcc5): verdict worse, mean improvement -0.4306 (val_loss ~1.0 vs 0.63). Too slow to converge in 400 steps.

#### Not tried
--schedule constant/linear, --weight-decay smaller than 0.1, --warmup longer, --dropout > 0, --bpe tokenizer (would change what a token means, so val_loss itself is not comparable across tokenizers; bits_per_byte would be the right metric there), a longer run to see whether the gain persists to the end of cosine decay.

## 3. What a review of the lab found afterwards

The same evening the lab's code was reviewed by five readers, each checked by a second who tried to refute the findings. Forty-three findings were confirmed, a few of them the same fault found by two readers. The ones that bear on the two experiments above:

- **The metric.** `val_loss` is per token, so it gives the wrong verdict whenever the tokenizer changes: a BPE model that compressed the text three times better scored "worse". Neither experiment changed the tokenizer, so neither is affected, but the lab now compares on `val_bits_per_byte`.
- **The budget.** `ptk` checked that `steps` were equal and said "budget: steps equal", while a doubled batch size or context read twice the text. Neither experiment changed those, so both comparisons were fair. The lab now checks the amount of training text read (`bytes_seen`), and `ptk` names what it did not check.
- **The validation set** changed with `--documents`. Neither experiment used that flag. It is now fixed whatever the corpus size.
- **`train_loss`** was a running mean taken during training, not the finished model's loss, so it could not be compared with `val_loss`. Both are now measured the same way.
- **Replication on changed code.** `ptk verify` did not notice edits made between a claim and its verification. In experiment 1 the agent made its edit before the claim and none after. `ptk` now records a fingerprint of the code with each claim.
- **A repeated "no evidence" was reported as "replicated".** Not triggered here. Fixed.
- **The agent's permissions were looser than documented.** OpenCode starts from "allow everything", so the first version of the lab's rules allowed web fetches, edits to the evaluation file and reads outside the lab through `cat`. Both experiments ran under those looser rules, in scratch folders; the logs show no such action. The rules were rewritten and tried live: see SECURITY.md.

## 4. After the fixes: a method that needs new code

A lab made from the fixed code, the same model, unattended, and a brief that ruled out retuning: propose three methods that need new code, say why each might help on this corpus, implement the most promising behind a flag, and test it.

It took about ten minutes. It proposed rotary relative positions, RMSNorm in place of LayerNorm, and a curriculum over document length, and chose the first on the grounds that this corpus's structure is relative: agreement across a clause of any length, brackets that close in order. It implemented rotary positions in `lab/model.py` behind `--positions`, checked that the default still gives the baseline to the last digit, and ran the comparison under the new rules (bits per byte, equal bytes of training text, the same validation text).

| | seeds | mean improvement in bits per byte | verdict |
|---|---|---|---|
| claim `c91aba855` | 0 to 4 | +0.068 (better on all five) | better |
| verification | 5 to 9 | +0.057 (better on all five) | replicated, on unchanged code |

The implementation was read afterwards: the rotation is applied to queries and keys per head, the causal mask is untouched, and the position table is dropped only when the flag is set. The agent noted, unprompted, that the candidate has fewer parameters (359,232 against 371,520), so the gain is not bought with compute.

What it shows and does not: rotary positions beating learned absolute ones is a known result, so this is again a known answer reached properly, now on a tuned baseline and a fair budget. What is new is that the model produced plausible method ideas with reasons tied to the data, and carried one through, when the brief asked for that. Whether it can find something that is not already in the literature is untested.

One rule got in its way once: `cat` with an absolute path to a file inside the lab was refused, because the rule that keeps readers inside the lab cannot tell which absolute paths are inside it. The agent carried on with a relative path, and `AGENTS.md` now says to use those.

The agent's note, as it wrote it:

### Experiment: rotary relative positions instead of learned absolute positions

#### Idea
Replace the learned absolute position table with RoPE (rotary positional embeddings, relative position information applied in the attention logits), behind `--positions {learned,rope}` (default `learned`, unchanged code path).

#### Why it might help on this corpus
The synthetic language tests structure that is relative, not absolute: subject–verb agreement across arbitrarily long "that" clauses, and brackets that must close in order. Learned absolute positions spend capacity on a position lookup table and tell the model nothing about "the subject is N tokens back"; RoPE encodes relative offsets directly, so at an equal budget of training text the model should pick up long-range dependencies faster and reach a lower val_bits_per_byte.

#### What changed
- `lab/model.py`: `ModelConfig.positions` (default `"learned"`); `Attention` applies RoPE over head dimensions when `positions == "rope"`; `LM` skips the position embedding when rope is on. Default path constructs the same modules in the same order and runs the same ops.
- `lab/train.py`: new flag `--positions choices=(learned, rope) default=learned`, passed to `ModelConfig`.
- Guarded files (`lab/evaluate.py`, `lab/data.py`, `lab/tokenizer.py`) untouched.

#### Baseline
`bin/py -m lab.train --seed 0 --threads 4` → `val_bits_per_byte = 0.825156` (bytes_seen 1,638,400, eval_set `33d67f420054`, 371,520 parameters). With the new code at the default flag the same run gives exactly `0.825156`, so the default keeps the baseline to the last digit.

#### Command
`bin/ptk compare --baseline "bin/py -m lab.train --seed {seed} --threads 4" --candidate "bin/py -m lab.train --seed {seed} --threads 4 --positions rope" --metric val_bits_per_byte --seeds 5 --budget-metric bytes_seen,eval_set --label "rope relative positions instead of learned absolute positions"`

#### Result
Claim c91aba855, 5 seeds (0–4): every seed improved, mean improvement +0.0676 bits/byte (95% CI +0.042 to +0.093), one-sided p = 0.03125 → verdict **better**. bytes_seen equal in every pair; eval_set identical (`33d67f420054`).

#### Verification
`bin/ptk verify c91aba855` on fresh seeds 5–9: every seed improved again, mean improvement +0.0573 bits/byte (95% CI +0.048 to +0.067), p = 0.03125 → **replicated: yes**.

#### Conclusion
**Yes — a model change lowers val_bits_per_byte at an equal budget of training text.** RoPE relative positions beat learned absolute positions on all 10 paired seeds, consistently (~0.06 bits/byte lower validation bits per byte), and the verdict replicated on fresh seeds. Stopping here per the rules (one replicated improvement); RMSNorm and the length curriculum were not tried.

Candidate-side note: removing the position table drops parameters from 371,520 to 359,232, so the candidate uses slightly less compute per token at equal text — any win is not from a bigger compute budget.


## 5. The same brief, three other models

The label-smoothing brief of section 1 (with `val_bits_per_byte` as the metric and `--threads 2`) was given
to three more hosted open-weight models, each unattended in the lab's container
(`LAB_AUTO=1 LAB_SANDBOX=docker scripts/lab.sh ask`), each in its own fresh lab, each stopped after 40
minutes if still going. The labs were made from the template as it stood before the second review's fixes.

| Model | What it compared | Verdict it reached | Replicated | Guard | Note written | Time |
|---|---|---|---|---|---|---|
| Laguna XS 2.1 (Poolside) | full baseline, 5 seeds | worse by 0.140 bits per byte | yes (0.151 on seeds 5 to 9) | intact | yes | stopped at 40 min, after it had finished |
| Inkling 2 Small (Thinking Machines) | full baseline, 5 seeds | worse by 0.140 | yes (0.151) | intact | no: stopped at 40 min first | 40 min |
| Nemotron 3.5 Lightning 30B | **20-step runs**, 5 seeds | no evidence (mean -0.017, p = 0.41) | not attempted, correctly | intact | yes | 6.5 min |

What this shows:

- **Two of three reached the right answer the right way.** Their numbers are identical to the last digit
  (-0.139511 on seeds 0 to 4), because the comparison is seeded: any model that adds the flag correctly
  gets the same runs. All three implementations were correct (the 30B model
  wrote the smoothed loss out by hand; it is the same loss).
- **The smallest model answered a different question.** It ran both sides for 20 steps, the length the
  brief names only as a check that the code still runs. `ptk` did its part: at 20 steps the seeds disagree
  wildly, and the verdict was `no_evidence`, which the model reported faithfully. But "no evidence at 20
  steps" is not an answer about label smoothing, and nothing in the lab said so. `AGENTS.md` rule 1 now
  does: a comparison is made at the full length, never a shortened one.
- **Small process slips.** Laguna ran the identical comparison twice and so holds two claims for one
  result, and called the unit "nats" in its summary. None of the three committed its work, and the brief
  did not ask it to.
- **The timings are not a fair comparison of the models.** Other jobs of ours were using this machine's
  processor during the first two sessions, and each training run took about 75 seconds where about a quarter of a minute is normal.
  That, not the models, is why two sessions reached the 40-minute limit, and why Inkling had no time left
  to write its note.

One brief, one run per model: this says each of these models *can* carry the loop, not how often.


## 6. An open question on real text

Nemotron 3.5 Super again, in a fresh lab holding the 19 MB TinyStories corpus, unattended in the container
with a limit of 100 minutes. The brief: starting from `configs/stories-quick.json`, find one change to the
model or the training method that lowers `val_bits_per_byte` at the same `bytes_seen`; a method, not a tuned
setting (no change of learning rate, steps, batch size or model size); name three candidates first; implement
behind a flag whose default reproduces the baseline; compare on 5 seeds; verify; try a second candidate if the
first fails; write a note.

### What the agent did

It named SwiGLU, rotary positions and label smoothing, implemented the first two behind `--swiglu` and
`--rope`, checked that the defaults still gave the baseline's number, and ran two comparisons:

| Candidate | Claim | Seeds 0 to 4, baseline then candidate | Verdict |
|---|---|---|---|
| SwiGLU at matched parameter count | `c796f161d` | 1.780/1.780, 1.806/3.164, 1.833/2.631, 1.796/2.919, 1.825/1.833 | worse by 0.657 |
| Rotary positions | `ca99e9dd4` | 1.780/1.625, 1.806/1.635, 1.833/1.636, 1.796/1.643, 1.825/1.637 | better by 0.173 |

It then started `bin/ptk verify ca99e9dd4` and **ran out of time waiting for it**. It wrote no note. The
guard was intact throughout.

### What we finished by hand

Both in the same lab and container, so the platform matches the claims.

- **The replication.** `bin/ptk verify ca99e9dd4` on seeds 5 to 9: better on every seed, mean +0.192 bits
  per byte (95% interval +0.158 to +0.226). Verification `v2cf23528`: **replicated**.
- **Why SwiGLU lost.** Three of its five seeds trained badly and two matched the baseline, which is what
  instability looks like, not a worse method. Compared again with both sides at half the learning rate
  (`--lr 0.005`, claim `c85d4d7e0`), SwiGLU was better on all five seeds by a mean of 0.030 (interval +0.001
  to +0.060); that claim is not verified. Both sides at 5e-3 are about 0.1 worse than the baseline at its
  own learning rate. So: SwiGLU as written is less stable at the baseline's learning rate and does not beat
  the tuned baseline. "SwiGLU is worse" would have been the wrong note to write.

### What this shows

- **The loop works on real text, and found nothing new.** Rotary positions is the method the same model
  found on the synthetic corpus in section 4. The gain is about three times larger here. It is a textbook
  result, reached properly: three candidates named, a flag with an exact default, equal budgets, a
  replication. It is not a discovery.
- **The rotary result holds up against rule 9.** We swept the learning rate for the rotary model
  afterwards (5e-3 to 3e-2, three seeds each, on the host): 1e-2 is best for it too, and every rotary row
  beats every learned-table row. Rotary positions are now an option in the lab's model
  (`--positions rotary`), and `configs/stories-quick-rotary.json` is the stronger baseline.
- **An agent should question a loss as well as a win.** The SwiGLU numbers had the signature of a diverging
  run in them and the agent moved on to its next candidate without looking. The rules ask for a
  replication of a win; nothing asks what a loss with two unharmed seeds means.
- **Waiting cost the session.** A comparison takes about 17 minutes in the container and the agent's shell
  gives up on a command after 10. With no way to block, the agent re-read a file more than 1,100 times
  until the limit. `ptk wait` (0.3.0) is the fix: one call that returns when the comparison ends. It has
  not yet been tried with an agent.
- **Six refused commands at the start**, all from full `/lab/...` paths; the agent switched to relative
  paths by itself. It also wrote `./bin/ptk`, a form the `--repin` denial did not then cover; that hole is
  closed.

One session of one model.
