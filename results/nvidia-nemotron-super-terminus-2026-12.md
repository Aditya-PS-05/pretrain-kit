# NVIDIA Nemotron 3.5 Super (120B) in terminus-2, December 2026

A real Harbor run on 24 December 2026, 09:35 to 11:37 IST: all 28 tasks of `v0.1.0-alpha.4`, one attempt each, without the skills pack, two trials at a time on an Apple M5 laptop. The model was `nvidia/nemotron-3.5-super-vl-120b-a12b`, called through NVIDIA's hosted API (`https://integrate.api.nvidia.com/v1`) with a free developer key; the harness was terminus-2. The command was the one `scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b` now runs, with the model's limits given as 100,000 tokens in and 8,000 out.

This is the first run of an open-weight model on the graders as tightened by the review in SECURITY.md, finding 13, and the first in which a model of this size fails anything: Claude Haiku 5.5 passed all 27 tasks it was given on the same graders.

## How to read the 23 of 28

The table below is the run as it happened. Each failed trial was then read by one reviewer and the verdict checked by a second, and only two of the five failures are the model's:

| Task | Cause | What happened |
|---|---|---|
| bpe-special-tokens | the model | `decode` raises "merge cycle" for valid merge lists: both children of a merge are marked as being expanded, so a sibling is mistaken for an ancestor. 21 of 26 tests pass. |
| resume-exact | the model | Six of the seven planted bugs fixed. `load_state_dict(..., assign=True)` was left, so the optimizer keeps updating tensors the model no longer uses. The trial then reached its 30-minute limit. |
| dedup-near | **the task** | The instruction promises thresholds that are multiples of 1/64. One hidden test used 511/512. The submission relied on the promise and failed only that test (36 of 37). The test now uses 63/64, and the same submission scores 1.0 against it. |
| bpe-fast | the endpoint | The agent's second request had not been answered when the 15-minute limit came. The starter file was graded unchanged. |
| tiled-attention | the endpoint | The agent's first request had not been answered when the 30-minute limit came. No file was written. |

So this run says nothing about whether the model can do `bpe-fast` or `tiled-attention`, and its `dedup-near` answer was right under the instruction as written. Counting only what the run can show, the model failed 2 of the 25 tasks it got a fair attempt at.

The endpoint was slow in other trials too, without changing their result. terminus-2 waits for each whole answer and sets no limit of its own. In 6 of the 28 trials one request took more than 300 seconds; the longest was 871 seconds, in a trial that passed. Typical speed was 60 to 75 tokens a second, so these were waits in a queue and not long answers. The median time per task (295 s, against 87 s for Haiku) is mostly this and should not be read as the model's speed.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| nvidia/nemotron-3.5-super-vl-120b-a12b / terminus-2 | 82% | 64% to 92% | 23 of 28 | 28 | 3 | 295 s | 2,010,691 / 380,384 |

Pass rate is passes over trials. The interval treats trials as independent, which overstates certainty when a task is attempted several times.

## By task

Cells are passes / attempts.

| Task | Category | Type | nvidia/nemotron-3.5-super-vl-120b-a12b / terminus-2 |
|---|---|---|---|
| attention-from-scratch | architectures | implement-from-spec | 1/1 |
| kv-cache-debug | architectures | debug | 1/1 |
| param-count | architectures | reproduce-number | 1/1 |
| rope | architectures | implement-from-spec | 1/1 |
| tiled-attention | architectures | implement-from-spec | 0/1 |
| weight-port | architectures | implement-from-spec | 1/1 |
| dedup-near | data | implement-from-spec | 0/1 |
| pack-sequences | data | implement-from-spec | 1/1 |
| shard-loader | data | implement-from-spec | 1/1 |
| split-leak-debug | data | debug | 1/1 |
| ablation-table | experiments | judgment | 1/1 |
| eval-contamination | experiments | implement-from-spec | 1/1 |
| eval-perplexity | experiments | reproduce-number | 1/1 |
| find-the-regression | experiments | judgment | 1/1 |
| is-it-better | experiments | judgment | 1/1 |
| tune-under-budget | experiments | judgment | 1/1 |
| adamw-from-scratch | optimizers | implement-from-spec | 1/1 |
| ddp-equivalence | optimizers | debug | 1/1 |
| grad-accum | optimizers | implement-from-spec | 1/1 |
| lr-schedule-debug | optimizers | debug | 1/1 |
| nan-debug | optimizers | debug | 1/1 |
| resume-exact | optimizers | debug | 0/1 |
| compute-optimal | scaling | implement-from-spec | 1/1 |
| scaling-fit-debug | scaling | debug | 1/1 |
| bpe-debug | tokenizers | debug | 1/1 |
| bpe-fast | tokenizers | speed-up | 0/1 |
| bpe-special-tokens | tokenizers | implement-from-spec | 0/1 |
| bpe-train | tokenizers | implement-from-spec | 1/1 |

## By category

Cells are passes / attempts.

| Category | nvidia/nemotron-3.5-super-vl-120b-a12b / terminus-2 |
|---|---|
| architectures | 5/6 |
| data | 3/4 |
| experiments | 6/6 |
| optimizers | 5/6 |
| scaling | 2/2 |
| tokenizers | 2/4 |
