# NVIDIA Nemotron 3.5 Super (120B) in terminus-2, December 2026

A real Harbor run on 24 December 2026, 09:35 to 11:37 IST: all 28 tasks of `v0.1.0-alpha.4`, one attempt each, without the skills pack, two trials at a time on an Apple M5 laptop. The model was `nvidia/nemotron-3.5-super-vl-120b-a12b`, called through NVIDIA's hosted API (`https://integrate.api.nvidia.com/v1`) with a free developer key; the harness was terminus-2. The command was the one `scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b` now runs, with the model's limits given as 100,000 tokens in and 8,000 out.

This is the first run of an open-weight model on the graders as tightened by the review in SECURITY.md, finding 13, and the first in which a model of this size fails anything: Claude Haiku 5.5 passed all 27 tasks it was given on the same graders.

## How to read the 23 of 28

The table below is the run as it happened. It understates the model, for a reason found afterwards: **NVIDIA's endpoint closes a request that is not streamed after about 340 seconds, and terminus-2 does not stream.** An answer that needs more thinking than that never arrives. The harness sends the request again, up to three times, each from the start, and the trial's time runs out. The model's thinking time on one and the same request ranged from 7 seconds to more than 10 minutes, so which trials this hit is partly chance.

How this was established: the request that never came back in the `bpe-fast` trial was replayed outside Harbor with streaming on. The first byte arrived in half a second, then 652 seconds of reasoning (121,000 characters), then a complete answer. The `tiled-attention` request, replayed without streaming, was closed by the far end after 340 seconds with no response. In the run itself, six trials have a "request time" over 340 seconds, two of them (345 s and 347 s) for answers of a few hundred tokens: one closed request, then a quick answer to the repeat.

Each failed trial was read by one reviewer and the verdict checked by a second:

| Task | Cause | What happened |
|---|---|---|
| bpe-special-tokens | the model | `decode` raises "merge cycle" for valid merge lists: both children of a merge are marked as being expanded, so a sibling is mistaken for an ancestor. 21 of 26 tests pass. |
| resume-exact | the model | Six of the seven planted bugs fixed. `load_state_dict(..., assign=True)` was left, so the optimizer keeps updating tensors the model no longer uses. The trial then reached its 30-minute limit. |
| dedup-near | **the task** | The instruction promises thresholds that are multiples of 1/64. One hidden test used 511/512. The submission relied on the promise and failed only that test (36 of 37). The test now uses 63/64; the same submission scores 1.0 against it, and so does a fresh attempt. |
| bpe-fast | the model's thinking time, against the closed requests | One short call, then a request that never came back. The starter file was graded unchanged. Repeated three more times with the same outcome, once through the streaming proxy, where nothing was cut off: the model thought for 554 seconds on its first step and had not finished its second at 15 minutes. So this one is the model's on this time limit, with or without streaming. |
| tiled-attention | the closed requests | No request was answered in 30 minutes, twice. Streamed, the same request was answered after 461 seconds one time and 7 seconds another. |

A first reading called the last two "requests the endpoint had not answered", as if at random. The replays show the mechanism, and that `bpe-fast` fails without it too.

`scripts/stream_proxy.py` now streams on the harness's behalf, and `scripts/run_hosted.sh` uses it. The run to compare other models with is the one made through it: see `nvidia-nemotron-super-stream-terminus-2026-12.md` when it is here. This file is kept as the record of what a non-streaming harness measures on this endpoint.

The median time per task (295 s, against 87 s for Haiku) includes the closed and repeated requests and should not be read as the model's speed.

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
