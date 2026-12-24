# NVIDIA Nemotron 3.5 Super (120B) in terminus-2 through the streaming proxy, December 2026

A real Harbor run on 24 December 2026, 14:27 to 16:35 IST: `scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b`, all 28 tasks at commit `d3f3eac`, one attempt each, without the skills pack, two trials at a time on an Apple M5 laptop. The model was called through NVIDIA's hosted API with a free developer key; the harness was terminus-2, and its requests went through `scripts/stream_proxy.py`.

This is the open-weight baseline to compare with. The run of the same model that morning without the proxy (`nvidia-nemotron-super-terminus-2026-12.md`, 23 of 28) lost trials to the endpoint closing non-streamed requests after about 340 seconds; that file says how this was found. Three tasks it failed there pass here (`bpe-fast`, `bpe-special-tokens`, `dedup-near`, the last against a corrected test).

What else the machine was doing: from 14:57 a second full run, of a 30B model, shared the laptop and the endpoint, so four trials ran at a time.

## The two failures

| Task | What happened |
|---|---|
| resume-exact | Not a timeout. 11 of 21 tests fail, among them the two that run training without any interruption, so the changes broke the plain run as well as the resume. It failed this task in the morning run too, in another way (it left `assign=True`). |
| tiled-attention | The first request took 1,782 seconds of the task's 1,800, streamed all the while: the model was thinking. Nothing was written. The same request, replayed earlier in the day, took 461 seconds one time and 7 seconds another. |

Three trials ended at their time limit. Two of them passed anyway, because the file as it stood was right: `bpe-fast` (after four requests of 5, 308, 15 and 281 seconds) and `compute-optimal` (one request of 111 seconds, then a second still unanswered at 15 minutes). The third is `tiled-attention`.

So the model's main weakness on this suite is time, not correctness: how long it thinks before answering varies from seconds to half an hour on the same request, and a 15 or 30 minute limit sometimes ends the trial first. One attempt per task cannot separate that from ability; several attempts would.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| nvidia/nemotron-3.5-super-vl-120b-a12b / terminus-2 | 93% | 77% to 98% | 26 of 28 | 28 | 3 | 241 s | 2,274,610 / 445,427 |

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
| dedup-near | data | implement-from-spec | 1/1 |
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
| bpe-fast | tokenizers | speed-up | 1/1 |
| bpe-special-tokens | tokenizers | implement-from-spec | 1/1 |
| bpe-train | tokenizers | implement-from-spec | 1/1 |

## By category

Cells are passes / attempts.

| Category | nvidia/nemotron-3.5-super-vl-120b-a12b / terminus-2 |
|---|---|
| architectures | 5/6 |
| data | 4/4 |
| experiments | 6/6 |
| optimizers | 5/6 |
| scaling | 2/2 |
| tokenizers | 4/4 |
