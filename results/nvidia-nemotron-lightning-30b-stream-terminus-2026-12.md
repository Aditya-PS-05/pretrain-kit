# NVIDIA Nemotron 3.5 Lightning (30B) in terminus-2 through the streaming proxy, December 2026

A real Harbor run on 24 December 2026, 14:56 to 18:09 IST: `scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-lightning-30b-a3b`, all 28 tasks, one attempt each, without the skills pack, two trials at a time on an Apple M5 laptop, through `scripts/stream_proxy.py`. NVIDIA's hosted API, free developer key, terminus-2.

What else the machine and the endpoint were doing: until 16:35 a full run of the 120B model, then until 17:54 eight more trials of it, so four trials ran at a time throughout. That bears on the times.

## Every failure is the time limit

The model passed 19 of 28. All 9 failures ended at the task's time limit, and none handed in a wrong answer that was graded as finished work:

| Task | Requests answered | Longest | What the trial shows |
|---|---|---|---|
| bpe-fast | 1 | 9 s | The next request was still being answered at 15 minutes. |
| ddp-equivalence | 1 | 9 s | The same. |
| shard-loader | 1 | 19 s | The same. |
| rope | 0 | | The first request was still being answered at the limit. |
| bpe-special-tokens | 1 | 414 s | One long answer, then a second not finished. |
| eval-contamination | 1 | 584 s | The same. |
| tiled-attention | 2 | 614 s | The same. |
| resume-exact | 5 | 4 s | Five quick steps, then one answer that did not finish. |
| weight-port | 11 | 528 s | Worked through the task and ran out of time. |

Two more trials ended at the limit and passed, because the file as it stood was right (`adamw-from-scratch`, `grad-accum`).

Requests went through the proxy, so none of these was closed by the endpoint: the model was producing its reasoning the whole time. The same run that morning without the proxy passed 12 of 28, with 14 trials ending at the limit; the difference is the requests the endpoint closed at about 340 seconds.

So for this model on this endpoint the suite measures, above all, whether an answer arrives in 15 or 30 minutes. The median trial took 798 seconds of a 900-second limit. Whether the 30B model can do the nine tasks is not shown either way. A longer limit (`--agent-timeout-multiplier`), a faster endpoint, or a way to bound the model's reasoning would each change this number; `"reasoning_effort": "low"` made no measurable difference to the 120B model on this endpoint.

## The same tasks with twice the time

To see how far the time limit explains the failures, the six 15-minute tasks among the nine were run again that evening (18:11 to 19:14 IST) with `--agent-timeout-multiplier 2.0`, three at a time, otherwise the same.

| Task | With 30 minutes |
|---|---|
| rope | pass (15 requests, the longest 898 seconds; still working when the time ran out) |
| shard-loader | pass (10 requests, the longest 1,104 seconds; the same) |
| eval-contamination | fail without a timeout: 54 of 55 tests, the report for empty groups is wrong |
| bpe-fast | time limit again: one request answered, the next not finished after 30 minutes |
| bpe-special-tokens | time limit again, the same way |
| weight-port | time limit again, the same way; the starter file was graded |

Two of six pass with more time, one gets to a nearly right answer, and three still spend the whole limit on one unanswered request. So the time limit is part of it, and doubling it does not rescue a model whose single answers can take over half an hour.

## Scoreboard

| Model / harness | Pass rate | 95% interval | Tasks passed | Trials | Errors | Median time | Tokens in / out |
|---|---|---|---|---|---|---|---|
| nvidia/nemotron-3.5-lightning-30b-a3b / terminus-2 | 68% | 49% to 82% | 19 of 28 | 28 | 11 | 798 s | 4,408,481 / 418,304 |

Pass rate is passes over trials. The interval treats trials as independent, which overstates certainty when a task is attempted several times.

## By task

Cells are passes / attempts.

| Task | Category | Type | nvidia/nemotron-3.5-lightning-30b-a3b / terminus-2 |
|---|---|---|---|
| attention-from-scratch | architectures | implement-from-spec | 1/1 |
| kv-cache-debug | architectures | debug | 1/1 |
| param-count | architectures | reproduce-number | 1/1 |
| rope | architectures | implement-from-spec | 0/1 |
| tiled-attention | architectures | implement-from-spec | 0/1 |
| weight-port | architectures | implement-from-spec | 0/1 |
| dedup-near | data | implement-from-spec | 1/1 |
| pack-sequences | data | implement-from-spec | 1/1 |
| shard-loader | data | implement-from-spec | 0/1 |
| split-leak-debug | data | debug | 1/1 |
| ablation-table | experiments | judgment | 1/1 |
| eval-contamination | experiments | implement-from-spec | 0/1 |
| eval-perplexity | experiments | reproduce-number | 1/1 |
| find-the-regression | experiments | judgment | 1/1 |
| is-it-better | experiments | judgment | 1/1 |
| tune-under-budget | experiments | judgment | 1/1 |
| adamw-from-scratch | optimizers | implement-from-spec | 1/1 |
| ddp-equivalence | optimizers | debug | 0/1 |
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

| Category | nvidia/nemotron-3.5-lightning-30b-a3b / terminus-2 |
|---|---|
| architectures | 3/6 |
| data | 3/4 |
| experiments | 5/6 |
| optimizers | 4/6 |
| scaling | 2/2 |
| tokenizers | 2/4 |
