# Results

One file per run. Harbor runs can be compared with each other; the blind run cannot (its file says why).

| Run | Kind | Model | Harness | Pack | Tasks passed | File |
|---|---|---|---|---|---|---|
| Dec 2026 | Harbor | Claude Sonnet 5.5 | terminus-2 | no | 25 of 25 | [claude-sonnet-terminus-2026-12.md](claude-sonnet-terminus-2026-12.md) |
| Dec 2026 | Harbor | Claude Haiku 5.5 | terminus-2 | no | 25 of 25 | [claude-haiku-terminus-2026-12.md](claude-haiku-terminus-2026-12.md) |
| 24 Dec 2026, tightened graders | Harbor | Claude Haiku 5.5 | terminus-2 | no | 27 of 27 | [claude-haiku-terminus-2026-12b.md](claude-haiku-terminus-2026-12b.md) |
| Dec 2026 | Harbor | qwen3.5:9b, 16 GB laptop | terminus-2 | no | 4 of 25 | [qwen3.5-9b-terminus-2026-12.md](qwen3.5-9b-terminus-2026-12.md) |
| 24 Dec 2026, tightened graders | Harbor | NVIDIA Nemotron 3.5 Super 120B, hosted, streamed | terminus-2 | no | 26 of 28 | [nvidia-nemotron-super-stream-terminus-2026-12.md](nvidia-nemotron-super-stream-terminus-2026-12.md) |
| 24 Dec 2026, tightened graders | Harbor | the same, not streamed: a record of a harness fault, not a baseline | terminus-2 | no | 23 of 28 | [nvidia-nemotron-super-terminus-2026-12.md](nvidia-nemotron-super-terminus-2026-12.md) |
| 24 Dec 2026, tightened graders | Harbor | NVIDIA Nemotron 3.5 Lightning 30B, hosted, streamed | terminus-2 | no | 19 of 28 (all 9 failures at the time limit) | [nvidia-nemotron-lightning-30b-stream-terminus-2026-12.md](nvidia-nemotron-lightning-30b-stream-terminus-2026-12.md) |
| 24 Dec 2026, four tasks, two attempts | Harbor | NVIDIA Nemotron 3.5 Super 120B, hosted, streamed | terminus-2 | offered, never opened | 4 of 8 trials | [nvidia-nemotron-super-stream-pack-2026-12.md](nvidia-nemotron-super-stream-pack-2026-12.md) |
| Dec 2026 | Blind, on the host | Claude Opus 5.5 (Claude Code agents) | none | no | 22 of the first 22 | [claude-blind-2026-12.md](claude-blind-2026-12.md) |

The graders have been tightened since these runs. After them, a review with the tests in hand found submissions that scored 1.0 on most tasks while falling short of the instruction (SECURITY.md, finding 13), and each task's tests and instruction were extended. A run's file says which graders it used; a pass recorded here is a pass on the graders of that date. Only the Haiku run of 24 December was made on the tightened graders.

Every run here is one attempt per task, which is too few to compare two close configurations: see "What the numbers mean" in the main README.

To add a run: keep its `jobs/<name>/` folder out of git, write a file here that says exactly how it was run (script, model, harness, pack or not, attempts, machine, date) and anything that went wrong, and paste the output of `python3 scripts/scoreboard.py jobs/<name>` under it. Add a row above.
