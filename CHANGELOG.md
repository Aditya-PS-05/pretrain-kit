# Changelog

## Unreleased

- **The lab** (`workspace/`, `scripts/lab.sh`): the kit's first part for doing research, not measuring it. A small pretraining codebase (synthetic corpus with a fixed split by document, byte or BPE tokenizer, a transformer, a training run that ends in one JSON line, a pinned evaluation) and one command that opens an open-source agent (OpenCode, pinned) in it on an open-weight model. `AGENTS.md` gives the agent the rules of evidence directly, and `ptk` enforces paired seeds, replication and an unchanged evaluation. A baseline run takes about half a minute on a laptop CPU. `docs/lab-first-experiment.md` records the first experiment done in one by an open-weight agent, unattended: a flag added, the baseline shown unchanged, a five-seed comparison, a replication, and a note.
- **First strong open-weight baseline:** NVIDIA Nemotron 3.5 Super (120B), through NVIDIA's hosted API on a free key, passes 26 of 28 (`results/nvidia-nemotron-super-stream-terminus-2026-12.md`). A first run without streaming scored 23 of 28; reading its failed trials found a faulty test, and replaying its unanswered requests found that the endpoint closes non-streamed requests after about 340 seconds.
- **More results:** Nemotron 3.5 Lightning (30B) passes 19 of 28 through the proxy, every failure at the time limit. The 120B model, offered the skills pack on its four hardest tasks twice each, passed 4 of 8 and opened no skill: each of the four tasks has both a pass and a fail across the day's attempts, so one attempt per task is too few there, and the pack's effect is still unmeasured.
- **Fixed, `dedup-near`:** one hidden test used a threshold of 511/512, though the instruction promises multiples of 1/64. A submission that relied on the promise failed it. The test now uses 63/64.
- **Tests that could fail a correct answer** (`SECURITY.md`, finding 14): after the `dedup-near` fault, all 28 tasks were read for hidden tests that go beyond what their instruction promises. Fixed: `eval-contamination` (the scale test's shards are now even, as the instruction describes them), `find-the-regression` (seeds of a million or more are accepted), `tiled-attention` (the instruction states the real time limits) and an example line in `ablation-table`.
- **Streaming proxy:** `scripts/stream_proxy.py`. terminus-2 asks for each answer whole. NVIDIA's endpoint closed such a request after 340 seconds, so an answer that needed longer thinking could never arrive, and the harness's retries then used up the trial. The proxy asks for a stream and hands back one whole answer; `run_hosted.sh` uses it by default, and the harness is given a made-up key in place of the provider's.
- **New script:** `scripts/run_hosted.sh` runs the suite against a hosted OpenAI-compatible API (NVIDIA, OpenRouter, Groq or a custom URL), reads only the one key it needs from `.env`, and checks afterwards that the key is not in `jobs/`. `PTK_REQUEST_TIMEOUT` ends a request the endpoint has not answered so that it is sent again.

## 0.1.0-alpha.4 (2026-12-24)

- **The three newest tasks reviewed too** (`SECURITY.md`, finding 13): `eval-contamination` (number characters beyond digits, JSON lines in any shape; 34 mutants) and `ablation-table` (nine planted logs, one for each rule the old logs never exercised; whole-number floats for counts are accepted as the instruction says; 25 mutants). The whole suite was then validated together on 24 December: 28 tasks, 264 mutants and 46 cheats, all as required.
- **Results:** Claude Haiku 5.5 passes 27 of 27 on the tightened graders (`results/claude-haiku-terminus-2026-12b.md`). The tightening closed ways to pass without the work; it did not make the suite harder for this model.
- **New task:** `find-the-regression` (hard, 28 tasks now): bisect 30 versions of a small training project to the one that made the loss worse, when seed noise is as large as the effect on one seed. Its first version passed validation and was then found, by review with the tests in hand, to be passable with no measurement; it was rebuilt before being added. Known limit: an answer with the right version and cause and invented per-seed losses of believable spread still passes. A Claude agent given only the instruction solved it on the first try (128 runs, about six minutes of measurement, by reading the diffs to one suspect and then confirming it over 32 seeds), so it does not add headroom above Claude models either.

## 0.1.0-alpha.3 (2026-12-24)

- **Graders tightened on every older task.** A review with the tests in hand built and graded 54 submissions that fell short of their instruction and scored 1.0, at least one on each of 22 tasks, and three correct solutions that were failed (`SECURITY.md`, finding 13). Tests now draw inputs at run time where a reference exists, cover the missed corners by hand-worked cases, and measure from outside the solution's process; instructions state what is newly required. Results in `results/` predate this and have not been repeated.
- **New task:** `eval-contamination`. The suite is 27 tasks, validated together on 24 December: 239 mutants and 46 cheats all score 0 (it was 122 mutants over 25 tasks).
- **Judge:** `remove_solution_files()`, which kills a solution's processes and deletes its files before a step that must depend only on what it handed back.
- **Stricter for honest solutions too**, each stated in the instruction: `grad-accum` needs a backward pass per chunk (a memory test), `attention-from-scratch` needs a softmax that survives large scores and a gradient to its input, `nan-debug` must not raise on a non-finite loss, `eval-perplexity` asks for per-window losses, `is-it-better` has ten cases.

## 0.1.0-alpha (2026-12-23)

First version.

- **Tasks:** 25 Harbor tasks, five of them hard, in six categories (tokenizers, data, architectures, optimizers, scaling, experiments). Each is validated: the reference scores 1.0, and a do-nothing agent, every mutant and every cheat score 0 (cheats run against the 22 tasks whose answer is a Python file).
- **Pack:** six skills, the `ptk` tool for honest comparisons between training runs, an MCP server for it, and `scripts/install_pack.py` for OpenCode, Codex, Goose, Qwen Code, Crush and Pi.
- **Scoreboard:** `scripts/scoreboard.py`, with an exact sign test for the pack's effect.
- **Running models:** local Ollama models (`run_local.sh`), the signed-in Claude Code as a model backend (`run_claude_cli.sh`), and the Claude Code agent with a subscription token (`run_claude_code.sh`).
- **Safety:** a security review with 12 findings, including a red-team pass on the hardest tasks, fixed or documented in `SECURITY.md`; images pinned by digest and every package by version and wheel hash.
- **Reference results:** `results/`.

Known limits: the only full open-weight baseline is a 9B model on a laptop (4 of 25), frontier models pass every task, and the pack's effect is unmeasured (see "What the numbers mean" in the README).
