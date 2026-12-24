# Changelog

## Unreleased

- **Rotary positions in the lab's model** (`--positions rotary`, default unchanged), after two agent sessions found them independently. `configs/stories-quick-rotary.json` is the stronger real-text baseline; its learning rate is swept in `notes/`.
- **An open question on real text** (`docs/lab-experiments.md`, section 6): the agent found rotary positions again (+0.17 bits per byte, replicated by hand at +0.19 after it ran out of time) and recorded SwiGLU as worse when it was unstable. `AGENTS.md` now asks the agent to read the seeds of a loss.
- **`ptk` 0.3.0: `ptk wait`.** Blocks until the comparison or verification running in the project ends and prints its result, or reports progress after nine minutes. A second comparison is refused while one runs. Added after an agent whose shell backgrounded a 17-minute comparison polled a file more than a thousand times waiting for it. The lab's rules allow `bin/ptk wait`, and `AGENTS.md` says to use it.
- **Three more models given the label-smoothing brief**, unattended in the container: Laguna XS 2.1 and Inkling 2 Small reached "worse, replicated"; Nemotron 3.5 Lightning 30B compared at 20 steps and got "no evidence". `AGENTS.md` rule 1 now says a comparison is made at the full run length. See `docs/lab-experiments.md`, section 5.
- **Real text, and a size for a GPU.**
  - `scripts/lab.sh data <lab> <name>` downloads a public corpus into a lab, at a fixed revision and checked by SHA-256: Tiny Shakespeare (1 MB), 19 MB of TinyStories, or the full 1.9 GB. `scripts/fetch_corpus.py` does the work and keeps nothing that is not the expected file.
  - `lab.train --config FILE` reads settings from a JSON file; the command line wins. `configs/` holds the defaults written out, a laptop config for the 19 MB corpus, and a 10-million-parameter config for one GPU. **The GPU config has not been run on a CUDA GPU and is not tuned**; its file and the lab's README say so.
  - `--train-bytes` trains on part of a large training split. `--amp` trains in bfloat16.
  - `configs/stories-quick.json`: the default small model on the 19 MB corpus, half a minute a run, with its learning-rate sweep in `notes/`.
  - A `--data` file may separate documents with `<|endoftext|>` lines instead of blank lines.
  - Text is read a line at a time and token ids are kept two bytes each, so a 194 MB file loads in 0.8 GB where it took 1.6 GB. Every number the baseline prints is unchanged, and a test compares the new reader with the old rule on random texts.
- **A second review, of the fixes themselves: 48 more findings confirmed and fixed.**
  - **`ptk` 0.2.1.**
    - A changed guard could still be accepted without `--repin` by deleting a file and adding its folder again, and through the MCP server, which never asked. Both are closed; re-pinning is refused by default everywhere but `guard add --repin`.
    - The code fingerprint covers the whole repository, not only the current folder, and says "not checked" where git tracks nothing. Notes and other documents no longer count as changed code.
    - `verify` checks the guard after its runs, as `compare` does.
    - A budget field reported by one side only is `unfair`, not a note. Turning the check off leaves a note. `PTK_BUDGET_REQUIRED` names fields no command line can drop.
    - A failed verification is no longer erased by a later passing one, and a verification that crashed decides nothing.
    - Guarding one more file no longer marks earlier claims `old guard`.
    - A bad `PTK_BUDGET_TOLERANCE` breaks only `compare`, with a message.
  - **The agent's rules.** Quoted absolute paths, `ls ..`, `--file=/…`, redirects into protected files, `git diff --no-index` and `--output`, and `--repin` in any position got through; all are denied now. `sort` is no longer allowed unasked. `lab/tokenizer.py`, `requirements.txt` and `.git/` are protected from edits. A test simulates the rules against a table of about a hundred commands.
  - **`scripts/lab.sh`.** Keys for OpenRouter and Groq models, and none for a local Ollama model. In the container the lab's tools, rules, packages and git hooks are mounted read-only. After each session it reports changes to files that are not the agent's and searches commits for the key, also when interrupted. The model is read from the lab's file as JSON. `new` refuses a link or `.`.
  - **The lab.** `bin/ptk` makes the lab's budget rule mandatory. Packages are pinned to the container's versions. Each run records its platform. The credential filter covers more names. The learning-rate sweep is recorded in `workspace/notes/`.
  - **The proxy and `run_hosted.sh`.** Hang-up detection has no socket-number limit and fails safe. A refused request with a large body gets its answer. Tool calls with neither index nor id are split by name. `run_hosted.sh` stops at once on SIGTERM and exits with the run's own status.
  - **Documents** corrected where they said more than the code did; `docs/lab-first-experiment.md` is now `docs/lab-experiments.md`.
- **A container for the lab's agent.** `scripts/lab.sh build` makes an image with the agent, git, and the hash-pinned Python and torch of the judge's base image; `LAB_SANDBOX=docker` then runs `open` and `ask` in it. The container holds the lab's folder and nothing else of the machine: read-only root, no capabilities, your own user id, capped memory and processes, and only the model's key. The network stays open, because the model is reached over it. Unattended runs without it now print a warning.
- **Review of the lab, and 43 fixes.** Five readers reviewed the lab, the launcher, the proxy and `ptk`, each checked by a second who tried to refute the findings; 43 were confirmed. What changed:
  - **`ptk` 0.2.0.**
    - The budget check takes several fields (`--budget-metric steps,tokens_seen`) and a tolerance (`--budget-tolerance`), with project defaults from `PTK_BUDGET_METRIC` and `PTK_BUDGET_TOLERANCE`. Its note now says that nothing else about the budget was checked: equal `steps` used to print "budget: steps equal" for a candidate with twice the batch.
    - A field that is not a number (a hash of the evaluation set, a tokenizer's name) can be required to match.
    - A claim records a fingerprint of the code. `verify` on edited code is marked `replicated on changed code`.
    - Only a `better` or `worse` claim can be `replicated`. A repeated `no_evidence` reads `no evidence again`, and an `unfair` or `invalid` claim cannot be verified.
    - `guard check` fails when nothing is pinned. Pinning a changed file again needs `--repin`, and `report` marks earlier claims `old guard`. The error no longer suggests re-pinning as the next step.
    - A metric whose name starts with `test` gets a note about choosing on the test split.
  - **The lab's code.**
    - The number to compare on is `val_bits_per_byte`. `val_loss` per token gave the opposite verdict when the tokenizer changed.
    - The budget is `bytes_seen` (new), within 2%, and both sides must report the same `eval_set` (new).
    - Validation and test documents no longer change with `--documents`. What is scored is cut in the text, not in tokens, so every tokenizer scores the same documents.
    - `train_loss` is the finished model's loss on training text, scored like validation. The running mean is `train_loss_running`.
    - The default learning rate is 1e-2, from a sweep; an agent had shown the old 3e-3 to be under-tuned.
    - `--data` files with Windows line endings, a byte-order mark or blank lines holding spaces are read correctly. `--steps 0` and `--batch-size 0` end with a result or a plain message. The last training token can now be a target.
    - `lab/tokenizer.py` is guarded too. `bin/py` and `bin/ptk` drop `*API_KEY`, `*_TOKEN` and `*_SECRET` variables before running anything, and `.ptk/runs/` is left out of the lab's git history.
  - **The agent's permissions.** OpenCode starts from "allow everything", so the first rules allowed web fetches, edits to the evaluation file, and reads outside the lab through `cat`. The rules now deny those, narrow the unasked commands to `bin/py -m lab.*` and named `bin/ptk` subcommands, and were tried live in one session of sixteen actions. SECURITY.md states what they still do not stop.
  - **`scripts/lab.sh`.** A lab is built beside its target and moved into place, so a failure leaves nothing that looks like a lab. The model is written with JSON escaping. `open` and `ask` run the model the lab's own file names. After a session the lab's files are searched for the key.
  - **`scripts/stream_proxy.py`.** A stream cut off before its end is an error, not a complete answer with `finish_reason: stop`. Tool calls without an index are kept apart by id. An odd chunk shape gives a 502 instead of a dropped connection. A client that hangs up stops the upstream request. No usage is reported when the provider sent none. The idle timeout defaults to 600 seconds and is described as also bounding the wait for the first byte. The upstream address is parsed, so `http://localhost.example.com` is refused.
  - **`scripts/run_hosted.sh`.** The key check runs on Ctrl-C too. With the proxy, the harness no longer has the provider's key in its environment. `.env` lines with `export`, single quotes or a carriage return are read.
  - **Tried after the fixes:** an unattended session asked for a method needing new code proposed three, implemented rotary positions behind a flag, and got a replicated improvement of about 0.06 bits per byte under the new rules. See `docs/lab-experiments.md`.
  - **Not fixed, and said so:** `--max-seconds` leaves the schedule tied to `--steps`; a seed gives the same numbers only at the same `--threads`; `bytes_seen` does not measure compute, so a bigger model at equal text still needs judgement; nothing mechanical limits choosing on validation across many claims.
- **The lab** (`workspace/`, `scripts/lab.sh`): the kit's first part for doing research, not measuring it. A small pretraining codebase (synthetic corpus with a fixed split by document, byte or BPE tokenizer, a transformer, a training run that ends in one JSON line, a pinned evaluation) and one command that opens an open-source agent (OpenCode, pinned) in it on an open-weight model. `AGENTS.md` gives the agent the rules of evidence directly, and `ptk` enforces paired seeds, replication and an unchanged evaluation. A baseline run takes about half a minute on a laptop CPU. `docs/lab-experiments.md` records the first experiment done in one by an open-weight agent, unattended: a flag added, the baseline shown unchanged, a five-seed comparison, a replication, and a note.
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
