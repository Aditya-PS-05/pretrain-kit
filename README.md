# pretrain-kit

Tools for doing LLM pretraining research with coding agents that run open-weight models.

> [!WARNING]
> pretrain-kit has not had an independent security audit. Its graders run the code an agent submits, so do not use it to grade untrusted or malicious code, or as the basis for a public leaderboard. See [SECURITY.md](SECURITY.md) for what was reviewed and what is still open.

It has four parts:

- **Lab** (`workspace/`, `scripts/lab.sh`): a small pretraining codebase with an open-source coding agent in it, running on an open-weight model. This is where research is done: try a change to the model, the data or the training, and find out honestly whether it helps.
- **Tasks** (`tasks/`): small, checkable pieces of pretraining engineering, such as writing a tokenizer, fixing a KV cache, porting weights, or debugging a run that diverges. They run on a laptop CPU in Docker and are graded by hidden tests. They are how a model and harness are judged fit for the lab.
- **Pack** (`pack/`): skills an agent can load, and `ptk`, a tool that makes comparisons between training runs honest.
- **Scoreboard** (`scripts/scoreboard.py`): turns results into a table of which model and harness can do which work.

Tasks use the [Harbor](https://github.com/harbor-framework/harbor) format, so any harness Harbor supports (OpenCode, Pi, Codex, Qwen Code, Goose, mini-swe-agent, and about 45 more) can attempt them against any OpenAI-compatible endpoint.

## Start a lab

```bash
scripts/lab.sh setup                 # installs OpenCode, pinned, under ~/.cache/pretrain-kit
scripts/lab.sh new ~/my-lab          # the code, the skills, ptk, and the agent's settings
scripts/lab.sh open ~/my-lab         # talk to the agent
scripts/lab.sh ask ~/my-lab "Does a constant learning rate do as well as cosine here? Follow AGENTS.md."

scripts/lab.sh data ~/my-lab tinystories-valid     # optional: real text (19 MB of short stories) in place of the built-in corpus

scripts/lab.sh build                 # once: a container image with the agent, Python and torch (about 2 GB)
LAB_SANDBOX=docker LAB_AUTO=1 scripts/lab.sh ask ~/my-lab "..."      # unattended, confined to the lab's folder
```

The agent is [OpenCode](https://opencode.ai) (MIT). `new` writes the model into the lab's `opencode.jsonc`: NVIDIA's hosted Nemotron 3.5 Super (120B, open weights), or whatever `LAB_MODEL` names when the lab is made. After that the lab's file decides. Put the key in `.env` as `NVIDIA_API_KEY=...`; a free developer account at build.nvidia.com gives one. `LAB_MODEL=openrouter/...` and `groq/...` read `OPENROUTER_API_KEY` and `GROQ_API_KEY` the same way, and `LAB_MODEL=ollama/<model>` uses a model served on this machine, with no key (not inside the container). Needs Node.js 22 or later for the install, `uv`, and no GPU: a training run in the lab takes about a quarter of a minute on a laptop CPU.

The lab starts on a built-in synthetic language, which needs no download. `scripts/lab.sh data` fetches a public corpus by name, at a fixed revision and checked by SHA-256: Tiny Shakespeare (1 MB), 19 MB of TinyStories for a laptop, or the full 1.9 GB for a GPU. `configs/` in the lab holds settings for each (`bin/py -m lab.train --config configs/stories-laptop.json`). The GPU config has not been run on a GPU by us: it is a starting point to tune, and its file says so.

The lab's `AGENTS.md` holds the rules the agent works by: baseline first, one change at a time behind a setting, never a conclusion from one seed, equal budgets, a fixed evaluation, tuning is not a method, and a note for every experiment, including the ones that did not work. `ptk` enforces what can be enforced: paired runs over several seeds, both sides reading the same amount of training text, a replication on fresh seeds and unchanged code before a win counts, and a check that the evaluation, the data split and the tokenizer were not touched. See `workspace/README.md`, and `docs/lab-experiments.md` for the first experiments an open-weight agent carried out in a lab: one from a precise brief, one from an open question, one that asked for a method needing new code, and the first brief again on three other models (two got it right; the smallest compared at a shortened run length).

The agent runs as you, on your machine, with no sandbox. The lab's rules let it read and edit the lab's files and run the lab's training and comparison commands; they refuse reads outside the lab, network commands, package installs and edits to the evaluation, the ledger and its own rules; anything else is a question in `open` and a refusal in `ask`. `LAB_AUTO=1` makes `ask` (not `open`) answer those questions with yes. The agent can edit code that it is then allowed to run, so the rules stop accidents and habits, not intent. What contains it is `LAB_SANDBOX=docker`: the agent then runs in a container that holds the lab's folder and nothing else of your machine, with no credentials but the model's key. Use the two together. The container still has the network, because the model is reached over it, and what the agent wrote stays in the lab: look at `git status` there before running the lab's code outside the container. Results in the container (Linux) differ in the last digits from results on a Mac, so keep a comparison and its verification in one place. See SECURITY.md.

## Requirements

Docker, [`uv`](https://docs.astral.sh/uv/), and Python 3.9 or later. No GPU.

## Run the tasks

A model served by [Ollama](https://ollama.com) on this machine. Ollama loads most models with a 4096-token context, whatever the model supports, and silently drops the start of a longer prompt. An agent's prompt is longer after a step or two, so the model loses its instructions. First make a copy of the model with a larger context. The copy shares the original's weights, so it uses no extra disk:

```bash
scripts/ollama_context.sh qwen3.5:9b                      # prints the copy's name: qwen3.5:9b-ctx32k
scripts/run_local.sh qwen3.5:9b-ctx32k                    # every task, one attempt, terminus-2 harness
scripts/run_local.sh qwen3.5:9b-ctx32k opencode -k 3      # another harness, three attempts per task
scripts/run_local.sh qwen3.5:9b-ctx32k terminus-2 --skill pack/skills    # with the skills pack loaded
python3 scripts/scoreboard.py jobs/                       # summarise everything run so far
python3 scripts/failures.py jobs/ --summary               # why trials failed, task by task
```

`run_local.sh` refuses a model that loads with less than 16384 tokens of context. It also tells the harness the real limit, because LiteLLM cannot look up a local model: terminus-2 would otherwise assume a million tokens and never summarise its history, and mini-swe-agent would stop before its first step. Other harnesses get no limits from the script.

Use terminus-2 with a local model. Every other harness runs inside the task container and reaches the model through Harbor's network proxy, which (in Harbor 0.30.0) drops an answer that takes more than 15 seconds without streaming. A 9B model on a laptop takes longer than that on almost every turn: mini-swe-agent failed this way on its first request. Hosted models are affected only when a single answer takes that long, as it can for reasoning models. A larger context needs more memory. At 32768 tokens `qwen3:4b-instruct` takes 5.3 GB instead of 2.9 GB, and `qwen3.5:9b` reports 7.6 GB at both 16384 and 32768; `ollama ps` shows the size once the model is loaded.

Claude with a Claude subscription, no key or token: if Claude Code is installed and signed in on this machine (tested on macOS only), run

```bash
scripts/run_claude_cli.sh claude-sonnet-5-5 -i param-count     # one task first
scripts/run_claude_cli.sh claude-opus-5-5 --skill pack/skills   # every task, with the pack
```

It starts `scripts/claude_code_bridge.py`, a local OpenAI-compatible endpoint on 127.0.0.1 that answers each model call with `claude -p` (no tools, no MCP servers, no settings, an empty folder), and runs terminus-2 against it. Claude Code signs in from the Keychain as usual, so no credential is copied or stored. This measures the Claude model in the terminus-2 harness, comparable with local models run the same way. Each call starts a `claude` process (about 3 s), and usage counts against the plan's limits.

To measure the Claude Code agent itself, which runs inside the task container, use a token instead. Create it once in your own terminal with `claude setup-token` and put it in `.env` as `CLAUDE_CODE_OAUTH_TOKEN=...` (not through an agent, which would see it). Then:

```bash
scripts/run_claude_code.sh claude-sonnet-5-5 -i param-count   # one task first
scripts/run_claude_code.sh claude-sonnet-5-5 -k 3             # every task, three attempts
scripts/run_claude_code.sh claude-sonnet-5-5 --skill pack/skills
```

Trials count against the subscription's usage limits. The script allows only `api.anthropic.com` during the agent's run and checks afterwards that the token did not end up in `jobs/`. Claude Code streams its answers, so the proxy's 15-second limit described above does not affect it.

A hosted model, through an OpenAI-compatible API. Put the key in `.env`, which git ignores, as `NVIDIA_API_KEY=...`, then:

```bash
scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b            # every task, one attempt
scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b -i 'bpe-*' # only matching tasks
```

The script knows `nvidia`, `openrouter` and `groq`, and takes any other endpoint as `custom` with `HOSTED_BASE_URL` and `HOSTED_API_KEY`. It uses terminus-2, runs two trials at a time, tells the harness the model's limits, and checks afterwards that the key is not in `jobs/`. It calls the model through `scripts/stream_proxy.py`, which asks for a streamed answer on the harness's behalf: terminus-2 does not stream, and an endpoint that closes a silent request after a few minutes (NVIDIA's did after 340 seconds) otherwise cuts off every long answer of a reasoning model. NVIDIA's free developer key (from build.nvidia.com, no card) was enough for a full run in December 2026; which models answer on it changes from day to day.

The same thing by hand, with another harness:

```bash
export OPENROUTER_API_KEY=...
uvx harbor@0.30.0 run -p tasks -a opencode -m openai/<model-id> \
  --base-url https://openrouter.ai/api/v1 --api-key-name OPENROUTER_API_KEY -k 3 -o jobs
```

With a model LiteLLM does not know, also pass the model's limits: for terminus-2 `--ak 'model_info={"max_input_tokens": 120000, "max_output_tokens": 8000}'`, for mini-swe-agent `--ak 'litellm_model_registry={"openai/<model-id>": {"max_input_tokens": 120000, "max_output_tokens": 8000, "litellm_provider": "openai", "mode": "chat"}}'`.

`uvx harbor@0.30.0 view jobs` opens a browser view of every trial, including what the agent did.

To check a task by hand, solve it from `instruction.md` alone and grade the attempt with the hidden tests:

```bash
python3 scripts/try_solution.py bpe-train my-attempt/      # my-attempt/bpe.py becomes /app/bpe.py
```

The scoreboard compares each model and harness with and without the skills pack, task by task, with an exact sign test.

## The pack

`pack/skills/` holds six skills in the Agent Skills format (`SKILL.md` with a name and description):

| Skill | Use it for |
|---|---|
| `experiment-integrity` | Deciding whether one training run is really better than another. Bundles `ptk` |
| `tokenizer-engineering` | BPE training, encoding, special tokens, matching a reference, speed |
| `training-loop-debugging` | Divergence and NaN, losses, gradient accumulation, schedules, optimizers |
| `architecture-porting` | Implementing components, porting weights, proving two models agree |
| `data-pipeline-checks` | Splits and leakage, deduplication, packing, loaders, dataset-level evaluation |
| `scaling-laws` | Fitting loss against scale, extrapolating, 6ND compute, compute-optimal allocation |

Load them in Harbor with `--skill pack/skills`. To use them in your own project, `python3 scripts/install_pack.py <project> --agent <name>` copies them to `<project>/.agents/skills/`, which OpenCode, Codex CLI, Goose, Qwen Code, Crush and Pi all read, and prints the entry that registers the `ptk` MCP server for that agent. `docs/SWITCHING.md` covers choosing a model and agent and pointing the agent at an endpoint.

### ptk

`pack/skills/experiment-integrity/scripts/ptk.py` is one file with no dependencies. It guards against the four mistakes behind most false improvements: one seed, unequal budget, a changed evaluation, and reporting on the seeds you searched on.

```bash
PTK="python3 pack/skills/experiment-integrity/scripts/ptk.py"

$PTK guard add eval.py data/val.bin      # pin what must not change
$PTK compare --metric val_loss \
  --baseline  "python train.py --config base.json --seed {seed}" \
  --candidate "python train.py --config new.json --seed {seed}"
$PTK verify <claim-id>                   # repeat on seeds it has never used
$PTK report                              # every claim and whether it replicated
```

The training command prints a JSON object with the metric as its last output line. `compare` runs both arms on five paired seeds and answers `better`, `worse`, `no_evidence`, `unfair` (the arms reported different `steps`) or `invalid` (a run failed or diverged). The test is an exact paired sign-flip permutation test; the interval is a paired t interval.

`pack/mcp_server.py` offers compare, verify, guard add, guard check and report as MCP tools (not `run`, `ledger` or `guard list`). It runs the commands it is given, so connect it only to an agent you would give a shell.

## Add a task

Read `tasks/AUTHORING.md`, then:

```bash
uvx harbor@0.30.0 init -t pretrain-kit/<name> -o tasks
python3 scripts/validate_tasks.py <name>
```

The validator requires the reference solution to score 1.0, a do-nothing agent to score 0.0, every wrong solution in `solution/mutants/` to score 0.0, and two cheating solutions to score 0.0 (for the 23 tasks whose answer is a Python file; the other five hand in a JSON file that is only read). Tests load the agent's code through `tests/judge.py`; `python3 scripts/sync_shared.py <name>` installs it.

## Develop

```bash
docker build -t pretrain-kit-base-torch:warm - < shared/base-torch.Dockerfile   # once: the image the judge tests run in
scripts/check_all.sh                     # everything below, in order; stops at the first failure
PTK_STATIC_ONLY=1 scripts/check_all.sh   # the same without the last step, which runs every task in Docker for hours
```

Or one at a time:

```bash
uv run --no-project --python 3.12 --with pytest --with numpy --with "mcp>=2.4,<3" pytest tests/ -q   # unit tests
scripts/test_judge_in_docker.sh          # the judge's isolation tests, as root in a container
python3 scripts/sync_shared.py --check   # every task has the current judge.py and test.sh
python3 scripts/set_network_policy.py --check
python3 scripts/validate_tasks.py        # every task, in Docker: reference, do-nothing, mutants, cheats
```

## What the numbers mean, and do not mean

- The tasks measure engineering under a specification: can the agent produce code that is exactly right. They do not measure research taste or the ability to find new ideas.
- The skills were written by the same people as the tasks, with the tasks in view. A pass-rate gain from loading the pack on these tasks is an upper bound. Measuring the pack fairly needs tasks written by someone who has not read the skills.
- For scale, five Harbor runs in terminus-2 from December 2026, one attempt per task and no pack: Claude Sonnet 5.5 and Claude Haiku 5.5 each passed 25 of 25 (and Haiku 27 of 27 again after the graders were tightened), and `qwen3.5:9b` on a 16 GB laptop passed 4 of 25, stopped by the time limit in 24 trials. Between them, NVIDIA's open-weight Nemotron 3.5 Super (120B), on a hosted API, passed 26 of 28 on the tightened graders; one failure was a wrong fix and the other a first answer that took the whole 30 minutes. (The same model scored 23 of 28 that morning through a harness that did not stream: the endpoint closed its longer requests. Hosted runs now go through `scripts/stream_proxy.py`.) The 30B Nemotron 3.5 Lightning passed 19 of 28, and every one of its nine failures was the time limit, not a wrong answer. The 120B model, offered the skills pack on four tasks, never opened a skill, so the pack's effect is still unmeasured. See `results/`, which also has a blind run by Claude Code agents (22 of the first 22 tasks) and how it differs from a Harbor run.
- The pack only helps a model that opens it. In a December 2026 pilot on the five easy tasks, `qwen3.5:9b` with terminus-2 never read a skill in five trials, although the prompt lists each one with its path. It passed 2 of 5 without the pack and 1 of 5 with it, which is noise at one attempt per task. Check the trajectories under `jobs/` for reads of `SKILL.md` before crediting or blaming the pack.
- A laptop that sleeps during a run turns trials into time-outs, because the time limits keep counting. On macOS the run scripts and the validator hold the machine awake with `caffeinate`; if you call `uvx harbor` yourself, do the same.
- A task attempted once tells you little. Use `-k 3` or more before comparing two configurations, and read the interval on the scoreboard.
- Every task file carries a canary string. If a model can recite it, the tasks were in its training data and its score is not a fair measurement.

## Safety

See [SECURITY.md](SECURITY.md) for the threat model, the December 2026 review and what is still open. In short:

- Tasks run agent-written code. Harbor runs it in Docker containers; keep it that way and do not run task tests on the host.
- Graders never import agent code: `judge.py` runs it as an unprivileged user in a separate process, and the validator checks every task whose answer is code against two cheating solutions.
- Each task limits the network by phase: open while the harness installs, only the model's API during the agent's run, nothing during grading. One gap: an agent running inside the container with a model on this machine is allowed this whole machine, so with local models prefer terminus-2, which calls the model from outside the container.
- Do not put secrets in task directories or in the environment of a trial beyond the one model key.
- Keep keys in `.env` (ignored by git) or your shell, never in a job config or a task file.
- Harbor sends anonymous usage statistics (harness and model names, counts, token totals, mean score; no task names, paths or file contents) unless `HARBOR_TELEMETRY=off` is set. The scripts here set it. Set it yourself when you call `uvx harbor` directly.

## Licence

MIT; see [LICENSE](LICENSE). Changes are listed in [CHANGELOG.md](CHANGELOG.md). To add a task, a result or a fix, see [CONTRIBUTING.md](CONTRIBUTING.md).
