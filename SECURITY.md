# Security

pretrain-kit runs code written by AI agents and turns the results into scores. Three things need protecting:

- **The grade.** An agent must not be able to pass a task without solving it.
- **The machine.** Agent-written code runs on it, inside Docker containers.
- **Keys and data.** Model API keys, and whatever else is on the machine.

## Review, December 2026

| # | Finding | Severity | Status |
|---|---|---|---|
| 1 | The tests imported the agent's code into the test process, which runs as root next to the reward file. Four fake solutions that solve nothing scored 1.0 on `bpe-train`. They forged the reward, made every test a no-op, forced a clean exit, or killed the test runner and left a process rewriting the reward. | Critical | Fixed by `shared/judge.py` and `shared/test.sh` (below). The validator now runs two such cheats against every task whose answer is a Python file (22 of 25; the others hand in a JSON file that is only read). |
| 2 | Tests that read agent files as data would follow a link. A "result" that is a link to an answer file in `/tests` would pass. | High | Fixed: `judge.read_file` refuses links, special files and paths outside the given roots. The validator's static scan flags direct reads of `/app`. |
| 3 | Unpickling an agent file (`pickle`, `torch.load` without `weights_only=True`, `allow_pickle=True`) runs its code in the test process. | High | Forbidden by the validator's static scan. |
| 4 | Each trial's `agent/` log folder is a live mount of the host's `jobs/` folder. The scoreboard counted every `result.json` under `jobs/`, so an agent could plant passing results. | High | Fixed: the scoreboard reads only `<job>/<trial>/result.json` written by Harbor, checks the trial name, and ignores links. Tested in `tests/test_scoreboard.py`. |
| 5 | Agent containers could reach services on the host through `host.docker.internal`. That includes a local model server's full API (Ollama can pull and delete models) and any database published on localhost. Verified with a TCP connect from a task container. | Medium | Fixed for the agent's run and the grading: every task sets the network per phase (see "Network" below), and the validator enforces it. One gap remains, by Harbor's design: an agent that runs inside the container and uses a model on this machine is allowed this whole machine. |
| 6 | Harbor sends anonymous usage statistics by default: harness and model names, counts, token totals and mean score. It sends no task names, paths or file contents. | Low | Off in `scripts/run_local.sh` and `scripts/validate_tasks.py` (`HARBOR_TELEMETRY=off`). Set it yourself when calling `uvx harbor` directly. |
| 7 | A model key given to an agent that runs inside the container is readable by that agent, and may appear in its logs under `jobs/`. | Medium | Documented. Use a key with a spending cap, keep `jobs/` private, and search it for the key before sharing. |
| 8 | Build inputs were pinned by tag, and only the top-level packages by version, so an image could change under a task and a new release of any dependency (or a lookalike on the other index: pip reads the PyTorch CPU index and PyPI together) could enter a build. | Low | Fixed: both base images are pinned by multi-platform digest, and every Python package including each dependency is pinned to an exact version and to the sha256 of each wheel that can install on CPython 3.12, Linux x86-64 or ARM64 (`shared/requirements/`, written into every Dockerfile by `scripts/pin_hashes.py`). pip and uv run with `--require-hashes`, so a file added to an existing version, or a lookalike on the other index, fails the build. The validator and CI refuse an unpinned image or an install line without hashes. |
| 9 | `ptk` runs the commands it is given, and `pack/mcp_server.py` exposes that to an agent. | By design | No shell is involved: commands are argument lists. Timeouts kill the whole process group. The ledger records full command lines, so never put secrets in a command. Connect the MCP server only to an agent you would give a shell. |
| 10 | The validator's safety scan matched raw lines. It flagged harmless text inside strings sent to the solution, and it missed `eval`, `compile`, `pkgutil.resolve_name` and `SourceFileLoader`, any of which can load the agent's code into the test process. Nothing checked that `artifacts` stay under `/app`: one under `/tests` would let the agent replace part of the grading. | Medium | Fixed: code patterns are matched with strings and comments blanked by Python's tokenizer, path patterns against the lines as written, the missing loaders are flagged, and artifacts outside `/app` are refused. Tested in `tests/test_validate_static.py`. |
| 11 | A time limit that scales with a reference timed in the same run (added to `bpe-fast` so that load cannot fail a fast solution) can be raised on purpose: a solution leaves detached processes that keep every CPU busy while the reference is timed. Found by review before any run used it. | Medium | Fixed: `judge.kill_solution_processes()` stops every process of the solution's user before each reference timing. `bpe-fast` has a mutant that tries exactly this and must score 0. |
| 12 | A red-team pass on the three hardest tasks, with the graders' source in hand, found solutions that scored 1.0 without doing the work. `ddp-equivalence`: every rank training on the whole batch in share-sized chunks, one rank doing everything while the others ran a decoy layer, and the buggy starter copying the single-process run's output from `/tmp`. `resume-exact`: a resume that retrained from the start and copied in only the tensors the tests edit, and state kept in `/tmp` or the home directory instead of the checkpoint; one correct design (recomputing an open window) was wrongly failed. `tiled-attention` (by reading, not by a working cheat): complex tensors and other threads escaped the operator recorder, and tiles written to files escaped the memory measurement. | High | Fixed. `ddp-equivalence` gives each of its twelve runs its own data and seed, and requires that all processes together run each example exactly once. `resume-exact` kills leftover processes and deletes everything but `checkpoint.pt` and `log.jsonl` before every resume, and edits the checkpoint at a window boundary, then stops and resumes once more. `tiled-attention` applies its rules to complex tensors, flags threads, and counts files as memory. The working cheats are now mutants that must score 0. All seven cheats score 0 against the new graders, and eight independent correct solutions still score 1.0. Still open: the row-count probe in `ddp-equivalence` and the operator recorder in `tiled-attention` run inside the solution's own process, so a solution written to forge them is not ruled out. Both check that an honest solution has the required shape; neither is a security boundary. The answers themselves are always compared with values the tests compute. |

## How the grading is protected

The verifier runs in its own container. Harbor copies in only the paths a task lists as `artifacts`. Inside that container:

1. `tests/test.sh` makes `/tests` and `/logs` readable by root only, then runs pytest as root.
2. Tests never import the solution. `judge.Sandbox` runs it as the user `nobody` in a separate process, with a minimal environment, a process cap, and no access to `/tests`, `/logs`, `/solution` or the judge's own files. Values cross as typed JSON. Nothing the solution sends is unpickled or executed, and an exception comes back as text only: its type name, message and traceback, cut to a fixed length.
3. After pytest finishes, `test.sh` kills every process owned by `nobody`, deletes any reward file, and writes the reward last.

`tests/test_judge.py` covers this in 85 tests. They run as root in a container with `scripts/test_judge_in_docker.sh`. They cover hangs, crashes, forged, malformed, oversized and truncated replies, and a fork bomb. They also check that the solution cannot read the tests or the reference, write the reward, signal the judge or init, or read the judge's environment. `scripts/validate_tasks.py` runs two cheating solutions (`shared/cheats/`) against every task whose answer is a Python file and requires both to score 0.0. As a positive control, both must score 1.0 on a deliberately unprotected task, which shows the cheats still work and the 0.0 means something.

What is not protected, because it happens inside the solution's own process or between its processes:

- A solution can undo a library function blocked with `before_import`, and can tamper with anything else the tests measure over there: a record of blocked calls, hooks, a profiler, a check that it did not replace an object. The comparisons themselves run in the test process and are not affected.
- Every solution process in one verifier run is the same user and shares `/tmp`, `/dev/shm` and the loopback network. A solution written to pass state between them could fake a check that two processes agree. The current tasks derive their expected values from the specification and never time an input an earlier process saw, so this gains nothing there. `tasks/AUTHORING.md` (rules 8 and 10) says how to keep it so.

These are checks on honest work, not security boundaries.

## Network

Every task sets the network per phase of a trial, and the validator refuses a task that does not:

| Phase | `task.toml` | What the container can reach |
|---|---|---|
| Setup: building the image, installing the harness | `[environment] network_mode = "public"` | Everything. No agent code has run yet. |
| The agent's run | `[agent] network_mode = "allowlist"` | Only the model's API host, which Harbor adds for agents that run inside the container. terminus-2 calls the model from this machine, so its container reaches nothing. |
| Grading | `[verifier] network_mode = "no-network"` | Nothing. |

Harbor enforces this with a firewall sidecar. Checked with probes in December 2026: during the agent's run and the grading, neither this machine's Ollama nor pypi.org answered. With `host.docker.internal` allowlisted, Ollama answered and pypi.org still did not.

The gap: Harbor's allowlists admit whole hosts, not ports. An agent that runs inside the container and uses a model on this machine is allowed `host.docker.internal`, which is every service listening here. With a local model, use terminus-2, or stop sensitive local services while trials run. Hosted APIs are unaffected: the allowed host is the provider's.

A side effect of the proxy, measured in December 2026 from a task container: a request whose answer arrives within 15 seconds, or is streamed, works; a non-streamed answer that takes longer is cut at 15.0 seconds ("remote end closed connection without response"). Harnesses inside the container that wait for whole answers therefore fail with slow models. See the README: use terminus-2 with local models.

## Before sharing results

- `find jobs -type l` lists links that agents created in their log folders. Remove them before uploading `jobs/`.
- Search `jobs/` for API keys.
- The scoreboard's output is safe to share. It contains task names, model names, counts and timings only.

## Out of scope

Escapes from Docker itself. On macOS the containers run inside a virtual machine, which adds a layer. Resource exhaustion: an agent can use the CPU, memory and disk its container allows, and can write to its log mount.
