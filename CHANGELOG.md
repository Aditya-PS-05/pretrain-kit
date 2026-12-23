# Changelog

## 0.1.0-alpha (2026-12-23)

First version.

- **Tasks:** 25 Harbor tasks, five of them hard, in six categories (tokenizers, data, architectures, optimizers, scaling, experiments). Each is validated: the reference scores 1.0, and a do-nothing agent, every mutant and every cheat score 0 (cheats run against the 22 tasks whose answer is a Python file).
- **Pack:** six skills, the `ptk` tool for honest comparisons between training runs, an MCP server for it, and `scripts/install_pack.py` for OpenCode, Codex, Goose, Qwen Code, Crush and Pi.
- **Scoreboard:** `scripts/scoreboard.py`, with an exact sign test for the pack's effect.
- **Running models:** local Ollama models (`run_local.sh`), the signed-in Claude Code as a model backend (`run_claude_cli.sh`), and the Claude Code agent with a subscription token (`run_claude_code.sh`).
- **Safety:** a security review with 12 findings, including a red-team pass on the hardest tasks, fixed or documented in `SECURITY.md`; images pinned by digest and every package by version and wheel hash.
- **Reference results:** `results/`.

Known limits: the only full open-weight baseline is a 9B model on a laptop (4 of 25), frontier models pass every task, and the pack's effect is unmeasured (see "What the numbers mean" in the README).
