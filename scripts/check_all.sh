#!/bin/bash
# Every check the project has, in order of speed. Stops at the first failure.
#
#   scripts/check_all.sh                 # everything (the task validation takes a while)
#   scripts/check_all.sh bpe-train rope  # validate only these tasks
set -euo pipefail
cd "$(dirname "$0")/.."
export HARBOR_TELEMETRY=${HARBOR_TELEMETRY:-off}

echo "== unit tests (Python 3.12)"
uv run --no-project --python 3.12 --with pytest --with numpy --with "mcp>=2.4,<3" pytest tests/ -q -p no:cacheprovider

echo "== unit tests (Python 3.9, the oldest supported for the scripts and ptk)"
uv run --no-project --python 3.9 --with pytest pytest tests/test_ptk.py tests/test_scoreboard.py tests/test_validate_static.py tests/test_pin_hashes.py tests/test_claude_code_bridge.py tests/test_stream_proxy.py tests/test_workspace.py tests/test_lab_sh.py tests/test_fetch_corpus.py -q -p no:cacheprovider

echo "== judge isolation, as root in a container"
scripts/test_judge_in_docker.sh

echo "== shared verifier files are in sync"
python3 scripts/sync_shared.py --check

echo "== network policy is standard"
python3 scripts/set_network_policy.py --check
echo "== packages are installed by exact version and hash"
python3 scripts/pin_hashes.py --check

# The last step runs every task in Docker and takes hours. PTK_STATIC_ONLY=1 stops here.
if [ -n "${PTK_STATIC_ONLY:-}" ]; then echo "== static checks passed; task validation skipped"; exit 0; fi

echo "== tasks: reference 1.0, do-nothing 0.0, mutants 0.0, cheats 0.0"
python3 scripts/validate_tasks.py "$@"
