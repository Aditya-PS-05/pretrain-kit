#!/bin/bash
# Run the task suite with Claude as the model, through this Mac's signed-in Claude Code.
#
#   scripts/run_claude_cli.sh [model] [extra harbor arguments]
#
#   scripts/run_claude_cli.sh                                   # claude-sonnet-5-5, every task
#   scripts/run_claude_cli.sh claude-opus-5-5 -i 'bpe-*'        # only matching tasks
#   scripts/run_claude_cli.sh claude-sonnet-5-5 --skill pack/skills   # with the skills pack
#
# No token is needed: scripts/claude_code_bridge.py answers each model call with
# `claude -p` (no tools), which signs in from the Keychain as usual. The harness is
# terminus-2, which calls the model from this machine, so the bridge stays on
# 127.0.0.1 and Harbor's 15-second proxy limit does not apply. This measures Claude
# in terminus-2, not the Claude Code agent: for that, see scripts/run_claude_code.sh.
#
# Usage counts against the signed-in plan's limits. Results go to jobs/.
set -euo pipefail

MODEL=${1:-claude-sonnet-5-5}
if [ $# -gt 0 ]; then shift; fi
case "$MODEL" in
  claude-*) ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

cd "$(dirname "$0")/.."
command -v claude >/dev/null || { echo "the claude command was not found" >&2; exit 1; }

# A fresh secret for this run, so nothing else on this machine can use the bridge.
PTK_BRIDGE_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
export PTK_BRIDGE_KEY
LOG=$(mktemp "${TMPDIR:-/tmp}/ptk-bridge.XXXXXX")
python3 scripts/claude_code_bridge.py --concurrency "${PTK_CONCURRENCY:-2}" >"$LOG" 2>&1 &
BRIDGE=$!
trap 'kill $BRIDGE 2>/dev/null; wait $BRIDGE 2>/dev/null; rm -f "$LOG"' EXIT
for _ in $(seq 50); do
  grep -q '^listening on' "$LOG" && break
  kill -0 $BRIDGE 2>/dev/null || { cat "$LOG" >&2; exit 1; }
  sleep 0.2
done
URL=$(sed -n 's/^listening on //p' "$LOG" | head -1)
[ -n "$URL" ] || { cat "$LOG" >&2; exit 1; }

# One check call before any trial, so a sign-in or plan-limit problem shows here.
python3 - "$URL" "$MODEL" <<'PY'
import json, os, sys, urllib.error, urllib.request
url, model = sys.argv[1], sys.argv[2]
body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Reply with: ok"}]}).encode()
request = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={
    "Content-Type": "application/json", "Authorization": "Bearer " + os.environ["PTK_BRIDGE_KEY"]})
try:
    with urllib.request.urlopen(request, timeout=300) as response:
        json.load(response)
except urllib.error.HTTPError as exc:
    sys.exit("Claude Code could not answer: %s" % exc.read().decode("utf-8", "replace")[:300])
print("%s answers through Claude Code" % model, file=sys.stderr)
PY

# LiteLLM does not know these names through an OpenAI-style endpoint: give it the
# limits, and zero cost (the plan, not the token count, is what is spent).
CONTEXT=${PTK_CONTEXT:-200000}
OUTPUT=${PTK_MAX_OUTPUT:-16000}
INFO="\"max_input_tokens\": $(( CONTEXT - OUTPUT )), \"max_output_tokens\": $OUTPUT, \"input_cost_per_token\": 0, \"output_cost_per_token\": 0, \"cache_read_input_token_cost\": 0, \"cache_creation_input_token_cost\": 0"

export HARBOR_TELEMETRY=${HARBOR_TELEMETRY:-off}
# A sleeping laptop keeps no time limit honestly: the clock runs on while nothing works, and
# trials end as time-outs. On macOS, keep the machine awake for as long as the run lasts.
AWAKE=()
command -v caffeinate >/dev/null 2>&1 && AWAKE=(caffeinate -i)
${AWAKE[@]+"${AWAKE[@]}"} uvx harbor@0.30.0 run \
  -p tasks -a terminus-2 -m "openai/$MODEL" \
  --base-url "$URL/v1" --api-key-name PTK_BRIDGE_KEY \
  --ak "model_info={$INFO}" \
  -o jobs -n "${PTK_CONCURRENCY:-2}" -y "$@"
