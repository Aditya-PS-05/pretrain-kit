#!/bin/bash
# Run the task suite against a model served by Ollama on this machine.
#
#   scripts/run_local.sh <ollama-model> [harness] [extra harbor arguments]
#
#   scripts/run_local.sh qwen3.5:9b-ctx32k                    # terminus-2, every task, one attempt
#   scripts/run_local.sh qwen3.5:9b-ctx32k opencode -k 3      # three attempts per task
#   scripts/run_local.sh qwen3.5:9b-ctx32k terminus-2 --skill pack/skills   # with the skills pack
#   scripts/run_local.sh qwen3.5:9b-ctx32k terminus-2 -i 'bpe-*'            # only matching tasks
#
# The model needs a context window of at least 16384 tokens. Ollama loads most
# models with 4096 and silently cuts longer prompts, so make a larger copy first:
#   scripts/ollama_context.sh qwen3.5:9b        # prints the name to use: qwen3.5:9b-ctx32k
#
# Results go to jobs/. Summarise them with: python3 scripts/scoreboard.py jobs/
set -euo pipefail

if [ $# -lt 1 ]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi

MODEL=$1
HARNESS=${2:-terminus-2}
shift
if [ $# -gt 0 ]; then shift; fi

cd "$(dirname "$0")/.."

# Where this machine reaches Ollama, and the least context an agent can work in.
OLLAMA_API=${OLLAMA_API:-http://localhost:11434}
MIN_CONTEXT=${PTK_MIN_CONTEXT:-16384}

# Load the model and read the context it actually got. Ollama uses its own
# setting, not what the model supports, so this is the only reliable number.
CONTEXT=$(python3 - "$OLLAMA_API" "$MODEL" <<'PY'
import json, sys, urllib.error, urllib.request
api, model = sys.argv[1].rstrip("/"), sys.argv[2]
names = {model, model + ":latest"}
def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(api + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)
try:
    call("/api/generate", {"model": model, "prompt": "", "stream": False})   # loads it, generates nothing
    loaded = [m for m in call("/api/ps")["models"] if m.get("name") in names or m.get("model") in names]
except urllib.error.HTTPError as exc:
    detail = exc.read().decode("utf-8", "replace")[:200]
    sys.exit("Ollama could not load %s: %s %s (see: ollama list)" % (model, exc.code, detail))
except Exception as exc:
    sys.exit("could not reach Ollama at %s: %s" % (api, exc))
print(loaded[0].get("context_length", 0) if loaded else 0)
PY
)
if [ "$CONTEXT" -lt "$MIN_CONTEXT" ]; then
  echo "$MODEL loads with a $CONTEXT-token context; agents need at least $MIN_CONTEXT." >&2
  echo "Ollama cuts longer prompts without saying so, and the agent loses its instructions." >&2
  echo "Make a copy with a larger context and run that instead:" >&2
  echo "  scripts/ollama_context.sh $MODEL" >&2
  echo "(Set PTK_MIN_CONTEXT=0 to run anyway.)" >&2
  exit 1
fi
echo "$MODEL: context $CONTEXT tokens" >&2

# LiteLLM, which most harnesses use, knows nothing about a local model: terminus-2
# then assumes a million tokens of context and never summarises, and mini-swe-agent
# stops before its first step. Tell them the real limit, keeping room for the reply,
# and that the model costs nothing.
INFO=""
if [ "$CONTEXT" -gt 0 ]; then
  OUTPUT=$(( CONTEXT / 8 ))                          # an eighth, from 1024 to 8192 tokens
  OUTPUT=$(( OUTPUT < 1024 ? 1024 : (OUTPUT > 8192 ? 8192 : OUTPUT) ))
  INFO="\"max_input_tokens\": $(( CONTEXT - OUTPUT )), \"max_output_tokens\": $OUTPUT, \"input_cost_per_token\": 0, \"output_cost_per_token\": 0, \"cache_read_input_token_cost\": 0, \"cache_creation_input_token_cost\": 0"
fi

# terminus-2 calls the model from this machine. Every other harness runs inside
# the task container, where this machine is reachable as host.docker.internal.
EXTRA=()
case "$HARNESS" in
  terminus*)
    BASE_URL=${OLLAMA_BASE_URL:-$OLLAMA_API/v1}
    [ -n "$INFO" ] && EXTRA+=(--ak "model_info={$INFO}")
    ;;
  mini-swe-agent)
    BASE_URL=${OLLAMA_BASE_URL:-http://host.docker.internal:11434/v1}
    [ -n "$INFO" ] && EXTRA+=(--ak "litellm_model_registry={\"openai/$MODEL\": {$INFO, \"litellm_provider\": \"openai\", \"mode\": \"chat\"}}")
    ;;
  *) BASE_URL=${OLLAMA_BASE_URL:-http://host.docker.internal:11434/v1} ;;
esac
case "$HARNESS" in
  terminus*) ;;
  *)
    # Measured with Harbor 0.30.0: during the agent's run, the proxy that enforces the
    # allowlist closes a connection that is silent for 15 seconds. A local model
    # usually takes longer than that to answer, and these harnesses wait for the
    # whole answer, so their requests fail and the agent stops.
    echo "warning: $HARNESS calls the model from inside the task container, through Harbor's" >&2
    echo "  network proxy, which drops any answer that takes more than 15 seconds without" >&2
    echo "  streaming. A local model is usually slower than that. Use terminus-2 (the default)," >&2
    echo "  which calls the model from this machine." >&2
    ;;
esac

# Harbor reports anonymous usage statistics unless told not to. Off here by
# default; set HARBOR_TELEMETRY=on to send them.
export HARBOR_TELEMETRY=${HARBOR_TELEMETRY:-off}

# One model serves one request at a time, so run one trial at a time. Local
# models are slow, so the agent gets the task's full time limit (15 minutes for
# most tasks); pass --agent-timeout-multiplier to change it. Later flags win.
# A sleeping laptop keeps no time limit honestly: the clock runs on while nothing works, and
# trials end as time-outs. On macOS, keep the machine awake for as long as the run lasts.
AWAKE=()
command -v caffeinate >/dev/null 2>&1 && AWAKE=(caffeinate -i)
OLLAMA_KEY=ollama exec ${AWAKE[@]+"${AWAKE[@]}"} uvx harbor@0.30.0 run \
  -p tasks -a "$HARNESS" -m "openai/$MODEL" \
  --base-url "$BASE_URL" --api-key-name OLLAMA_KEY \
  -o jobs -n 1 --agent-timeout-multiplier 1.0 -y \
  ${EXTRA[@]+"${EXTRA[@]}"} "$@"
