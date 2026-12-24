#!/bin/bash
# Run the task suite against a model behind a hosted, OpenAI-compatible API.
#
#   scripts/run_hosted.sh <provider> <model-id> [extra harbor arguments]
#
#   scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b
#   scripts/run_hosted.sh nvidia <model-id> -i 'bpe-*'              # only matching tasks
#   scripts/run_hosted.sh nvidia <model-id> --skill pack/skills     # with the skills pack
#   scripts/run_hosted.sh openrouter <model-id>:free -k 3           # three attempts per task
#
# Providers and the variable each reads its key from:
#   nvidia      NVIDIA_API_KEY      https://integrate.api.nvidia.com/v1
#   openrouter  OPENROUTER_API_KEY  https://openrouter.ai/api/v1
#   groq        GROQ_API_KEY        https://api.groq.com/openai/v1
#   custom      HOSTED_API_KEY      the URL in HOSTED_BASE_URL
#
# Put the key in .env at the top of this repository, one NAME=value per line.
# Git ignores that file. The key is never printed, and after the run this
# script checks that it did not end up in the results.
#
# The harness is terminus-2, which calls the model from this machine, through
# scripts/stream_proxy.py so that long answers are not cut off (PTK_STREAM=0
# turns that off). Set PTK_HARNESS to use another one; those run inside the
# task container.
# Results go to jobs/. Summarise them with: python3 scripts/scoreboard.py jobs/<job name>
set -euo pipefail

if [ $# -lt 2 ]; then
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"
  exit 2
fi

PROVIDER=$1
MODEL=$2
shift 2

cd "$(dirname "$0")/.."

case "$PROVIDER" in
  nvidia)     KEY_NAME=NVIDIA_API_KEY;     BASE_URL=https://integrate.api.nvidia.com/v1 ;;
  openrouter) KEY_NAME=OPENROUTER_API_KEY; BASE_URL=https://openrouter.ai/api/v1 ;;
  groq)       KEY_NAME=GROQ_API_KEY;       BASE_URL=https://api.groq.com/openai/v1 ;;
  custom)     KEY_NAME=HOSTED_API_KEY;     BASE_URL=${HOSTED_BASE_URL:-} ;;
  *) echo "unknown provider '$PROVIDER': use nvidia, openrouter, groq or custom" >&2; exit 2 ;;
esac
if [ -z "$BASE_URL" ]; then
  echo "provider 'custom' needs HOSTED_BASE_URL, for example https://example.com/v1" >&2
  exit 2
fi

# Read the one key this run needs from .env, unless the environment already has it.
# Reading only that line keeps whatever else .env holds out of this process.
if [ -z "${!KEY_NAME:-}" ] && [ -f .env ]; then
  VALUE=$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}${KEY_NAME}=//p" .env | tail -1 | tr -d '\r')
  case "$VALUE" in
    \"*\"*) VALUE=${VALUE#\"}; VALUE=${VALUE%%\"*} ;;
    \'*\'*) VALUE=${VALUE#\'}; VALUE=${VALUE%%\'*} ;;
    *) VALUE=${VALUE%%[[:space:]]#*}                               # a comment after the value
       VALUE=${VALUE%"${VALUE##*[![:space:]]}"} ;;                 # spaces after it
  esac
  [ -n "$VALUE" ] && export "$KEY_NAME=$VALUE"
  unset VALUE
fi
if [ -z "${!KEY_NAME:-}" ]; then
  echo "$KEY_NAME is not set. Add a line $KEY_NAME=... to .env (git ignores it)." >&2
  exit 1
fi

# LiteLLM does not know most hosted open-weight models. Without limits terminus-2
# assumes a million tokens of context and never summarises. These are safe for
# models with a context of 128k or more; set PTK_CONTEXT for a smaller one.
CONTEXT=${PTK_CONTEXT:-108000}
OUTPUT=${PTK_MAX_OUTPUT:-8000}
INFO="\"max_input_tokens\": $(( CONTEXT - OUTPUT )), \"max_output_tokens\": $OUTPUT, \"input_cost_per_token\": 0, \"output_cost_per_token\": 0, \"cache_read_input_token_cost\": 0, \"cache_creation_input_token_cost\": 0"

HARNESS=${PTK_HARNESS:-terminus-2}
EXTRA=()
case "$HARNESS" in
  terminus*) EXTRA+=(--ak "model_info={$INFO}") ;;
  mini-swe-agent) EXTRA+=(--ak "litellm_model_registry={\"openai/$MODEL\": {$INFO, \"litellm_provider\": \"openai\", \"mode\": \"chat\"}}") ;;
esac
# terminus-2 waits for each whole answer with no limit of its own, so one request
# the endpoint queues or drops can use up a trial's whole time. PTK_REQUEST_TIMEOUT
# (seconds) ends such a request so that it is sent again, up to three times. It also
# ends a slow answer that would have arrived, so set it well above the longest
# answer the endpoint gives; unset, there is no limit.
if [ -n "${PTK_REQUEST_TIMEOUT:-}" ]; then
  case "$HARNESS" in
    terminus*) EXTRA+=(--ak "llm_call_kwargs={\"timeout\": $PTK_REQUEST_TIMEOUT}") ;;
    *) echo "warning: PTK_REQUEST_TIMEOUT only applies to terminus-2; ignored for $HARNESS" >&2 ;;
  esac
fi
case "$HARNESS" in
  terminus*) ;;
  *)
    echo "warning: $HARNESS calls the model from inside the task container, through Harbor's" >&2
    echo "  network proxy, which (in Harbor 0.30.0) drops an answer that takes more than 15" >&2
    echo "  seconds without streaming. Slow or reasoning models fail this way." >&2
    ;;
esac

# terminus-2 does not stream, and some endpoints close a request that has sent
# nothing for a few minutes (NVIDIA: 340 seconds, December 2026), so a model that
# thinks for longer can never answer. scripts/stream_proxy.py asks for a stream on
# the harness's behalf. It also keeps the provider's key away from the harness,
# which is given a key made up for this run. PTK_STREAM=0 calls the provider directly.
PROXY_PID=""
PROXY_LOG=""
PROVIDER_KEY_NAME=$KEY_NAME
PROVIDER_KEY_VALUE=${!KEY_NAME}
STATUS=0

# Runs however the script ends, Ctrl-C included: an interrupted run leaves result files too.
finish() {
  [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null || true
  [ -n "$PROXY_LOG" ] && rm -f "$PROXY_LOG"
  # The key must not be in anything this run wrote. Searching by the key's value
  # and printing only file names keeps it out of the terminal.
  local leaks
  leaks=$(grep -rlF -- "$PROVIDER_KEY_VALUE" jobs 2>/dev/null || true)
  if [ -n "$leaks" ]; then
    echo "error: the API key appears in these result files. Delete them before sharing jobs/," >&2
    echo "  and replace the key:" >&2
    echo "$leaks" >&2
    STATUS=1
  fi
  trap - EXIT
  exit "$STATUS"
}
RUN_PID=""
stop_run() {        # $1: the status to end with. Stops the harness, then leaves through finish.
  STATUS=$1
  [ -n "$RUN_PID" ] && kill "$RUN_PID" 2>/dev/null || true
  exit "$STATUS"
}
trap finish EXIT
trap 'stop_run 130' INT
trap 'stop_run 143' TERM
case "$HARNESS" in
  terminus*)
    if [ "${PTK_STREAM:-1}" != "0" ]; then
      PROXY_LOG=$(mktemp)
      PTK_PROXY_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
      export PTK_PROXY_KEY
      python3 scripts/stream_proxy.py --upstream "$BASE_URL" --key-env "$KEY_NAME" --exit-with-parent \
        --idle-timeout "${PTK_IDLE_TIMEOUT:-600}" > "$PROXY_LOG" 2>&1 &
      PROXY_PID=$!
      for _ in $(seq 50); do
        grep -q '^listening on ' "$PROXY_LOG" 2>/dev/null && break
        kill -0 "$PROXY_PID" 2>/dev/null || break
        sleep 0.1
      done
      PROXY_URL=$(sed -n 's/^listening on //p' "$PROXY_LOG" | head -1)
      if [ -z "$PROXY_URL" ]; then
        echo "the streaming proxy did not start:" >&2; cat "$PROXY_LOG" >&2; STATUS=1; exit 1
      fi
      BASE_URL=$PROXY_URL/v1
      KEY_NAME=PTK_PROXY_KEY
      # The proxy has the provider's key; the harness and everything it starts do not need it.
      export -n "$PROVIDER_KEY_NAME"
      echo "streaming through $PROXY_URL" >&2
    fi
    ;;
esac

# A job name that says what ran, unless the caller gave one.
NAMED=0
for ARG in "$@"; do
  case "$ARG" in --job-name|--job-name=*) NAMED=1 ;; esac
done
JOB_ARGS=()
if [ "$NAMED" -eq 0 ]; then
  JOB=$(printf '%s-%s-%s' "$PROVIDER" "${MODEL##*/}" "$(date +%Y%m%d-%H%M)" | tr -c 'A-Za-z0-9._\n-' '-')
  JOB_ARGS=(--job-name "$JOB")
  echo "job: jobs/$JOB" >&2
fi

export HARBOR_TELEMETRY=${HARBOR_TELEMETRY:-off}

AWAKE=()
command -v caffeinate >/dev/null 2>&1 && AWAKE=(caffeinate -i)

# Two trials at a time: free tiers limit requests per minute, and each trial
# also runs a container on this machine. Later flags win, so -n 4 overrides.
# In the background and waited for, so that a signal to this script is acted on at once
# and not only when the run has ended.
${AWAKE[@]+"${AWAKE[@]}"} uvx harbor@0.30.0 run \
  -p tasks -a "$HARNESS" -m "openai/$MODEL" \
  --base-url "$BASE_URL" --api-key-name "$KEY_NAME" \
  -o jobs -n 2 -y \
  ${EXTRA[@]+"${EXTRA[@]}"} ${JOB_ARGS[@]+"${JOB_ARGS[@]}"} "$@" &
RUN_PID=$!
wait "$RUN_PID" || STATUS=$?
RUN_PID=""

exit "$STATUS"
