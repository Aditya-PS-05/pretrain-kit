#!/bin/bash
# Make a copy of a local Ollama model that loads with a larger context window.
#
#   scripts/ollama_context.sh qwen3.5:9b            # creates qwen3.5:9b-ctx32k
#   scripts/ollama_context.sh qwen3.5:9b 16384      # creates qwen3.5:9b-ctx16k
#
# Why: Ollama loads models with a small context (4096 tokens on most laptops)
# whatever the model supports, and silently cuts longer prompts. An agent's
# prompt passes that after one or two steps, so the model loses its instructions.
#
# The copy shares the original's weights, so it costs no extra disk space.
# Remove it with: ollama rm <name>. A larger context needs more memory: check
# the SIZE column of `ollama ps` after the first request.
set -euo pipefail
model=${1:?usage: scripts/ollama_context.sh <ollama-model> [context-tokens, default 32768]}
tokens=${2:-32768}
case "$tokens" in ''|*[!0-9]*) echo "context must be a whole number of tokens" >&2; exit 2 ;; esac
case "$model" in *:*) base=$model ;; *) base=$model:latest ;; esac
# Without a local copy, `ollama create` would download the model from the internet.
if ! ollama show "$model" >/dev/null 2>&1; then
    echo "no local model named $model (see: ollama list)" >&2
    exit 1
fi
name="${base}-ctx$((tokens / 1024))k"
modelfile=$(mktemp)
log=$(mktemp)
trap 'rm -f "$modelfile" "$log"' EXIT
printf 'FROM %s\nPARAMETER num_ctx %d\n' "$model" "$tokens" > "$modelfile"
if ! ollama create "$name" -f "$modelfile" >"$log" 2>&1; then
    # Show the error line without the progress animation around it.
    error=$(grep -ao 'Error: [^[:cntrl:]]*' "$log" | tail -1 || true)
    echo "${error:-ollama create failed}" >&2
    exit 1
fi
echo "$name"
