#!/bin/bash
# A research lab: a small pretraining codebase with an open-source coding agent
# in it, running on an open-weight model.
#
#   scripts/lab.sh setup                  install the agent (OpenCode, pinned) for this user
#   scripts/lab.sh new ~/my-lab           make a lab: the code, the skills, ptk, the agent's config
#   scripts/lab.sh open ~/my-lab          talk to the agent in the lab
#   scripts/lab.sh ask ~/my-lab "..."     give it one piece of work and wait for the answer
#
# The model is NVIDIA's hosted Nemotron 3.5 Super unless LAB_MODEL names another
# (provider/model, as OpenCode writes it). The key is read from NVIDIA_API_KEY, or
# from that one line of .env at the top of this repository; it is never written
# into the lab.
#
# What the agent may do. In `open` it asks before any shell command other than
# running the lab's own tools (bin/py, bin/ptk) and reading files, and it may not
# touch files outside the lab. `ask` waits for no one, so it refuses whatever would
# need a question, unless LAB_AUTO=1 lets it run every command that the lab's config
# does not deny. The agent runs as you, on this machine, with no sandbox: the
# deny rules are a seat belt, not a wall. For unattended work on anything you
# care about, run the lab in a container or a spare machine.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPENCODE_VERSION=2.6.7
CACHE="${LAB_CACHE:-$HOME/.cache/pretrain-kit/opencode}"
MODEL="${LAB_MODEL:-nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b}"

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

find_opencode() {
  if [ -n "${LAB_OPENCODE:-}" ]; then echo "$LAB_OPENCODE"; return; fi
  local found
  found=$(ls "$CACHE"/node_modules/@opencode/cli-*/bin/opencode 2>/dev/null | head -1 || true)
  if [ -n "$found" ]; then echo "$found"; return; fi
  if command -v opencode >/dev/null 2>&1; then command -v opencode; return; fi
  echo "OpenCode is not installed. Run: scripts/lab.sh setup" >&2
  exit 1
}

load_key() {
  if [ -z "${NVIDIA_API_KEY:-}" ] && [ -f "$ROOT/.env" ]; then
    local value
    value=$(sed -n 's/^NVIDIA_API_KEY=//p' "$ROOT/.env" | tail -1)
    value=${value%\"}; value=${value#\"}
    [ -n "$value" ] && export NVIDIA_API_KEY="$value"
  fi
  case "$MODEL" in
    nvidia/*)
      if [ -z "${NVIDIA_API_KEY:-}" ]; then
        echo "NVIDIA_API_KEY is not set. Add a line NVIDIA_API_KEY=... to $ROOT/.env (git ignores it)." >&2
        exit 1
      fi ;;
  esac
}

lab_dir() {
  [ $# -ge 1 ] || usage
  if [ ! -f "$1/AGENTS.md" ] || [ ! -d "$1/lab" ]; then
    echo "$1 is not a lab. Make one with: scripts/lab.sh new $1" >&2
    exit 1
  fi
  (cd "$1" && pwd)
}

[ $# -ge 1 ] || usage
COMMAND=$1
shift

case "$COMMAND" in
  setup)
    command -v npm >/dev/null 2>&1 || { echo "npm is needed to install OpenCode (Node.js 22 or later)" >&2; exit 1; }
    mkdir -p "$CACHE"
    # The package's own install script only links the binary for this machine; the
    # binary is used from where npm put it, so no install script has to run.
    npm install --prefix "$CACHE" --no-fund --no-audit --ignore-scripts "@opencode/cli@$OPENCODE_VERSION" >/dev/null
    "$(find_opencode)" --version
    ;;

  new)
    [ $# -ge 1 ] || usage
    TARGET=$1
    if [ -e "$TARGET" ] && [ -n "$(ls -A "$TARGET" 2>/dev/null)" ]; then
      echo "$TARGET exists and is not empty" >&2
      exit 1
    fi
    mkdir -p "$TARGET"
    TARGET="$(cd "$TARGET" && pwd)"
    # The code, without anything a run left behind.
    (cd "$ROOT/workspace" && tar cf - --exclude .ptk --exclude __pycache__ --exclude '*.pyc' .) | (cd "$TARGET" && tar xf -)
    python3 "$ROOT/scripts/install_pack.py" "$TARGET" >/dev/null
    sed "s|@MODEL@|$MODEL|" "$ROOT/workspace/opencode.template.jsonc" > "$TARGET/opencode.jsonc"
    rm -f "$TARGET/opencode.template.jsonc"
    (
      cd "$TARGET"
      # What every comparison rests on: scoring, the corpus and its split.
      bin/ptk guard add lab/evaluate.py lab/data.py >/dev/null
      if command -v git >/dev/null 2>&1 && [ ! -d .git ]; then
        git init -q
        git add -A
        # The lab is yours: your git identity if you have one, a placeholder if not.
        if git config user.email >/dev/null 2>&1; then
          git commit -q -m "A new lab from pretrain-kit"
        else
          git -c user.name=lab -c user.email=lab@localhost commit -q -m "A new lab from pretrain-kit"
        fi
      fi
    )
    echo "lab ready: $TARGET"
    echo "  cd $TARGET && bin/py -m lab.train        # the baseline, about half a minute"
    echo "  $0 open $TARGET                          # talk to the agent"
    ;;

  open)
    LAB="$(lab_dir "$@")"
    load_key
    cd "$LAB"
    exec "$(find_opencode)" --standalone
    ;;

  ask)
    LAB="$(lab_dir "$@")"
    shift
    [ $# -ge 1 ] || usage
    load_key
    cd "$LAB"
    AUTO=()
    [ "${LAB_AUTO:-0}" = "1" ] && AUTO=(--auto)
    exec "$(find_opencode)" run --standalone --model "$MODEL" ${AUTO[@]+"${AUTO[@]}"} "$@"
    ;;

  *) usage ;;
esac
