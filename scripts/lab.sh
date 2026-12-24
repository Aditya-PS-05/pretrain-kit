#!/bin/bash
# A research lab: a small pretraining codebase with an open-source coding agent
# in it, running on an open-weight model.
#
#   scripts/lab.sh setup                  install the agent (OpenCode, pinned) for this user
#   scripts/lab.sh new ~/my-lab           make a lab: the code, the skills, ptk, the agent's config
#   scripts/lab.sh open ~/my-lab          talk to the agent in the lab
#   scripts/lab.sh ask ~/my-lab "..."     give it one piece of work and wait for the answer
#   scripts/lab.sh ask ~/my-lab --continue "..."     the same, carrying on its last session
#   scripts/lab.sh data ~/my-lab <name>   download a public text corpus into the lab (no name: list them)
#   scripts/lab.sh build                  build the container image for LAB_SANDBOX=docker
#
# LAB_SANDBOX=docker runs `open` and `ask` in a container that holds the lab's
# folder and nothing else of this machine: not your home folder, not your other
# projects, no credentials but the model's key. Use it whenever LAB_AUTO=1 is set.
# The container can still reach the network (the model is out there), so what
# is in the lab, and the key, can still be sent anywhere by an agent told to.
# What the agent wrote stays in the lab: look at `git status` and `git diff`
# there before you run the lab's code outside the container.
#
# The model. `new` writes it into the lab's opencode.jsonc: NVIDIA's hosted
# Nemotron 3.5 Super, or LAB_MODEL (provider/model, as OpenCode writes it). After
# that the lab's file decides, for `open` and `ask` alike; edit it to change model.
# The key is the provider's: NVIDIA_API_KEY for nvidia/..., OPENROUTER_API_KEY for
# openrouter/..., GROQ_API_KEY for groq/..., none for a local ollama/... model
# (LAB_KEY_NAME names it for any other provider). It is read from the environment,
# or from that one line of .env at the top of this repository. It is never
# written into the lab, and the lab's own tools (bin/py, bin/ptk) drop it before
# they run anything.
#
# What the agent may do: see the lab's opencode.jsonc. In short it may read and
# edit the lab's files and run the lab's training and comparison commands; other
# shell commands are asked about in `open` and refused in `ask`, unless
# LAB_AUTO=1, which lets `ask` (not `open`) run every command the rules do not deny. The agent
# runs as you, on this machine, with no sandbox, and it can edit code that it is
# then allowed to run: the rules stop accidents, not intent. Read SECURITY.md
# before LAB_AUTO=1 without LAB_SANDBOX=docker on a machine you care about.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
START="$PWD"
OPENCODE_VERSION=2.6.7
DEFAULT_MODEL="nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b"

usage() { awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0" >&2; exit 2; }
die() { echo "lab.sh: $*" >&2; exit 1; }

absolute() {        # a path as given on the command line, made absolute from where we started
  case "$1" in /*) echo "$1" ;; *) echo "$START/$1" ;; esac
}

CACHE="$(absolute "${LAB_CACHE:-$HOME/.cache/pretrain-kit/opencode}")"
IMAGE="${LAB_IMAGE:-pretrain-kit-lab:$OPENCODE_VERSION}"
SANDBOX="${LAB_SANDBOX:-none}"
KEY_NAME=""
case "$SANDBOX" in none|docker) ;; *) die "LAB_SANDBOX is '$SANDBOX': use docker, or leave it unset" ;; esac

# Start the agent, here or in a container. Arguments are OpenCode's own.
run_agent() {
  if [ "$SANDBOX" = none ]; then
    (cd "$LAB" && exec "$OPENCODE" "$@")
    return
  fi
  command -v docker >/dev/null 2>&1 || die "LAB_SANDBOX=docker needs Docker"
  case "$MODEL" in
    ollama/*|lmstudio/*) die "a model served on this machine ($MODEL) cannot be reached from the container. Run without LAB_SANDBOX, or use a hosted model." ;;
  esac
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "the image $IMAGE is not built. Run: scripts/lab.sh build"
  # The agent's own sessions and settings, kept per lab so that --continue works. Not in the lab,
  # so that nothing of the agent's state is committed or read back as part of the project.
  local state terminal=() keys=() fixed=() item
  state="$(dirname "$CACHE")/sandbox/$(printf '%s' "$LAB" | cksum | tr -d ' \t')"
  mkdir -p "$state"
  if [ -t 0 ] && [ -t 1 ]; then terminal=(-it); fi
  # Only the name of the key is on the command line; docker takes its value from the environment.
  [ -n "$KEY_NAME" ] && keys=(-e "$KEY_NAME")
  # What the agent's rules say is not its to change is mounted read-only, so that nothing it
  # does in the container can alter what later runs on this machine as you: the lab's tools,
  # its own rules, the packages, and git's hooks and settings.
  for item in bin .agents opencode.jsonc AGENTS.md requirements.txt .git/hooks .git/config; do
    [ -e "$LAB/$item" ] && fixed+=(-v "$LAB/$item:/lab/$item:ro")
  done
  docker run --rm --init ${terminal[@]+"${terminal[@]}"} \
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
    --pids-limit "${LAB_PIDS:-1024}" --memory "${LAB_MEMORY:-6g}" \
    --read-only --tmpfs /tmp:exec,mode=1777 \
    -v "$LAB":/lab ${fixed[@]+"${fixed[@]}"} -v "$state":/home/agent -w /lab \
    ${keys[@]+"${keys[@]}"} -e TERM="${TERM:-xterm-256color}" \
    "$IMAGE" opencode "$@"
}

find_opencode() {
  if [ -n "${LAB_OPENCODE:-}" ]; then
    local given
    given="$(absolute "$LAB_OPENCODE")"
    [ -x "$given" ] || die "LAB_OPENCODE is $LAB_OPENCODE, which is not a program"
    echo "$given"
    return
  fi
  local os arch found
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  arch="$(uname -m)"
  case "$arch" in aarch64) arch=arm64 ;; x86_64) arch=x64 ;; esac
  for found in "$CACHE/node_modules/@opencode/cli-$os-$arch/bin/opencode" \
               "$CACHE"/node_modules/@opencode/cli-"$os"-"$arch"*/bin/opencode; do
    if [ -x "$found" ]; then echo "$found"; return; fi
  done
  if command -v opencode >/dev/null 2>&1; then
    # The lab's rules were written for, and tried on, one version.
    case "$(opencode --version 2>/dev/null)" in
      *"$OPENCODE_VERSION"*) ;;
      *) echo "lab.sh: using the opencode on your PATH, which is not version $OPENCODE_VERSION. The lab's permission rules were checked against that version only; scripts/lab.sh setup installs it." >&2 ;;
    esac
    command -v opencode
    return
  fi
  die "OpenCode is not installed. Run: scripts/lab.sh setup"
}

lab_model() {       # the model a lab's opencode.jsonc names
  python3 - "$1/opencode.jsonc" <<'PY'
import json, re, sys
text = open(sys.argv[1], encoding="utf-8").read()
# JSON with comments: drop lines that are only a comment, then the model is whatever JSON says it is.
plain = re.sub(r"^\s*//.*$", "", text, flags=re.M)
try:
    model = json.loads(plain).get("model", "")
except ValueError:
    # Comments after a value, or a trailing comma: fall back to the first line that sets it.
    found = re.search(r'^\s*"model"\s*:\s*("(?:[^"\\\\]|\\\\.)*")', plain, re.M)
    model = json.loads(found.group(1)) if found else ""
print(model if isinstance(model, str) else "")
PY
}

key_name() {        # $1: a model. Prints the name of the variable holding its provider's key, or nothing.
  if [ -n "${LAB_KEY_NAME:-}" ]; then echo "$LAB_KEY_NAME"; return; fi
  case "$1" in
    nvidia/*)     echo NVIDIA_API_KEY ;;
    openrouter/*) echo OPENROUTER_API_KEY ;;
    groq/*)       echo GROQ_API_KEY ;;
    *)            echo "" ;;            # a local server (ollama/...), or a provider OpenCode is already signed in to
  esac
}

load_key() {        # $1: the model that will run. Sets KEY_NAME, and exports the key if .env holds it.
  KEY_NAME="$(key_name "$1")"
  [ -n "$KEY_NAME" ] || return 0
  case "$KEY_NAME" in *[!A-Za-z0-9_]*|[0-9]*) die "LAB_KEY_NAME must be the name of a variable" ;; esac
  if [ -z "${!KEY_NAME:-}" ] && [ -f "$ROOT/.env" ]; then
    local value
    value="$(sed -n "s/^[[:space:]]*\\(export[[:space:]]\\{1,\\}\\)\\{0,1\\}${KEY_NAME}=//p" "$ROOT/.env" | tail -1 | tr -d '\r')"
    case "$value" in
      \"*\"*) value="${value#\"}"; value="${value%%\"*}" ;;
      \'*\'*) value="${value#\'}"; value="${value%%\'*}" ;;
      *) value="${value%%[[:space:]]#*}"                              # a comment after the value
         value="${value%"${value##*[![:space:]]}"}" ;;                # spaces after it
    esac
    [ -n "$value" ] && export "$KEY_NAME=$value"
  fi
  [ -n "${!KEY_NAME:-}" ] || die "$KEY_NAME is not set. Add a line $KEY_NAME=... to $ROOT/.env (git ignores it)."
}

lab_dir() {         # sets LAB to the absolute path of a finished lab
  [ $# -ge 1 ] || usage
  local dir="$1"
  if [ ! -f "$dir/AGENTS.md" ] || [ ! -d "$dir/lab" ] || [ ! -s "$dir/opencode.jsonc" ] || [ ! -f "$dir/.ptk/guard.json" ]; then
    die "$dir is not a lab, or was not finished. Make one with: scripts/lab.sh new <an empty or new folder>"
  fi
  LAB="$(cd "$dir" && pwd)"
}

check_no_key() {    # after a run: the key must not have reached any file of the lab
  [ -n "${KEY_NAME:-}" ] || return 0
  local key="${!KEY_NAME:-}" hits
  [ "${#key}" -ge 16 ] || return 0      # too short to search for without false alarms
  # The working files, and what has been committed (objects are compressed, so git does that search).
  hits="$(grep -rlF --exclude-dir=.git -- "$key" "$LAB" 2>/dev/null || true)"
  if [ -z "$hits" ] && [ -d "$LAB/.git" ] && command -v git >/dev/null 2>&1; then
    hits="$(git -C "$LAB" log --all --oneline -S"$key" 2>/dev/null | sed 's/^/a commit: /' || true)"
  fi
  if [ -n "$hits" ]; then
    echo "lab.sh: THE API KEY IS IN THESE FILES OF THE LAB. Delete them (and the commits holding them), then make a new key:" >&2
    echo "$hits" >&2
    return 1
  fi
}

check_fixed_files() {   # after a run: say so if what is not the agent's to change was changed
  [ -d "$LAB/.git" ] && command -v git >/dev/null 2>&1 || return 0
  local changed hooks
  changed="$(git -C "$LAB" status --porcelain -- opencode.jsonc bin .agents AGENTS.md requirements.txt \
             lab/evaluate.py lab/data.py lab/tokenizer.py 2>/dev/null || true)"
  hooks="$(find "$LAB/.git/hooks" -type f ! -name '*.sample' 2>/dev/null || true)"
  if [ -n "$changed" ] || [ -n "$hooks" ]; then
    echo "lab.sh: files that are not the agent's to change differ from the last commit, or git hooks were added." >&2
    echo "Look at them before running anything in this lab outside a container:" >&2
    [ -n "$changed" ] && echo "$changed" >&2
    [ -n "$hooks" ] && echo "$hooks" >&2
  fi
  return 0
}

after_run() {       # $1: the agent's exit status
  local status="$1"
  check_fixed_files
  check_no_key || status=1
  exit "$status"
}

[ $# -ge 1 ] || usage
COMMAND=$1
shift

case "$COMMAND" in
  setup)
    command -v npm >/dev/null 2>&1 || die "npm is needed to install OpenCode (Node.js 22 or later)"
    mkdir -p "$CACHE"
    # The package's own install script only links the binary for this machine; the
    # binary is used from where npm put it, so no install script has to run.
    npm install --prefix "$CACHE" --no-fund --no-audit --ignore-scripts "@opencode/cli@$OPENCODE_VERSION" >/dev/null
    "$(find_opencode)" --version
    ;;

  data)
    # Download a public corpus into a lab's data/ folder (git ignores it). A step for you, not the
    # agent: its rules deny downloads.
    if [ $# -lt 1 ]; then
      python3 "$ROOT/scripts/fetch_corpus.py" --list
      echo "usage: scripts/lab.sh data <lab folder> <name>" >&2
      exit 2
    fi
    lab_dir "$1"
    if [ $# -lt 2 ]; then
      python3 "$ROOT/scripts/fetch_corpus.py" --list
      echo "Get one with: scripts/lab.sh data $1 <name>"
      exit 0
    fi
    [ ! -L "$LAB/data" ] || die "$LAB/data is a link: remove it, so the corpus is written into the lab"
    python3 "$ROOT/scripts/fetch_corpus.py" "$2" "$LAB/data"
    echo
    echo "Train on it:  bin/py -m lab.train --data data/$2.txt"
    [ ! -d "$LAB/configs" ] || echo "Settings for it are in configs/: bin/py -m lab.train --config configs/<file>.json"
    ;;
  build)
    command -v docker >/dev/null 2>&1 || die "building the image needs Docker"
    # Python, torch and numpy, pinned by hash; then git and the agent on top.
    docker build -q -t pretrain-kit-base-torch:warm - < "$ROOT/shared/base-torch.Dockerfile" >/dev/null
    docker build -q -t "$IMAGE" --build-arg OPENCODE_VERSION="$OPENCODE_VERSION" - < "$ROOT/shared/lab.Dockerfile" >/dev/null
    VERSION="$(docker run --rm "$IMAGE" opencode --version 2>/dev/null)" || die "the image was built, but the agent does not run in it"
    echo "built $IMAGE: $VERSION"
    ;;

  new)
    [ $# -ge 1 ] || usage
    TARGET="$(absolute "$1")"
    MODEL="${LAB_MODEL:-$DEFAULT_MODEL}"
    case "$MODEL" in
      */*) ;;
      *) die "LAB_MODEL must be provider/model, as OpenCode writes it; got: $MODEL" ;;
    esac
    TARGET="${TARGET%/}"
    case "$TARGET" in */.|*/..) die "name the folder: $1 is not a name a lab can be moved to" ;; esac
    [ ! -L "$TARGET" ] || die "$TARGET is a link: name the folder itself"
    if [ -e "$TARGET" ] && { [ ! -d "$TARGET" ] || [ -n "$(ls -A "$TARGET" 2>/dev/null)" ]; }; then
      die "$TARGET exists and is not empty"
    fi
    PARENT="$(dirname "$TARGET")"
    mkdir -p "$PARENT"
    [ -w "$PARENT" ] || die "cannot write to $PARENT"
    # Built beside the target and moved into place at the end, so a failure
    # halfway never leaves something that looks like a lab.
    BUILD="$(mktemp -d "$PARENT/.lab-new.XXXXXX")"
    trap 'rm -rf "$BUILD"' EXIT
    (cd "$ROOT/workspace" && tar cf - --exclude .ptk --exclude __pycache__ --exclude '*.pyc' \
        --exclude opencode.template.jsonc .) | (cd "$BUILD" && tar xf -)
    python3 "$ROOT/scripts/install_pack.py" "$BUILD" >/dev/null
    python3 - "$ROOT/workspace/opencode.template.jsonc" "$BUILD/opencode.jsonc" "$MODEL" <<'PY'
import json, sys
template, target, model = sys.argv[1:4]
text = open(template, encoding="utf-8").read()
assert text.count("@MODEL@") == 1, "the template must name the model once"
open(target, "w", encoding="utf-8").write(text.replace("@MODEL@", json.dumps(model)))
PY
    (
      cd "$BUILD"
      # What every comparison rests on: scoring, the corpus and its split, what a token is.
      bin/ptk guard add lab/evaluate.py lab/data.py lab/tokenizer.py >/dev/null
      if command -v git >/dev/null 2>&1; then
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
    if [ -d "$TARGET" ]; then rmdir "$TARGET" || die "could not replace the empty folder $TARGET"; fi
    mv "$BUILD" "$TARGET"
    trap - EXIT
    chmod 755 "$TARGET"
    echo "lab ready: $TARGET"
    echo "  model: $MODEL"
    echo "  cd $TARGET && bin/py -m lab.train        # the baseline, about a quarter of a minute"
    echo "  $0 open $TARGET        # talk to the agent"
    ;;

  open)
    lab_dir "$@"
    MODEL="$(lab_model "$LAB")"
    if [ -n "${LAB_MODEL:-}" ] && [ "$LAB_MODEL" != "$MODEL" ]; then
      echo "lab.sh: LAB_MODEL is ignored here. This lab's opencode.jsonc names $MODEL; edit it to change the model." >&2
    fi
    load_key "$MODEL"
    OPENCODE=opencode
    [ "$SANDBOX" = none ] && OPENCODE="$(find_opencode)"
    echo "lab.sh: $MODEL in $LAB$([ "$SANDBOX" = none ] || echo ", in a container")" >&2
    [ "${LAB_AUTO:-0}" != "1" ] || echo "lab.sh: LAB_AUTO applies to ask only; open asks you each time." >&2
    status=0
    trap 'status=130' INT          # an interrupted session is still checked
    run_agent --standalone || status=$?
    after_run "$status"
    ;;

  ask)
    lab_dir "$@"
    shift
    [ $# -ge 1 ] || usage
    MODEL="$(lab_model "$LAB")"
    [ -n "$MODEL" ] || die "$LAB/opencode.jsonc names no model"
    if [ -n "${LAB_MODEL:-}" ] && [ "$LAB_MODEL" != "$MODEL" ]; then
      echo "lab.sh: LAB_MODEL is ignored here. This lab's opencode.jsonc names $MODEL; edit it to change the model." >&2
    fi
    load_key "$MODEL"
    OPENCODE=opencode
    [ "$SANDBOX" = none ] && OPENCODE="$(find_opencode)"
    AUTO=()
    [ "${LAB_AUTO:-0}" = "1" ] && AUTO=(--auto)
    echo "lab.sh: $MODEL in $LAB$([ "$SANDBOX" = none ] || echo ", in a container")${AUTO[0]+, every command not denied is approved}" >&2
    if [ "$SANDBOX" = none ] && [ "${LAB_AUTO:-0}" = "1" ]; then
      echo "lab.sh: LAB_AUTO=1 with no sandbox: the agent runs unwatched as you, on this machine. LAB_SANDBOX=docker confines it to the lab." >&2
    fi
    status=0
    trap 'status=130' INT          # an interrupted run is still checked
    run_agent run --standalone --model "$MODEL" ${AUTO[@]+"${AUTO[@]}"} "$@" || status=$?
    after_run "$status"
    ;;

  *) usage ;;
esac
