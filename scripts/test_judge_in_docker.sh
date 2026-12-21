#!/bin/bash
# Run the judge's tests as root inside a container, where its isolation is real.
# The tests that try to read the hidden tests, forge the reward and kill the
# judge only run here.
#
#   scripts/test_judge_in_docker.sh [image]
#
# The default image has PyTorch and NumPy, so tensors are covered too. Build it
# once with:  docker build -t pretrain-kit-base-torch:warm - < shared/base-torch.Dockerfile
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${1:-pretrain-kit-base-torch:warm}
exec docker run --rm -v "$PWD/shared:/work/shared:ro" -v "$PWD/tests/test_judge.py:/work/tests/test_judge.py:ro" \
  -w /work "$IMAGE" python -m pytest tests/test_judge.py -q -p no:cacheprovider
