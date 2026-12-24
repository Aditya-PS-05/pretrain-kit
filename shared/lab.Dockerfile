# The image scripts/lab.sh runs the agent in when LAB_SANDBOX=docker.
#   docker build -t pretrain-kit-base-torch:warm - < shared/base-torch.Dockerfile
#   docker build -t pretrain-kit-lab:2.6.7 --build-arg OPENCODE_VERSION=2.6.7 - < shared/lab.Dockerfile
# (scripts/lab.sh build does both.) Python, torch and numpy come from the base
# image, pinned by hash there. Added here: git, and the agent's Linux binary.
ARG BASE=pretrain-kit-base-torch:warm
FROM node:22-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS agent
ARG OPENCODE_VERSION=2.6.7
# The package's install script only links the binary. npm fetches more than one Linux build
# (glibc, musl, older CPUs); the first that runs here is the one copied.
RUN npm install --prefix /opt/agent --no-fund --no-audit --ignore-scripts "@opencode/cli@${OPENCODE_VERSION}" \
 && for built in /opt/agent/node_modules/@opencode/cli-linux-*/bin/opencode; do \
      if "$built" --version >/dev/null 2>&1; then cp "$built" /opt/opencode; break; fi; \
    done \
 && /opt/opencode --version

FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=agent /opt/opencode /usr/local/bin/opencode
# bin/py uses this Python as it is: nothing is installed when a run starts.
ENV LAB_PYTHON=/usr/local/bin/python3 HOME=/home/agent \
    GIT_AUTHOR_NAME=lab GIT_AUTHOR_EMAIL=lab@localhost GIT_COMMITTER_NAME=lab GIT_COMMITTER_EMAIL=lab@localhost
RUN mkdir -p /home/agent /lab && chmod 1777 /home/agent
WORKDIR /lab
