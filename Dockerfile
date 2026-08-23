# Two images from one base: `agent` is what the policy sees during the episode,
# `judge` adds the private judge package and precomputed references.
#
#   docker build --target agent -t fused-ce-env:agent .
#   docker build --target judge -t fused-ce-env:judge .

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS base
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip git build-essential systemd util-linux \
    && rm -rf /var/lib/apt/lists/*
RUN python3.11 -m pip install --upgrade pip \
    && python3.11 -m pip install --index-url https://download.pytorch.org/whl/cu124 torch \
    && python3.11 -m pip install triton numpy pytest pynvml psutil
# Nothing that already implements a fused cross-entropy is installed on purpose:
# no liger-kernel, unsloth, cut-cross-entropy, flash-attn, xformers or apex.
RUN useradd -m -s /bin/bash agent
COPY env/workspace /workspace
RUN chown -R agent:agent /workspace
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

FROM base AS agent
# The episode runs here with no network access. The policy edits /workspace/submission.
USER agent
WORKDIR /workspace

FROM base AS judge
# Private: the judge package, its references and precomputed data. Only /workspace/submission
# is copied in from the episode container at judge time.
COPY judge /opt/env/judge
ENV JUDGE_TESTS_DIR=/workspace/tests JUDGE_DATA_DIR=/opt/env/judge/data
WORKDIR /opt/env
ENTRYPOINT ["python3.11", "-m", "judge.judge", "--submission", "/workspace/submission", "--device", "cuda"]
