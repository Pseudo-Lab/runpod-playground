#!/bin/sh
# One-time Pod setup. Run from the project folder after copying it to the Pod:
#   cd /workspace/runpod-llm-serving && sh deploy/pod/setup_pod.sh
# Add --with-lm-eval to also install the KoBEST tools (not needed from round 3 on).
#
# What it does, in order:
#   1. Records the machine (GPU, driver, CPU and memory limits, disk) to /workspace/logs/machine.txt
#   2. Checks the load test data is present and matches the pinned checksum
#   3. Installs uv and vLLM 0.26.0 into /opt/vllm-env (skipped if already installed)
#   4. Optionally installs lm-evaluation-harness 0.4.13 into /opt/lm-eval-env
#   5. Creates the server API key file /workspace/.vllm_key (kept if it already exists)
#   6. Checks vLLM, PyTorch and CUDA load
# Safe to run again.
set -eu

VLLM_VERSION="0.26.0"
LM_EVAL_VERSION="0.4.13"
DATA_SHA256="50b9eea17cc3aeaf0ef409a197e299078461f1c21eb4ec9eec2ece77b2be3160"
LOG_DIR="/workspace/logs"
WITH_LM_EVAL=0
[ "${1:-}" = "--with-lm-eval" ] && WITH_LM_EVAL=1

step() { printf '\n== %s\n' "$1"; }

[ -f configs/experiment.toml ] || { echo "Run this from the project folder (configs/experiment.toml not found)." >&2; exit 1; }
mkdir -p "$LOG_DIR"

step "1/6 Machine"
{
  date -u +"recorded %Y-%m-%dT%H:%M:%SZ"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "cpu limit (cgroup cpu.max): $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unknown)"
  echo "memory limit bytes (cgroup memory.max): $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo unknown)"
  echo "cpu model: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
  df -h /workspace | tail -1
} | tee "$LOG_DIR/machine.txt"

step "2/6 Load test data"
ACTUAL="$(sha256sum dataset/sharegpt_ko.json 2>/dev/null | cut -d' ' -f1 || true)"
if [ "$ACTUAL" != "$DATA_SHA256" ]; then
  echo "dataset/sharegpt_ko.json is missing or differs from the pinned file. Copy it from your computer or run dataset/download.sh." >&2
  exit 1
fi
echo "OK: sharegpt_ko.json checksum matches"
[ -f dataset/quality-eval/questions.jsonl ] && echo "OK: quality-eval questions present"

step "3/6 vLLM ${VLLM_VERSION}"
command -v uv >/dev/null 2>&1 || pip install --quiet uv
if [ -x /opt/vllm-env/bin/python ] && /opt/vllm-env/bin/python -c "import vllm, sys; sys.exit(vllm.__version__ != '${VLLM_VERSION}')" 2>/dev/null; then
  echo "already installed"
else
  uv venv /opt/vllm-env --python 3.12
  VIRTUAL_ENV=/opt/vllm-env uv pip install "vllm==${VLLM_VERSION}"
fi

step "4/6 lm-evaluation-harness"
if [ "$WITH_LM_EVAL" -eq 1 ]; then
  if [ -x /opt/lm-eval-env/bin/lm_eval ]; then
    echo "already installed"
  else
    uv venv /opt/lm-eval-env --python 3.12
    VIRTUAL_ENV=/opt/lm-eval-env uv pip install "lm-eval[api]==${LM_EVAL_VERSION}" transformers sentencepiece
  fi
else
  echo "skipped (add --with-lm-eval to install)"
fi

step "5/6 Server API key"
if [ -s /workspace/.vllm_key ]; then
  echo "kept existing /workspace/.vllm_key"
else
  openssl rand -hex 16 > /workspace/.vllm_key
  chmod 600 /workspace/.vllm_key
  echo "created /workspace/.vllm_key"
fi

step "6/6 Check"
/opt/vllm-env/bin/python -c "import vllm, torch; print('vllm', vllm.__version__); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu available', torch.cuda.is_available())" \
  | tee "$LOG_DIR/versions.txt"

cat <<'EOF'

Setup done. In each new terminal, load the environment with:
  source /opt/vllm-env/bin/activate
  cd /workspace/runpod-llm-serving
  export VLLM_API_KEY=$(cat /workspace/.vllm_key) OPENAI_API_KEY=$(cat /workspace/.vllm_key)
  export HF_HOME=/workspace/hf VLLM_USE_FLASHINFER_SAMPLER=0
EOF
