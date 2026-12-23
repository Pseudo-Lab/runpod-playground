#!/bin/sh
# Starts vLLM inside the Pod. Run from the project folder.
#   Round 3 on (named condition from configs/experiment.toml): sh deploy/pod/start_vllm.sh bf16
#   Round 1 (vLLM defaults):                                   sh deploy/pod/start_vllm.sh
#   Round 2 (FP8 weights):                                     sh deploy/pod/start_vllm.sh --quantization fp8
# Arguments after the condition name, or all arguments when there is no name, go to `vllm serve` as is.
# Requires VLLM_API_KEY. Records the environment and server arguments for the experiment log.
# Conditions with an `env` table (round 4 *-prefix) need those variables set too; session.py
# sets them. Starting one by hand: VLLM_SERVER_DEV_MODE=1 sh deploy/pod/start_vllm.sh fp8-prefix
set -eu

: "${VLLM_API_KEY:?Set VLLM_API_KEY before starting the server}"

MODEL="kakaocorp/kanana-1.5-8b-instruct-2505"
LOG_DIR="${LOG_DIR:-/workspace/logs}"
export HF_HOME="${HF_HOME:-/workspace/hf}"

CONDITION=""
case "${1:-}" in
  ""|-*) ;;
  *) CONDITION="$1"; shift ;;
esac
if [ -n "$CONDITION" ]; then
  MODEL="$(PYTHONPATH=src python -m llm_serving_bench.conditions --model "$CONDITION")"
  CONDITION_ARGS="$(PYTHONPATH=src python -m llm_serving_bench.conditions "$CONDITION")"
  eval "set -- $CONDITION_ARGS \"\$@\""
fi

mkdir -p "$LOG_DIR"
python -c "import vllm, torch; print('vllm', vllm.__version__); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())" | tee "$LOG_DIR/versions.txt"
nvidia-smi | tee "$LOG_DIR/nvidia-smi.txt"
echo "condition: ${CONDITION:-(none)}" | tee "$LOG_DIR/server-args.txt"
echo "model: $MODEL" | tee -a "$LOG_DIR/server-args.txt"
echo "extra args: ${*:-(none)}" | tee -a "$LOG_DIR/server-args.txt"

exec vllm serve "$MODEL" --host 0.0.0.0 --port 8000 --api-key "$VLLM_API_KEY" "$@" > "$LOG_DIR/vllm-server.log" 2>&1
