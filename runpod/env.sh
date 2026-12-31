# Shared environment on a Runpod pod, sourced by every script in runpod/. Never prints the token.
W=/workspace/st
# Python env on local disk: /workspace is a network filesystem on some pods (slow for many small files)
VENV=/workspace/venv
df --output=fstype /workspace 2>/dev/null | tail -1 | grep -qi fuse && VENV=/root/venv
PY=$VENV/bin/python
export HF_HOME=$W/hf_cache
# The Hugging Face token comes from the Runpod secret "hf_token" (pod env HF_TOKEN={{ RUNPOD_SECRET_hf_token }}).
# Runpod gives pod env vars to PID 1 only, not to SSH shells, so read it from there without echoing it.
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p' | head -1); export HF_TOKEN
fi
export XDG_CACHE_HOME=/root/.cache/st VLLM_CACHE_ROOT=/root/.cache/st/vllm \
       TRITON_CACHE_DIR=/root/.cache/st/triton TORCHINDUCTOR_CACHE_DIR=/root/.cache/st/inductor
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=google/gemma-3-1b-it
TOKJ=$(ls $HF_HOME/hub/models--google--gemma-3-1b-it/snapshots/*/tokenizer.json 2>/dev/null | head -1 || true)
mkdir -p $W/logs $W/preds $W/runs $W/state $W/reports
cd $W
