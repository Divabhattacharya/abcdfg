#!/bin/bash
# One-time setup of a fresh Runpod pod (safe to re-run; finished steps are skipped):
# Python env with pinned versions, Dakshina v1.0, Gemma-3-1b-it, the data files (checked against the
# files built on the Mac), and the Wikipedia word counts used by the reranker.
set -euo pipefail
source /workspace/st/runpod/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -1

# 1. Python env: vLLM 0.34.0 pins torch 2.14.0; transformers 5.22.2 (same versions as the earlier cluster runs)
command -v rsync > /dev/null || { apt-get update -qq && apt-get install -y -qq rsync > /dev/null; }
if [ ! -f state/ENV_OK ] || [ ! -x $PY ]; then
  command -v uv > /dev/null || python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv \
     || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
  uv venv $VENV --python 3.12 --seed -q
  uv pip install --python $PY -q vllm==0.34.0 transformers==5.22.2 rapidfuzz huggingface_hub safetensors
  $PY -c "import torch, transformers, vllm, rapidfuzz; print('torch', torch.__version__, 'cuda', torch.version.cuda, \
'| transformers', transformers.__version__, '| vllm', vllm.__version__, '| gpu ok', torch.cuda.is_available())"
  $PY -c "import torch; assert torch.cuda.is_available(); torch.ones(1, device='cuda')"
  uv pip freeze --python $PY > state/pip_freeze.txt
  touch state/ENV_OK
fi

# 2. Dakshina v1.0 (official Google Research bucket)
if [ ! -d data_raw/dakshina_dataset_v1.0/hi ]; then
  mkdir -p data_raw && cd data_raw
  curl -sS --retry 5 -o dakshina_dataset_v1.0.tar.part https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar
  mv dakshina_dataset_v1.0.tar.part dakshina_dataset_v1.0.tar
  sha256sum dakshina_dataset_v1.0.tar | tee ../state/dakshina_sha256.txt
  tar --no-same-owner -xf dakshina_dataset_v1.0.tar
  rm dakshina_dataset_v1.0.tar
  cd $W
fi

# 3. Gemma-3-1b-it (gated: needs the token from the Runpod secret)
if [ -z "$TOKJ" ]; then
  [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN missing: create the Runpod secret hf_token"; exit 2; }
  $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('google/gemma-3-1b-it'))"
  source /workspace/st/runpod/env.sh
fi
echo "TOKJ=$TOKJ"

# 4. Data files; they must be byte-identical to the ones built on the Mac
if [ ! -f state/DATA_OK ]; then
  $PY -P src/data.py --dakshina data_raw/dakshina_dataset_v1.0 --out data | tail -3
  $PY -P src/chat_noise.py --data data/test.jsonl --out data/chat_test.jsonl | tail -1
  $PY -P src/chat_noise.py --data x --real_tsv data_extra/chat_real_hi.tsv --out data/chat_real_hi.jsonl | tail -1
  md5sum -c runpod/expected_md5.txt
  $PY -P src/chat_noise.py --data data/train.jsonl --augment_train --out data/train_chat.jsonl | tail -1
  touch state/DATA_OK
fi

# 5. Wikipedia TRAIN word counts for the reranker (CPU, all languages in parallel)
if [ ! -f state/LM_OK ]; then
  for L in bn gu hi kn ml mr pa sd si ta te ur; do
    $PY -P src/lm.py --dakshina data_raw/dakshina_dataset_v1.0 --out lm --langs $L > logs/lm_$L.log 2>&1 &
  done
  wait
  ls lm/*.unigram.tsv.gz | wc -l
  [ $(ls lm/*.unigram.tsv.gz | wc -l) -eq 12 ] && touch state/LM_OK
fi
echo SETUP_OK
