#!/bin/bash
# Round 2 (rule fixed before any fine-tuned number was seen): the round-1 N model's epoch 2 romanizes
# 10k native Wikipedia TRAIN sentences per language; the pairs (model romanization -> real native sentence)
# are added as Roman->Indic training data, and a new N model is trained from the base model on train + these.
set -eo pipefail
source /workspace/st/runpod/env.sh
export HF_HUB_OFFLINE=1
trap 'echo "$(date "+%F %T") FAILED at line $LINENO" | tee state/FAILED_bt' ERR
SRC=runs/n_lr1e-4/epoch2
while [ ! -f $SRC/model.safetensors ]; do sleep 120; done
if [ ! -f data/train_r2.jsonl ]; then
  $PY -P src/backtranslit.py --model $SRC --tokenizer_json $TOKJ --arm N --dakshina data_raw/dakshina_dataset_v1.0 \
      --data_dir data --per_lang 10000 --out data/synth_r2i.jsonl
  cat data/train.jsonl data/synth_r2i.jsonl > data/train_r2.jsonl.tmp && mv data/train_r2.jsonl.tmp data/train_r2.jsonl
  wc -l data/train.jsonl data/synth_r2i.jsonl data/train_r2.jsonl
fi
trap - ERR
bash runpod/pipe.sh r2_lr1e-4 N 1e-4 data/train_r2.jsonl
