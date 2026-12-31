#!/bin/bash
# The base model (no fine-tuning), same prompts and greedy decoding: test and both chat sets.
set -eo pipefail
source /workspace/st/runpod/env.sh
export HF_HUB_OFFLINE=1
trap 'echo "$(date "+%F %T") FAILED at line $LINENO" | tee state/FAILED_base' ERR
for s in test chat_test chat_real_hi; do
  [ -f preds/${s}_base.jsonl ] || $PY -P src/infer.py --model $BASE --tokenizer_json $TOKJ --arm N \
      --data data/$s.jsonl --out preds/${s}_base.jsonl
done
$PY -P src/evaluate.py --pred base=preds/test_base.jsonl --out reports/test_base > /dev/null
touch state/PIPE_base_DONE
echo "$(date '+%F %T') [base] PIPE_DONE"
