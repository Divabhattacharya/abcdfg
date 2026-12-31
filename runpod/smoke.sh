#!/bin/bash
# Quick end-to-end check on a new pod before the long runs (~5 min): loss matches Hugging Face,
# a few training steps + resume for both arms, vLLM greedy and beam search on a handful of items.
set -eo pipefail
source /workspace/st/runpod/env.sh
export HF_HUB_OFFLINE=1
O=runs/smoke; rm -rf $O; mkdir -p $O
for ARM in N C; do
  $PY -P src/train.py --tokenizer_json $TOKJ --train data/train.jsonl --val data/val.jsonl --out $O/$ARM --arm $ARM \
     --limit_train 6000 --max_steps 4 --step_tokens 16384 --save_minutes 0 --check_loss --lr 5e-5 --warmup 2 \
     | grep -E '"check_loss"|"loss_check"|"data"|"done"|hf_loss|ours' | cut -c1-300
  $PY -P src/train.py --tokenizer_json $TOKJ --train data/train.jsonl --val data/val.jsonl --out $O/$ARM --arm $ARM \
     --limit_train 6000 --max_steps 8 --step_tokens 16384 --save_minutes 0 --lr 5e-5 --warmup 2 | grep -E '"resumed"|"done"'
  $PY -P src/infer.py --model $O/$ARM/smoke --tokenizer_json $TOKJ --arm $ARM --data data/val.jsonl --limit 4 --out $O/pred_$ARM.jsonl
done
$PY -P src/infer.py --model $BASE --tokenizer_json $TOKJ --arm N --data data/val.jsonl --limit 4 --out $O/pred_base.jsonl
$PY -P src/nbest.py --model $O/N/smoke --tokenizer_json $TOKJ --arm N --data data/val.jsonl --limit 3 --out $O/nbest_N.jsonl
$PY -P src/evaluate.py --pred base=$O/pred_base.jsonl --pred N=$O/pred_N.jsonl --pred C=$O/pred_C.jsonl --out $O/report | head -12
rm -rf $O/N/resume.pt $O/C/resume.pt
echo SMOKE_OK
