#!/bin/bash
# One run, start to finish, on one GPU (safe to re-run: every finished step is skipped):
#   train 4 epochs -> average of epochs 3+4 -> validation inference for all 5 candidates
#   -> this run's best candidate on validation (pick_run.py) -> test, chat sets, beam-8 + wiki-prior rerank.
# usage: pipe.sh RUN ARM LR TRAIN_FILE
set -eo pipefail
RUN=$1; ARM=$2; LR=$3; TRAIN=${4:-data/train.jsonl}
source /workspace/st/runpod/env.sh
export HF_HUB_OFFLINE=1
trap 'echo "$(date "+%F %T") FAILED at line $LINENO" | tee state/FAILED_$RUN' ERR
exec 9>state/lock_$RUN; flock -n 9 || { echo "$RUN already running"; exit 0; }
rm -f state/FAILED_$RUN
say() { echo "$(date '+%F %T') [$RUN] $*"; }
infer() { $PY -P src/infer.py --tokenizer_json $TOKJ --arm $ARM "$@"; }
R=runs/$RUN

say "train ($ARM, lr $LR, $TRAIN)"
[ -f $R/DONE ] || $PY -P src/train.py --tokenizer_json $TOKJ --train $TRAIN --val data/val.jsonl \
                     --out $R --arm $ARM --lr $LR --epochs 4 --sentence_weight 2
[ -f $R/avg34/model.safetensors ] || $PY -P src/avg_ckpt.py $R/avg34 $R/epoch3 $R/epoch4

for c in epoch1 epoch2 epoch3 epoch4 avg34; do
  say "validation: $c"
  [ -f preds/val_${RUN}_$c.jsonl ] || infer --model $R/$c --data data/val.jsonl --out preds/val_${RUN}_$c.jsonl
done
BEST=$($PY -P runpod/pick_run.py $RUN)
say "best on validation: $BEST"
echo $BEST > state/BEST_$RUN
M=$R/$BEST

say "test + chat sets with $BEST"
[ -f preds/test_$RUN.jsonl ] || infer --model $M --data data/test.jsonl --out preds/test_$RUN.jsonl
for s in chat_test chat_real_hi; do
  [ -f preds/${s}_$RUN.jsonl ] || infer --model $M --data data/$s.jsonl --out preds/${s}_$RUN.jsonl
done
touch state/TEST_$RUN

say "beam-8 n-best + rerank (lambda per language chosen on validation)"
# optional extra: if it fails, the greedy test results above are kept and the job list goes on.
# (inside an "if" bash ignores set -e, so every step checks its own exit code)
rerank_all() {
  for S in val test; do
    [ -f preds/nbest_${RUN}_$S.jsonl ] || $PY -P src/nbest.py --model $M --tokenizer_json $TOKJ --arm $ARM \
         --data data/$S.jsonl --out preds/nbest_${RUN}_$S.jsonl || return 1
  done
  while [ ! -f state/LM_OK ]; do sleep 60; done
  [ -f preds/rerank_${RUN}_test.jsonl ] || $PY -P src/rerank.py --val_nbest preds/nbest_${RUN}_val.jsonl \
       --test_nbest preds/nbest_${RUN}_test.jsonl --lm_dir lm --out preds/rerank_${RUN}_test.jsonl || return 1
  $PY -P src/merge_preds.py preds/test_$RUN.jsonl preds/rerank_${RUN}_test.jsonl preds/test_${RUN}_rerank.jsonl
}
if [ -f state/SKIP_RERANK ]; then
  # beam-8 on the 150k test words takes ~8 h with vLLM beam search; rerank is then reported on validation only
  say "rerank skipped (state/SKIP_RERANK)"; RR=""
elif rerank_all; then
  RR="--pred ${RUN}+rerank=preds/test_${RUN}_rerank.jsonl"
else
  say "rerank step FAILED (greedy results kept)"; RR=""; touch state/RERANK_FAILED_$RUN
fi
$PY -P src/evaluate.py --pred $RUN=preds/test_$RUN.jsonl $RR --out reports/test_$RUN > /dev/null
$PY -P src/errors.py preds/test_$RUN.jsonl --out reports/errors_$RUN.md > /dev/null || say "errors.py failed"
touch state/PIPE_${RUN}_DONE
say "PIPE_DONE"
