#!/bin/bash
# Runs on the Mac. Every 5 minutes copies one pod's results here (predictions, reports, logs, training logs,
# and each run's chosen model once picked). When the pod's job list is done, it does a final copy,
# checks every chosen model arrived complete, and STOPS the pod (stop keeps its disk; it is not deleted).
# usage: mac_sync.sh NAME POD_ID SSH_HOST SSH_PORT
NAME=$1; POD=$2; HOST=$3; PORT=$4
P=$(cd "$(dirname "$0")/.." && pwd)   # project folder on the local machine
D=$P/runpod_results/$NAME; mkdir -p $D/runs
SSH="ssh -i $HOME/.ssh/runpod_ed25519 -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20 -o BatchMode=yes"
R=root@$HOST:/workspace/st
sync_once() {
  rsync -az --partial -e "$SSH" $R/preds $R/reports $R/logs $D/ 2>/dev/null
  rsync -az --delete -e "$SSH" $R/state $D/ 2>/dev/null
  rsync -az -e "$SSH" --include='*/' --include='train_log.jsonl' --include='train_args.json' --include='DONE' \
        --exclude='*' $R/runs/ $D/runs/ 2>/dev/null
  for b in $D/state/BEST_*; do
    [ -f "$b" ] || continue
    run=${b##*/BEST_}; c=$(cat $b)
    rsync -az --partial -e "$SSH" $R/runs/$run/$c $D/runs/$run/ 2>/dev/null
  done
}
while true; do
  sync_once
  echo "$(date '+%F %T') synced $NAME: $(ls $D/preds 2>/dev/null | wc -l | tr -d ' ') pred files; state: $(ls $D/state 2>/dev/null | tr '\n' ' ')"
  if [ -f $D/state/ALL_DONE ]; then
    sync_once
    ok=1
    for b in $D/state/BEST_*; do
      run=${b##*/BEST_}; c=$(cat $b)
      rs=$($SSH root@$HOST "stat -c %s /workspace/st/runs/$run/$c/model.safetensors")
      ls_=$(stat -f %z $D/runs/$run/$c/model.safetensors 2>/dev/null)
      [ "$rs" = "$ls_" ] || { ok=0; echo "model copy incomplete: $run/$c ($ls_ vs $rs)"; }
    done
    if [ $ok = 1 ]; then
      runpodctl pod stop $POD > /dev/null && echo "$(date '+%F %T') $NAME DONE, copy verified, pod $POD STOPPED"
      exit 0
    fi
  fi
  if ls $D/state/FAILED_* > /dev/null 2>&1; then
    echo "$(date '+%F %T') $NAME FAILED: $(cat $D/state/FAILED_*)"; exit 3
  fi
  sleep 300
done
