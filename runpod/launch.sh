#!/bin/bash
# Start this pod's job list in the background (survives SSH disconnects). usage: launch.sh A|B
# A: main N model, then round 2 | B: base model eval, then the chat-noise model, then the character-segmented (C) model
source /workspace/st/runpod/env.sh
case $1 in
  A) CMD="bash runpod/pipe.sh n_lr1e-4 N 1e-4 data/train.jsonl && bash runpod/round2.sh" ;;
  B) CMD="bash runpod/base_eval.sh && bash runpod/pipe.sh chat_lr1e-4 N 1e-4 data/train_chat.jsonl && bash runpod/pipe.sh c_lr1e-4 C 1e-4 data/train.jsonl" ;;
  *) echo "usage: launch.sh A|B"; exit 1 ;;
esac
nohup setsid bash -c "($CMD) && touch state/ALL_DONE" > logs/pod_$1.log 2>&1 < /dev/null &
echo "started pod job $1 (pid $!), log: $W/logs/pod_$1.log"
# Cost guard: whatever happens, this pod stops itself after MAX_HOURS (stop keeps the disk; nothing is deleted).
# Uses the pod-scoped key Runpod gives to PID 1; the key is never printed.
[ -n "${NO_GUARD:-}" ] && exit 0
MAX_HOURS=${MAX_HOURS:-16}
nohup setsid bash -c "sleep $((MAX_HOURS * 3600)); \
  RUNPOD_API_KEY=\$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p' | head -1) \
  runpodctl pod stop \$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p' | head -1)" > logs/guard_$1.log 2>&1 < /dev/null &
echo "cost guard: pod stops itself in $MAX_HOURS h"
