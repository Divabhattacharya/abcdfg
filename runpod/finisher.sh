#!/bin/bash
# Runs on the pod next to the job list, so the pod does not need the Mac:
#  * after every finished run (new BEST_/PIPE_*_DONE flag) -> copy results + chosen models to the private HF repo
#  * job list done (ALL_DONE) -> copy, verify (BACKUP_OK), wait 15 min for the Mac copy, then STOP the pod
#  * a run FAILED -> copy logs, start the job list again once (finished steps are skipped, training resumes);
#    a second failure -> stop the pod (stopping keeps the disk).
# usage: finisher.sh A|B
POD=$1
source /workspace/st/runpod/env.sh
unset HF_HUB_OFFLINE
pid1() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p" | head -1; }
stop_pod() { echo "$(date '+%F %T') stopping pod: $1"; RUNPOD_API_KEY=$(pid1 RUNPOD_API_KEY) runpodctl pod stop $(pid1 RUNPOD_POD_ID); }
backup() { $PY -P runpod/hf_backup.py $POD > logs/hf_backup_last.txt 2>&1; tail -2 logs/hf_backup_last.txt; grep -q BACKUP_OK logs/hf_backup_last.txt; }
seen=""; retried=0
while true; do
  now=$(ls state | grep -E '^(PIPE_.*_DONE|BEST_.*)$' | sort | tr '\n' ' ')
  if [ "$now" != "$seen" ]; then echo "$(date '+%F %T') new flags: $now"; backup && seen=$now; fi
  if [ -f state/ALL_DONE ]; then
    for t in 1 2 3; do backup && { sleep 900; stop_pod "all done, backup verified"; exit 0; }; sleep 300; done
    stop_pod "all done, backup NOT verified after 3 tries (results still on the pod disk)"; exit 1
  fi
  if ls state | grep -q '^FAILED_' && ! pgrep -f "runpod/[p]ipe.sh|runpod/[r]ound2.sh|runpod/[b]ase_eval.sh" > /dev/null; then
    echo "$(date '+%F %T') failure: $(cat state/FAILED_*)"; backup
    if [ $retried = 0 ]; then
      retried=1; mkdir -p logs/failed; for f in state/FAILED_*; do mv $f logs/failed/; done
      cp logs/pod_$POD.log logs/failed/pod_$POD.first_try.log
      NO_GUARD=1 bash runpod/launch.sh $POD
    else
      stop_pod "failed twice"; exit 2
    fi
  fi
  sleep 600
done
