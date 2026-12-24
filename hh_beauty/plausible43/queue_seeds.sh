#!/bin/bash
# What is happening: after the main queue, re-runs the reference (exact copy) and arm C (random start + same local
# update) with different random seeds, to see whether C beating the reference is real or seed luck. 15-min cap each.
cd "$(dirname "$0")"; PY=../.venv/bin/python
while kill -0 24213 2>/dev/null; do sleep 15; done
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43p --tag "$tag" "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 900 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
run C_kp_fbseed2 --fb-mode kp --fb-scale 0.065 --fb-seed 2
run R_seed33 --seed 33
run C_kp_seed33 --fb-mode kp --fb-scale 0.065 --seed 33
echo "$(date +%T) SEED QUEUE FINISHED" >> logs/queue.log
