#!/bin/bash
# What is happening: runs the pre-registered test arms one after another (see PREREG.md), each on 300k words,
# each killed if it runs longer than 15 minutes. Logs go to logs/<tag>.log; results to results/run43p_<tag>.json.
cd "$(dirname "$0")"
PY=../.venv/bin/python
SLEEP="--sleep-every 8 --sleep-n 32 --sleep-sig 0.3 --sleep-lam 0.004 --sleep-eta 0.6"
while kill -0 24105 2>/dev/null; do sleep 10; done   # wait for the equivalence run
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43p --tag "$tag" "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 900 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
run A_freezeE --freeze-e
run B_fa --fb-mode fa --fb-scale 0.065
run C_kp --fb-mode kp --fb-scale 0.065
run D_kp_sleep --fb-mode kp --fb-scale 0.065 $SLEEP
run E_kp_sleep_noisy --fb-mode kp --fb-scale 0.065 $SLEEP --fb-rate-sd 0.5 --fb-noise 0.3
run G1_cf_exact --cf --cf-amp 3.0 --cf-frac 0.15
echo "$(date +%T) QUEUE FINISHED" >> logs/queue.log
