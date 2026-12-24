#!/bin/bash
# What is happening: after the seed checks, tests plausible hidden->input feedback (see PREREG Amendment 1):
# W0 only that pathway changed, W1 both pathways random-start + local update, W2 + sleep, W3 + noisy rates. 15-min cap each.
cd "$(dirname "$0")"; PY=../.venv/bin/python
while kill -0 24667 2>/dev/null; do sleep 15; done
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43w --tag "$tag" "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 900 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
QS="--sleep-every 8 --sleep-n 32 --sleep-sig 0.3 --sleep-lam 0.004 --sleep-eta 0.6"
WS="--bw-sleep-every 8 --bw-sleep-n 64 --bw-sleep-sig 0.1 --bw-sleep-lam 0.004 --bw-sleep-eta-b 0.4 --bw-sleep-eta-a 1.1"
run W0_bwkp --bw-mode kp
run W1_both_kp --fb-mode kp --fb-scale 0.065 --bw-mode kp
run W2_both_kp_sleep --fb-mode kp --fb-scale 0.065 $QS --bw-mode kp $WS
run W3_both_sleep_noisy --fb-mode kp --fb-scale 0.065 $QS --fb-rate-sd 0.5 --fb-noise 0.3 --bw-mode kp $WS --bw-rate-sd 0.5 --bw-noise 0.3
echo "$(date +%T) BW QUEUE FINISHED" >> logs/queue.log
