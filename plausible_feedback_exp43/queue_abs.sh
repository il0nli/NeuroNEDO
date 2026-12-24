#!/bin/bash
# What is happening: after the running random-wiring 0.5 run: random wiring 0.9, then every synapse at exactly 0.1/0.5/0.9
# (PREREG Amendment 6), then continuous feedback W1 (Amendment 5). 40-min cap each.
cd "$(dirname "$0")"; PY=../.venv/bin/python
while kill -0 28121 2>/dev/null; do sleep 15; done
echo "$(date +%T) done K_wired_c0.5" >> logs/queue.log
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43w --tag "$tag" --fb-mode kp --bw-mode kp "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 2400 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
run K_wired_c0.9 --const-init 0.9 --const-wired
for c in 0.1 0.5 0.9; do run ABS_c$c --abs-init $c; done
run CONT_W1 --fb-scale 0.065 --cont
echo "$(date +%T) ABS+CONT QUEUE FINISHED" >> logs/queue.log
