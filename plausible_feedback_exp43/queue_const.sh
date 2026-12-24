#!/bin/bash
# What is happening: 300k-word runs where every synapse is born with the same strength (see PREREG Amendment 4):
# random wiring at 0.1/0.5/0.9 x normal birth size, then fully identical at 0.1/0.5/0.9. 30-min cap each (GPU is shared).
cd "$(dirname "$0")"; PY=../.venv/bin/python
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43w --tag "$tag" --fb-mode kp --bw-mode kp "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 1800 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
for c in 0.1 0.5 0.9; do run K_wired_c$c --const-init $c --const-wired; done
for c in 0.1 0.5 0.9; do run K_ident_c$c --const-init $c; done
echo "$(date +%T) CONST QUEUE FINISHED" >> logs/queue.log
