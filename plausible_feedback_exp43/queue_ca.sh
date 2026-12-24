#!/bin/bash
# What is happening: calcium-rule networks at 300k words (PREREG Amendment 8): feedback synapses with 10x NMDA maximum,
# driven by the output neurons' actual firing; feedback on soma, each compartment, apical. 90-min cap each.
cd "$(dirname "$0")"; PY=../.venv/bin/python
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43w --tag "$tag" --fb-mode kp --fb-scale 0.065 --bw-mode kp --ca-bin 20 --ca-kappa 0.001 --ca-nmax 10 --ca-actual "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 5400 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
run CA4_soma --ca-site soma
run CA4_dend --ca-site dend
run CA4_apical --ca-site apical
echo "$(date +%T) CA QUEUE FINISHED" >> logs/queue.log
