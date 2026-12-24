#!/bin/bash
# What is happening: full-calcium networks at 300k words (every synapse on its post cell's calcium; readout, recurrence
# and story synapses born random; feedback on apical, the best site in CA4). FC_spike: plasticity only in bins where the
# post cell spiked, eta 2e-3, sliding threshold tau 60 s. FC_slow: no gating, eta 2e-5, tau 6 s. 3-hour cap each.
cd "$(dirname "$0")"; PY=../.venv/bin/python
COMMON="--fb-mode kp --fb-scale 0.065 --bw-mode kp --birth --birth-all --ca-site apical --ca-bin 20 --ca-kappa 0.001 --ca-nmax 10 --ca-actual --full-ca --fc-meta"
run() { tag=$1; shift
  PYTHONPATH=. $PY -m experiments.run43c --tag "$tag" $COMMON "$@" > "logs/$tag.log" 2>&1 < /dev/null &
  pid=$!; t=0
  while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 10800 ]; then kill $pid; echo "TIMEOUT" >> "logs/$tag.log"; fi; done
  echo "$(date +%T) done $tag" >> logs/queue.log
}
run FC_spike --fc-spike --fc-tauM 60000
run FC_slow --ca-eta 2e-5 --fc-tauM 6000
echo "$(date +%T) FC QUEUE FINISHED" >> logs/queue.log
