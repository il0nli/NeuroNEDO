#!/bin/bash
# What is happening: after the same-strength queue, runs W1 with continuous feedback (PREREG Amendment 5) at 300k words. 40-min cap.
cd "$(dirname "$0")"; PY=../.venv/bin/python
while kill -0 27702 2>/dev/null; do sleep 15; done
PYTHONPATH=. $PY -m experiments.run43w --tag CONT_W1 --fb-mode kp --fb-scale 0.065 --bw-mode kp --cont > logs/CONT_W1.log 2>&1 < /dev/null &
pid=$!; t=0
while kill -0 $pid 2>/dev/null; do sleep 10; t=$((t+10)); if [ $t -ge 2400 ]; then kill $pid; echo "TIMEOUT" >> logs/CONT_W1.log; fi; done
echo "$(date +%T) done CONT_W1" >> logs/queue.log
