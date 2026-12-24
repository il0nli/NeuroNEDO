#!/bin/bash
# WHAT IS HAPPENING: the four remaining Phase 3a arms (control, B -1.35, B -1.85, C noise 3.0) started side by side on the shared GPU,
# each capped at 45 min; the script waits for all four (and run A, PID given as $1) to finish.
cd ~/hh-beauty; export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 HB_SPLIT=valid HB_FULL_ONLY=1
go() { tag=$1; shift; env "$@" HB_TAG=$tag perl -e "alarm shift; exec @ARGV" 2700 .venv/bin/python -B -u experiments/exp23_fused_laminar_attention.py --scale 80k > runs/p3a_$tag.log 2>&1; echo "$tag exit $? $(date)"; }
go ctrl HB_X=0 & go B135 HB_SPAN_LO=-1.35 & go B185 HB_SPAN_LO=-1.85 & go C30 HB_NOISE=3.0 &
wait
while ps -p $1 >/dev/null; do sleep 10; done; echo "A done $(date)"
