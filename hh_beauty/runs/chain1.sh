#!/bin/bash
# WHAT IS HAPPENING: wait (max 90 min) for the other agent's Exp 24 GPU run (PID 84012) to finish, so we never share the GPU with it;
# then (1) reproduce their published Exp 23 80k number exactly as they ran it (original split, original clock behaviour), and
# (2) run the same model on the harness VALID block with the clock fix, saving per-word scores. Each run capped at 75 min.
cd ~/hh-beauty
for i in $(seq 1 540); do ps -p 84012 >/dev/null || break; sleep 10; done
echo "other run finished or cap reached: $(date)"
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
HB_CLOCKFIX=0 perl -e "alarm shift; exec @ARGV" 4500 .venv/bin/python -B -u experiments/exp23_fused_laminar_attention.py --scale 80k > runs/repro_exp23_80k.log 2>&1
echo "repro exit $? $(date)"
HB_SPLIT=valid HB_TAG=base perl -e "alarm shift; exec @ARGV" 4500 .venv/bin/python -B -u experiments/exp23_fused_laminar_attention.py --scale 80k > runs/exp23_valid_base.log 2>&1
echo "valid exit $? $(date)"
