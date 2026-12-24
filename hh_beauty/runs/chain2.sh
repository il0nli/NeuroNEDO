#!/bin/bash
# WHAT IS HAPPENING: same Exp 23 model on harness VALID, unchanged, but saving every word's full score list so readout fixes can be
# tested offline in seconds. Capped at 75 min. Skips if any other hh run is on the GPU.
cd ~/hh-beauty; export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
pgrep -f "hh-cortex-lm/experiments|exp24_" >/dev/null && { echo "GPU busy, not starting"; exit 1; }
HB_SPLIT=valid HB_TAG=scores perl -e "alarm shift; exec @ARGV" 4500 .venv/bin/python -B -u experiments/exp23_fused_laminar_attention.py --scale 80k > runs/exp23_valid_scores.log 2>&1
echo "exit $? $(date)"
