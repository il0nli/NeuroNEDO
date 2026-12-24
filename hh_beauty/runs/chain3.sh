#!/bin/bash
# WHAT IS HAPPENING: Phase 3a -- Exp 23 on harness VALID, full model only, one run at a time:
#   A  (resting current rises with how often a word is heard, max +0.4, half-max at 200 hearings),
#   control, B (recruitment ladder low end -1.35, then -1.85; default -0.85), C (background noise std 3.0; default 2.2).
# Each run capped at 45 min; skips a run if another hh job holds the GPU.
cd ~/hh-beauty; export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 HB_SPLIT=valid HB_FULL_ONLY=1
run() { tag=$1; shift
  pgrep -f "hh-cortex-lm/experiments|exp24_" >/dev/null && { echo "$tag: GPU busy, skipped $(date)"; return; }
  env "$@" HB_TAG=$tag perl -e "alarm shift; exec @ARGV" 2700 .venv/bin/python -B -u experiments/exp23_fused_laminar_attention.py --scale 80k > runs/p3a_$tag.log 2>&1
  echo "$tag exit $? $(date)"; }
run A HB_FREQ_A=0.4 HB_FREQ_K=200
run ctrl HB_X=0
run B135 HB_SPAN_LO=-1.35
run B185 HB_SPAN_LO=-1.85
run C30 HB_NOISE=3.0
