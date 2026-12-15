#!/bin/sh
# 实验 023：不训练，只评测。在 motion/ 下运行: sh experiments/023-run.sh > runs/e023_run.log 2>&1
set -e
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
$PY model/eval023.py runs/e022_s0 runs/e022_s1 runs/e022_s2 > runs/e023_eval.log 2>&1 &
$PY model/eval023.py --shift runs/e022_s0 runs/e022_s1 runs/e022_s2 > runs/e023_eval_shift.log 2>&1 &
wait
$PY model/judge023.py > runs/e023_judge.log 2>&1
echo ALL-DONE
