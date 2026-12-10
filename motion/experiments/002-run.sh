#!/bin/sh
# 实验 002 的训练：3 个种子。基础训练并行；站立微调和评测一个一个跑（并行时微调曾慢 6 倍）。
# 用法（在 motion/ 下）: sh experiments/002-run.sh
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion3.npz; SG=15
for s in 0 1 2; do
  $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --out runs/e002_s${s}_base > runs/e002_s${s}_base.log 2>&1 &
done
wait; echo "base done $(date +%H:%M)"
for s in 0 1 2; do
  f=runs/e002_s$s
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --out $f > $f.log 2>&1 &&
  $PY model/evalsuite.py $f > $f.eval.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
echo ALL-DONE
