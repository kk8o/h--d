#!/bin/sh
# 实验 027 的训练：3 个种子，命令与实验 024 完全相同，只把数据集换成 locomotion6（头按人校正、去掉 CMU 41 号、跳按放宽的规则重建并去掉 55_15）。
# 基础训练并行；站立微调一个一个跑；评测用“滑过去 5 帧”。用法（在 motion/ 下）: sh experiments/027-run.sh > runs/e027_run.log 2>&1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion6.npz; SG=15
for s in 0 1 2; do
  $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --jump 1 --out runs/e027_s${s}_base > runs/e027_s${s}_base.log 2>&1 &
done
wait; echo "base done $(date +%H:%M)"
for s in 0 1 2; do
  f=runs/e027_s$s
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --jump 1 --out $f > $f.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
for s in 0 1 2; do $PY model/eval024.py runs/e027_s$s > runs/e027_eval_s$s.log 2>&1 & done
$PY model/eval023.py runs/e027_s0 runs/e027_s1 runs/e027_s2 > runs/e027_eval023.log 2>&1 &
$PY model/eval027.py runs/e027_s0 runs/e027_s1 runs/e027_s2 > runs/e027_eval027.log 2>&1 &
wait
$PY model/judge027.py > runs/e027_judge.log 2>&1
echo ALL-DONE
