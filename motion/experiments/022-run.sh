#!/bin/sh
# 实验 022 的训练：3 个种子，命令与实验 015 相同，只多一个 --prog_root 1（水平位置由程序定）。基础训练并行；站立微调一个一个跑。
# 用法（在 motion/ 下）: sh experiments/022-run.sh
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion3.npz; SG=15
for s in 0 1 2; do
  $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --out runs/e022_s${s}_base > runs/e022_s${s}_base.log 2>&1 &
done
wait; echo "base done $(date +%H:%M)"
for s in 0 1 2; do
  f=runs/e022_s$s
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --out $f > $f.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
$PY model/eval022.py runs/e022_s0 runs/e022_s1 runs/e022_s2 > runs/e022_eval.log 2>&1
$PY model/eval022.py --full runs/e022_s0 runs/e022_s1 runs/e022_s2 > runs/e022_eval_full.log 2>&1
$PY model/eval022.py runs/e022_s0_base runs/e022_s1_base runs/e022_s2_base > runs/e022_eval_base.log 2>&1
echo ALL-DONE
