#!/bin/sh
# 实验 020 的训练：3 个种子，命令与实验 015 相同，只多一个 --jump 1，数据集换成 locomotion4（locomotion3 + 站着起跳的片段）。
# 基础训练并行；站立微调和评测一个一个跑。用法（在 motion/ 下）: sh experiments/020-run.sh
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion4.npz; SG=15
for s in 0 1 2; do
  $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --jump 1 --out runs/e020_s${s}_base > runs/e020_s${s}_base.log 2>&1 &
done
wait; echo "base done $(date +%H:%M)"
for s in 0 1 2; do
  f=runs/e020_s$s
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --jump 1 --out $f > $f.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
$PY model/eval020.py runs/e020_s0 runs/e020_s1 runs/e020_s2 > runs/e020_eval.log 2>&1
$PY model/eval019.py runs/e020_s0 runs/e020_s1 runs/e020_s2 > runs/e020_eval019.log 2>&1
echo ALL-DONE
