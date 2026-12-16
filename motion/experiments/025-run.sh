#!/bin/sh
# 实验 025 的训练：3 个种子，命令与实验 024 相同，只把 --jump 1 换成 --jump 2（跳的输入从四列进度换成十列程序给的骨盆高度路线，见 features.jump_height）。
# 基础训练并行；站立微调一个一个跑；评测用“滑过去 5 帧”。用法（在 motion/ 下）: sh experiments/025-run.sh > runs/e025_run.log 2>&1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion4.npz; SG=15
for s in 0 1 2; do
  $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --jump 2 --out runs/e025_s${s}_base > runs/e025_s${s}_base.log 2>&1 &
done
wait; echo "base done $(date +%H:%M)"
for s in 0 1 2; do
  f=runs/e025_s$s
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --jump 2 --out $f > $f.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
for s in 0 1 2; do $PY model/eval024.py runs/e025_s$s > runs/e025_eval_s$s.log 2>&1 & done
$PY model/eval023.py runs/e025_s0 runs/e025_s1 runs/e025_s2 > runs/e025_eval023.log 2>&1 &
wait
$PY model/judge025.py > runs/e025_judge.log 2>&1
echo ALL-DONE
