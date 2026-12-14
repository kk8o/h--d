#!/bin/sh
# 实验 021 的训练：两组各 3 个种子，命令与实验 020 相同，各只改一样。
#   Z：--jump_clips 0（四列输入还在、恒为 0，不用跳的片段）    N：--norm_loco 1（归一化只用走跑的帧算）
# 用法（在 motion/ 下）: sh experiments/021-run.sh
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion4.npz; SG=15
for arm in z n; do
  if [ $arm = z ]; then X="--jump_clips 0"; else X="--norm_loco 1"; fi
  for s in 0 1 2; do
    $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --jump 1 $X --out runs/e021${arm}_s${s}_base > runs/e021${arm}_s${s}_base.log 2>&1 &
  done
  wait; echo "base $arm done $(date +%H:%M)"
done
for arm in z n; do
  if [ $arm = z ]; then X="--jump_clips 0"; else X="--norm_loco 1"; fi
  for s in 0 1 2; do
    f=runs/e021${arm}_s$s
    $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --jump 1 $X --out $f > $f.log 2>&1
    echo "done $arm s$s $(date +%H:%M)"
  done
done
$PY model/eval019.py runs/e021z_s0 runs/e021z_s1 runs/e021z_s2 runs/e021n_s0 runs/e021n_s1 runs/e021n_s2 > runs/e021_eval019.log 2>&1
$PY model/eval020.py runs/e021n_s0 runs/e021n_s1 runs/e021n_s2 > runs/e021_eval020.log 2>&1
echo ALL-DONE
