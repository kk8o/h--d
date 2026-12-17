#!/bin/sh
# 实验 029 的训练：设置与实验 024 相同（基础 12000 步 + 站立微调 2500 步），只换数据集 locomotion8。3 个种子依次跑（并行会挤满 8GB 显存，慢 5–10 倍）。
# 用法（在 motion/ 下）: sh experiments/029-run.sh > runs/e029_run.log 2>&1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion8.npz; C="--ctrl_sigma 15 --self_past 1 --lead 1 --prog_root 1 --jump 1"
for s in 0 1 2; do
  f=runs/e029_s$s
  $PY model/train.py --dataset $D --steps 12000 --seed $s $C --out ${f}_base > ${f}_base.log 2>&1
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s $C --out $f > $f.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
for s in 0 1 2; do ( $PY model/eval029.py runs/e029_s$s > runs/e029_eval029_s$s.log 2>&1; $PY model/eval024.py runs/e029_s$s > runs/e029_eval024_s$s.log 2>&1 ) & done
$PY model/eval023.py runs/e029_s0 runs/e029_s1 runs/e029_s2 > runs/e029_eval023.log 2>&1 &
wait
$PY model/judge029.py > runs/e029_judge.log 2>&1
echo ALL-DONE
