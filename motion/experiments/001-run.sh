#!/bin/sh
# 实验 001 的全部训练：先实验组后基线组，每组 3 个种子并行；每个种子：基础训练 → 站立微调 → 评测。
# 用法（在 motion/ 下）: sh experiments/001-run.sh
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
one() {   # $1 组名  $2 数据集  $3 种子
  b=runs/e001_$1_s$3_base; f=runs/e001_$1_s$3
  $PY model/train.py --dataset $2 --steps 12000 --seed $3 --out $b > $b.log 2>&1 &&
  $PY model/train.py --dataset $2 --init $b --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $3 --out $f > $f.log 2>&1 &&
  $PY model/evalsuite.py $f > $f.eval.log 2>&1
  echo "done $1 s$3 $(date +%H:%M)"
}
for grp in "new dataset/locomotion3.npz" "old dataset/locomotion2.npz"; do
  set -- $grp
  one $1 $2 0 & one $1 $2 1 & one $1 $2 2 &
  wait
done
echo ALL-DONE
