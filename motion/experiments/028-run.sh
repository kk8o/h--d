#!/bin/sh
# 实验 028 的训练：底座是实验 022 的 3 个模型（各自同一种子），冻结；只训练跳分支。数据与实验 024 相同（locomotion4），设置与实验 024 相同，只多 --branch。
# 两段：先 6000 步（自接概率从 0 升到 1，同基础训练），再 2000 步微调（同实验 024 的站立微调设置）。3 个种子并行。
# 用法（在 motion/ 下）: sh experiments/028-run.sh > runs/e028_run.log 2>&1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion4.npz; SG=15; C="--ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --jump 1"
for s in 0 1 2; do
  ( $PY model/train.py --dataset $D --steps 6000 --seed $s $C --branch runs/e022_s$s --out runs/e028_s${s}_base > runs/e028_s${s}_base.log 2>&1
    $PY model/train.py --dataset $D --init runs/e028_s${s}_base --p_self_min 1 --lr 2e-4 --steps 2000 --rootrel 4 --stand_boost 8 --seed $s $C --branch runs/e022_s$s --out runs/e028_s$s > runs/e028_s$s.log 2>&1
    echo "done s$s $(date +%H:%M)" ) &
done
wait
for s in 0 1 2; do ( $PY model/eval024.py runs/e028_s$s > runs/e028_eval_s$s.log 2>&1; $PY model/eval028.py runs/e028_s$s > runs/e028_eval028_s$s.log 2>&1 ) & done
$PY model/eval028.py runs/e024_s0 runs/e024_s1 runs/e024_s2 runs/e027_s0 runs/e027_s1 runs/e027_s2 > runs/e028_ref.log 2>&1 &
wait
$PY model/judge028.py > runs/e028_judge.log 2>&1
echo ALL-DONE
