#!/bin/sh
# 实验 026 的训练：3 个种子，命令与实验 022 相同（数据 locomotion3，没有跳），只多一个 --keys 1（关键姿态输入，见 features.key_cols）。
# 基础训练并行；站立微调一个一个跑；评测在处理器上跑。用法（在 motion/ 下）: sh experiments/026-run.sh > runs/e026_run.log 2>&1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion3.npz; SG=15
for s in 0 1 2; do
  $PY model/train.py --dataset $D --steps 12000 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --keys 1 --out runs/e026_s${s}_base > runs/e026_s${s}_base.log 2>&1 &
done
wait; echo "base done $(date +%H:%M)"
for s in 0 1 2; do
  f=runs/e026_s$s
  $PY model/train.py --dataset $D --init ${f}_base --p_self_min 1 --lr 2e-4 --steps 2500 --rootrel 4 --stand_boost 8 --seed $s --ctrl_sigma $SG --self_past 1 --lead 1 --prog_root 1 --keys 1 --out $f > $f.log 2>&1
  echo "done s$s $(date +%H:%M)"
done
O=runs/e026_eval; mkdir -p $O
$PY model/eval026.py pull $O/C_pull.json runs/e026_s0 runs/e026_s1 runs/e026_s2 > $O/C_pull.log 2>&1 &
$PY model/eval026.py nopull $O/C_nopull.json runs/e026_s0 runs/e026_s1 runs/e026_s2 > $O/C_nopull.log 2>&1 &
$PY model/eval026.py pull $O/B_pull.json runs/e022_s0 runs/e022_s1 runs/e022_s2 > $O/B_pull.log 2>&1 &
$PY model/eval026.py linear $O/A_linear.json runs/e022_s0 > $O/A_linear.log 2>&1 &
$PY model/eval026.py jump $O/D_jump.json runs/e024_s0 runs/e024_s1 runs/e024_s2 > $O/D_jump.log 2>&1 &
$PY model/eval026.py real $O/real.json > $O/real.log 2>&1 &
wait
$PY model/judge026.py > runs/e026_judge.log 2>&1
echo ALL-DONE
