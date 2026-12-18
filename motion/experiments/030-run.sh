#!/bin/sh
# 实验 030 的训练：从 runs/e029_s1 接着训练 3000 步（设置与实验 029 第二阶段相同），加权组 --fast_boost 12、对照组 --fast_boost 1，各 3 个种子，依次跑。
# 用法（在 motion/ 下）: sh experiments/030-run.sh > runs/e030_run.log 2>&1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python; D=dataset/locomotion8.npz; C="--ctrl_sigma 15 --self_past 1 --lead 1 --prog_root 1 --jump 1"
FT="--init runs/e029_s1 --p_self_min 1 --lr 2e-4 --steps 3000 --rootrel 4 --stand_boost 8"
for s in 0 1 2; do
  for g in fast ctl; do
    b=12; [ $g = ctl ] && b=1
    f=runs/e030_${g}_s$s
    $PY model/train.py --dataset $D $FT --fast_boost $b --seed $s $C --out $f > $f.log 2>&1
    echo "done $g s$s $(date +%H:%M)"
  done
done
[ -f runs/e029_s1/eval030.json ] || $PY model/eval030.py runs/e029_s1 > runs/e030_eval030_base.log 2>&1
for g in fast ctl; do for s in 0 1 2; do
  f=runs/e030_${g}_s$s; ( $PY model/eval030.py $f > ${f}_eval030.log 2>&1; $PY model/eval029.py $f > ${f}_eval029.log 2>&1 ) &
done; wait; done
$PY model/eval023.py runs/e030_fast_s0 runs/e030_fast_s1 runs/e030_fast_s2 > runs/e030_eval023_fast.log 2>&1
$PY model/eval023.py runs/e030_ctl_s0 runs/e030_ctl_s1 runs/e030_ctl_s2 > runs/e030_eval023_ctl.log 2>&1
$PY model/judge030.py > runs/e030_judge.log 2>&1
echo ALL-DONE
