"""实验 019 的评测：两条运行时规则都打开（按周期给脚、从站定起跑先走再跑），把实验 013 的全部项目重跑一遍（方法见 experiments/019-rules-full-suite.md）。

用法（在 motion/ 下）: python model/eval019.py runs/e015_s2 ...      # 每个写 runs/<x>/eval019.json
"""
from __future__ import annotations
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lead as LDM, eval013

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); LDM.RULES = True
    for run in sys.argv[1:]: eval013.evaluate(run, "eval019.json")
