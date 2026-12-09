"""对多个训练结果做同一套 40 秒复测，并排列出关键指标，用来量"同配置不同种子"的波动。

用法: python model/compare.py runs/v4 runs/s_A1 ...
"""
import os, re, subprocess, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["直走前倾", "直走末10秒前倾", "直走摆臂", "慢走前倾", "慢走末10秒前倾", "慢走摆臂", "慢走步幅", "慢走手脚配合", "转弯末10秒前倾", "蛇形前倾", "跑步踝起伏"]


def measure(run):
    js = os.path.join(run, "rollouts_40s.js")
    subprocess.run([sys.executable, os.path.join(HERE, "generate.py"), "--run", run, "--seconds", "40", "--out", js], check=True, capture_output=True)
    txt = subprocess.run([sys.executable, os.path.join(HERE, "diagnose.py"), js], check=True, capture_output=True, encoding="utf-8").stdout
    sec = {}
    for blk in re.split(r"\n  (?=\S)", txt.split("== 模型生成")[-1])[1:]:
        name = blk.split("\n")[0].strip()
        whole = re.search(r"全程\s+前倾\s+([-\d.]+) 度 \| 摆臂\s+([-\d.]+) 厘米 \| 步幅\s+([-\d.]+) 厘米 \| 手脚配合\s+([-\d.]+)", blk)
        last = re.search(r"30- 40秒 步幅\s+([-\d.]+) 摆臂\s+([-\d.]+) 前倾\s+([-\d.]+)", blk)
        sec[name] = [float(v) for v in whole.groups()] + [float(v) for v in last.groups()]
    k = lambda s: next(v for n, v in sec.items() if n.startswith(s))
    rep = json.load(open(os.path.join(run, "report.json"), encoding="utf-8"))
    return dict(zip(KEYS, [k("直走")[0], k("直走")[6], k("直走")[1], k("慢走")[0], k("慢走")[6], k("慢走")[1], k("慢走")[2], k("慢走")[3],
                           k("走，第 5 秒")[6], k("蛇形")[0], next(r for r in rep if "跑" in r["场景"])["末3秒踝关节起伏_厘米"]]))


if __name__ == "__main__":
    rows = {r: measure(r) for r in sys.argv[1:]}
    print("指标".ljust(14) + "".join(os.path.basename(r).rjust(9) for r in rows))
    for key in KEYS:
        print(key.ljust(14 - len(key) // 2) + "".join(f"{rows[r][key]:9.1f}" if "配合" not in key else f"{rows[r][key]:9.2f}" for r in rows))
    json.dump(rows, open("runs/compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
