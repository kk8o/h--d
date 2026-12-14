"""实验 021 按登记逐条判定。用法（在 motion/ 下）: python model/judge021.py"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
from judge020 import f2
LINE = {"慢走": 2.5, "走": 2.1, "跑": 2.1}
ARMS = [("实验 015（参照）", "e015"), ("实验 020（参照）", "e020"), ("Z 不用跳的片段", "e021z"), ("N 归一化只用走跑帧", "e021n")]
for name, pre in ARMS:
    n1 = n2 = 0; print("==", name)
    for s in range(3):
        c = json.load(open(f"runs/e015_s{s}/eval019.json", encoding="utf-8")); e = json.load(open(f"runs/{pre}_s{s}/eval019.json", encoding="utf-8"))
        lat = {g: e["新规则"]["起步"][g]["lat"] for g in LINE}; h1 = all(lat[g] >= LINE[g] for g in LINE); fl = f2(c, e) if pre != "e015" else []
        n1 += h1; n2 += not fl
        print(f"   种子 {s}: 侧移 {[round(v, 1) for v in lat.values()]} → H1 {'满足' if h1 else '不满足'}；H2 不满足的项目 {len(fl)}: {fl or '无'}")
    print(f"   H1 {n1}/3 → {'成立' if n1 >= 2 else '不成立'}" + ("" if pre == "e015" else f"；H2 {n2}/3 → {'成立' if n2 >= 2 else '不成立'}"))
