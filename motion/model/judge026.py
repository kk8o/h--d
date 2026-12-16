"""实验 026 按登记逐条判定。用法（在 motion/ 下）: python model/judge026.py [结果目录，默认 runs/e026_eval]"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
O = sys.argv[1] if len(sys.argv) > 1 else "runs/e026_eval"
L = lambda f: json.load(open(os.path.join(O, f), encoding="utf-8"))
NAMES = {"C_pull.json": "C 学过关键姿态 + 推理时修正", "B_pull.json": "B 没学过关键姿态（实验 022）+ 推理时修正", "C_nopull.json": "C 不修正（只报告）",
         "D_jump.json": "D 学过跳（实验 024，只报告）", "A_linear.json": "A 线性插值（只报告）", "real.json": "真人（只报告）"}
A = list(L("A_linear.json").values())[0]["summary"]; base = A["和真人差 厘米"][0]


def fails(s):
    f = []
    if s["跳起来"] < 0.9: f.append(f"K1 跳起来 {s['跳起来']:.2f}")
    g = s["下落加速度"][0] if s["下落加速度"] else None
    if g is None or not 8.8 <= g <= 10.5: f.append(f"K2 下落加速度 {g}")
    if s["落地脚滑"] is None or s["落地脚滑"][0] > 0.26: f.append(f"K3 落地脚滑 {s['落地脚滑'] and s['落地脚滑'][0]}")
    if s["加速度峰"] is None or s["加速度峰"][0] > 40: f.append(f"K4 加速度峰 {s['加速度峰'] and s['加速度峰'][0]}")
    if s["和真人差 厘米"][0] > base + 1e-9: f.append(f"K5 和真人差 {s['和真人差 厘米'][0]}（线 {base:.2f}）")
    return f


print(f"线性插值和真人差（中位）{base:.2f} 厘米；K5 的线就是它（不比线性插值离真人更远）")
res = {}
for f in ("C_pull.json", "B_pull.json", "C_nopull.json", "D_jump.json", "A_linear.json", "real.json"):
    try: R = L(f)
    except FileNotFoundError: print(f"== {NAMES[f]}：没有结果"); continue
    print(f"== {NAMES[f]}")
    ok = 0
    for p, v in R.items():
        s = v["summary"]; x = fails(s); ok += not x
        print(f"   {p}: 跳起来 {s['跳起来']:.2f} | " + " | ".join(f"{k} {s[k][0] if s[k] else None}" for k in ("预备下沉 米", "腾空 秒", "升高 米", "下落加速度", "落地脚滑", "加速度峰", "和真人差 厘米", "关键帧误差 厘米")) + f" → {x or '全部满足'}")
    res[f] = (ok, len(R))
    if f in ("C_pull.json", "B_pull.json"): print(f"   满足的种子 {ok}/{len(R)} → {'成立' if ok >= 2 else '不成立'}")
print("== 结论")
c = res.get("C_pull.json", (0, 0))[0] >= 2; b = res.get("B_pull.json", (0, 0))[0] >= 2
print(f"   训练层补间（没见过跳，只给关键姿态）：{'成立' if c else '不成立'}")
print(f"   只靠推理层（不重新训练）：{'成立' if b else '不成立'}")
