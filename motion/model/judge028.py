"""实验 028 按登记逐条判定。用法（在 motion/ 下）: python model/judge028.py"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge024 as J24
ARM = [f"runs/e028_s{s}" for s in range(3)]
E024 = [f"runs/e024_s{s}" for s in range(3)]; E027 = [f"runs/e027_s{s}" for s in range(3)]
T_OFF = 9.69      # 撤下处：真实的 56 次跳（locomotion4，换成同一副骨架）在落地后 0.5 秒前后 3 帧的加速度峰，第 95 百分位
T_ON = {"原地": 22.52, "向前": 27.34}      # 按键处：不超过实验 024（一个模型全学）3 个种子中最大的那个（两种做法按键前后相同）。真实数据第 95 百分位是 12.63，实验 024 也都超出，登记时已写明
load = lambda r, f: json.load(open(f"{r}/{f}", encoding="utf-8"))

if __name__ == "__main__":
    print("== I 底座不变（没按跳的 4 个场景与底座逐位相同；3 个种子都要）")
    E28 = [load(r, "eval028.json") for r in ARM]; I = all(all(v["逐位相同"] for v in e["I"].values()) for e in E28)
    for r, e in zip(ARM, E28): print(f"   {r}（底座 {e['底座']}）: {e['I']}")
    print(f"   I {'成立' if I else '不成立：实现有错，下面的结果不作数'}")
    print("== J 跳（线与实验 024 相同）")
    J, E = J24.jump_part(ARM, "本实验")
    nseed = lambda runs: sum(sum(not J24.g(load(r, "eval024.json")["做法"][m][c]) for r in runs) for m in ("engine", "model") for c in ("向前", "原地"))
    print(f"== T 衔接（每格 3 个种子至少 2 个：按键处中位 ≤ 实验 024 的最大值 {T_ON}，且撤下处中位 ≤ {T_OFF}）")
    T = {}
    for m in ("engine", "model"):
        for c in ("向前", "原地"):
            v = [e["T"][m][c] for e in E28]; ok = sum(x["按键"] <= T_ON[c] and x["撤下"] <= T_OFF for x in v); T[(m, c)] = ok >= 2
            print(f"   {J24.NAMES[m]} · {c}: " + "；".join(f"种子 {s} 按键 {x['按键']} 撤下 {x['撤下']}" for s, x in enumerate(v)) + f" → {ok}/3 {'成立' if ok >= 2 else '不成立'}")
    idle = [e["没按键时双脚同时离地的次数"] for e in E]; print("   没按键时双脚离地（只报告）：", idle)
    print("== 和实验 024、027 比（同样的跳的量法）")
    n28, n24, n27 = nseed(ARM), nseed(E024), nseed(E027)
    cells = sum(J.values()); print(f"   跳成立的格子：本实验 {cells}，实验 024 0，实验 027 0；四格合计满足 G 线的种子数：本实验 {n28}，实验 024 {n24}，实验 027 {n27}")
    for lab, runs in (("实验 024", E024), ("实验 027", E027)):
        try:
            for r in runs:
                e = load(r, "eval028.json"); print(f"   只报告 {r} 的 T：" + "；".join(f"{J24.NAMES[m][:4]}·{c} 按键 {e['T'][m][c]['按键']} 撤下 {e['T'][m][c]['撤下']}" for m in ("engine", "model") for c in ("向前", "原地")))
        except FileNotFoundError: print(f"   （{lab} 没有 eval028.json）")
    print("== 结论")
    good = [k for k in J if J[k] and T[k]]
    if not I: print("   I 不成立：实现有错，本实验不下结论")
    elif good: print("   跳分支可用的格子：" + "、".join(f"{J24.NAMES[m]} · {c}" for m, c in good) + " → 以后的跳走这条路（走跑模型不动）")
    elif n28 > n24: print(f"   没有格子同时满足 J 和 T，但满足 G 线的种子数比实验 024 多（{n28} > {n24}）→ 方向对，还不够")
    else: print(f"   没有格子同时满足 J 和 T，满足 G 线的种子数也不比实验 024 多（{n28} ≤ {n24}）→ 结构不是瓶颈，下一步查数据")
