"""实验 030 按登记逐条判定。用法（在 motion/ 下）: python model/judge030.py
加权组 runs/e030_fast_s{0,1,2}，对照组 runs/e030_ctl_s{0,1,2}（都从 runs/e029_s1 接着训练），基线 runs/e029_s1。每组 3 个种子至少 2 个满足才算这一组满足。"""
import json, sys, os, io, contextlib
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge023 as J23, judge029 as J29
BASE = "runs/e029_s1"; GROUPS = {"加权组": [f"runs/e030_fast_s{s}" for s in range(3)], "对照组": [f"runs/e030_ctl_s{s}" for s in range(3)]}
load = lambda r, f: json.load(open(f"{r}/{f}", encoding="utf-8"))


def w_over(run, Rf):
    """一个模型：与对照 6 个模型比，脚滑、加速度峰超出的项数（实验 029 的量法，单个种子）。"""
    a = J23.load(run)
    with contextlib.redirect_stdout(io.StringIO()):
        return {k: len(J23.compare([a], Rf, k, "")[0]) for k in ("skate", "acc")}, J23.absolute(a, Rf)


if __name__ == "__main__":
    Rf = [J23.load(r) for r in J23.REF]
    b30 = load(BASE, "eval030.json"); bw, _ = w_over(BASE, Rf)
    print(f"== 基线 种子 1 原模型：2.5–3.1 最低腾空 {b30['最低_25_31']*100:.0f}%，走跑超出 脚滑 {bw['skate']} 项、加速度 {bw['acc']} 项")
    res = {}
    for g, runs in GROUPS.items():
        print(f"== {g}")
        res[g] = []
        for s, r in enumerate(runs):
            e = load(r, "eval030.json"); ctl = load(GROUPS["对照组"][s], "eval030.json")
            f1 = e["最低_25_31"] >= 0.25
            f2 = e["最低_24_32"] - ctl["最低_24_32"] >= 0.15
            wo, ab = w_over(r, Rf); W = wo["skate"] <= bw["skate"] and wo["acc"] <= bw["acc"] and not ab
            rf = J29.r_fails(load(r, "eval029.json")); R = not rf
            res[g].append(dict(F1=f1, F2=f2, W=W, R=R))
            print(f"   种子 {s}: 腾空 " + " ".join(f"{v}:{o['air']*100:.0f}%" for v, o in e["快跑"].items()) +
                  f" | F1 最低 {e['最低_25_31']*100:.0f}% {'✓' if f1 else '✗'} | F2 比对照高 {(e['最低_24_32']-ctl['最低_24_32'])*100:.0f} 点 {'✓' if f2 else '✗'}"
                  f" | W 脚滑 {wo['skate']} 加速度 {wo['acc']} 绝对线 {ab or '满足'} {'✓' if W else '✗'} | R {'✓' if R else rf}")
    ok = lambda g, k: sum(x[k] for x in res[g]) >= 2
    print("== 结论")
    for g in GROUPS: print(f"   {g}: " + " ".join(f"{k} {'成立' if ok(g, k) else '不成立'}" for k in ("F1", "F2", "W", "R")))
    if ok("对照组", "F1"): print("   对照组也满足 F1 → 洞是训练不够，不是数据比例的问题")
    if all(ok("加权组", k) for k in ("F1", "F2", "W", "R")): print("   快跑加权补上了这个洞，走跑和跑着跳没有变差")
    elif ok("加权组", "F1") and ok("加权组", "F2"): print("   补上了洞，但有代价（见上面 W、R）")
    else: print("   这次没补上")
    print("== 只报告：实验 029 的原 W 线（超出不多于 2 项）")
    for g, runs in GROUPS.items(): print(f"   {g}: " + "；".join(f"种子{s} 脚滑{w_over(r, Rf)[0]['skate']} 加速度{w_over(r, Rf)[0]['acc']}" for s, r in enumerate(runs)))
