"""实验 029 按登记逐条判定。用法（在 motion/ 下）: python model/judge029.py"""
import json, sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge023 as J23, judge024 as J24
ARM = [f"runs/e029_s{s}" for s in range(3)]
load = lambda r, f: json.load(open(f"{r}/{f}", encoding="utf-8"))


def r_fails(e):
    """一个种子：跑动中起跳不满足的项目（空 = 全部满足）。"""
    s = e["跑动中起跳"]; tf = e["jstats"]["run"]["tf"]; f = []
    if s["成功"] < 8 or s["多跳"] > 1: f.append(f"R1 成功{s['成功']}/{s['n']} 多跳{s['多跳']}")
    if s["成功"] == 0: return f
    m = lambda k: s[k][0] if s.get(k) else None
    if s["单脚蹬地"] < 0.8 * s["成功"]: f.append(f"R2 单脚蹬地{s['单脚蹬地']}/{s['成功']}")
    if abs(m("late")) > 3: f.append(f"R3 离地比安排晚{m('late')}帧")
    if abs(m("fl") - tf) > 0.10 + 1e-9: f.append(f"R4 腾空{m('fl')}（指令{round(tf, 3)}）")
    if m("clear") < 0.40: f.append(f"R5 脚越过的高度{m('clear')}")
    if m("skate") > s["平常跑"]["skate"] + 0.15: f.append(f"R6 脚滑{m('skate')}（平常跑{s['平常跑']['skate']}）")
    if m("acc") > 60: f.append(f"R6 加速度峰值{m('acc')}")
    if m("hip") is None or m("hip") < -0.08: f.append(f"R7 落地后骨盆高度变化{m('hip')}")
    if m("speed") is None or abs(m("speed") - 3.0) > 0.6: f.append(f"R7 落地后速度{m('speed')}")
    idle = e["没按键时长腾空"]
    if any(idle.values()) or s["平常跑长腾空"]: f.append(f"R8 没按键时长腾空{idle} 对照跑{s['平常跑长腾空']}")
    return f


if __name__ == "__main__":
    print("== R 跑着跳过障碍（3 个种子至少 2 个满足 R1–R8）")
    E = [load(r, "eval029.json") for r in ARM]; fails = [r_fails(e) for e in E]; ok = sum(not x for x in fails); R = ok >= 2
    for s, (e, x) in enumerate(zip(E, fails)):
        q = e["跑动中起跳"]; print(f"   种子 {s}: 成功 {q['成功']}/{q['n']} 单脚蹬地 {q['单脚蹬地']} 腾空 {q['fl']} 越过 {q['clear']} 晚 {q['late']} 脚滑 {q['skate']}（平常跑 {q['平常跑']['skate']}）加速度 {q['acc']} → {x or '全部满足'}")
    print(f"   满足的种子 {ok}/3 → {'成立' if R else '不成立'}")
    print("== W 没学坏走跑（实验 023 的三条，对照同样 6 个模型；没按键时双脚离地见 R8）")
    Rf = [J23.load(r) for r in J23.REF]; A = [J23.load(r) for r in ARM]
    assert all(a["程序定位置"] and a["接法"] == "glide5" for a in A)
    hs = []
    for key, nm in (("skate", "脚滑"), ("acc", "加速度峰")):
        over, better = J23.compare(A, Rf, key, "本实验"); hs.append(len(over) <= 2); print(f"   {nm} 超出 {len(over)} 项 {over or ''} → {'成立' if hs[-1] else '不成立'}；比对照全部都小的有 {better} 项")
    n3 = sum(not J23.absolute(a, Rf) for a in A); hs.append(n3 >= 2)
    for s, a in enumerate(A): print(f"   种子 {s} 绝对线不满足: {J23.absolute(a, Rf) or '无'}")
    W = all(hs); print(f"   绝对线 {n3}/3 → {'成立' if n3 >= 2 else '不成立'}；W {'成立' if W else '不成立'}")
    print("== 结论")
    print(f"   跑着跳过障碍：{'可行（在这 10 次数据上）' if R and W else '这次没做成'}")
    print("== 只报告：站着起跳（实验 024 的量法和线）")
    try: J24.jump_part(ARM, "本实验")
    except FileNotFoundError: print("   （没有 eval024.json）")
