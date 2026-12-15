"""实验 024 按登记逐条判定。用法（在 motion/ 下）: python model/judge024.py"""
import json, sys, os
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge023 as J23
ARM = [f"runs/e024_s{s}" for s in range(3)]
REF20 = [f"runs/e020_s{s}" for s in range(3)]      # 只报告：实验 020（同样带跳，位置由模型定）
NAMES = {"engine": "模型管起跳和落地（腾空时骨盆按抛物线）", "model": "模型全包"}
load = lambda r, f: json.load(open(f"{r}/{f}", encoding="utf-8"))


def g(s):
    """一个种子、一种做法、一个条件：返回不满足的项目（空 = 全部满足）。线与实验 020 相同，只有“脚最低”改成相对站姿，另加 G8 距离。"""
    f = []
    if s["成功"] != s["n"] or s["多跳了一下"]: f.append(f"G1 成功{s['成功']}/{s['n']} 多跳{s['多跳了一下']}")
    if s["成功"] == 0: return f
    m = lambda k: s[k][0] if s.get(k) else None
    tf, d = s["指令"]["腾空"], s["指令"]["位移"]
    if not 0.11 <= m("dip") <= 0.22: f.append(f"G2 下沉{m('dip')}")
    if abs(m("fl") - tf) > 0.07 + 1e-9: f.append(f"G3 腾空{m('fl')}（指令{round(tf, 3)}）")
    if not 0.14 <= m("rise") <= 0.40: f.append(f"G3 升高{m('rise')}")
    if m("g") is None or not 8.8 <= m("g") <= 10.5: f.append(f"G4 下落加速度{m('g')}")
    if m("skate") > 0.26: f.append(f"G5 脚滑{m('skate')}")
    if m("pen_rel") < -0.03: f.append(f"G5 脚最低（相对站姿）{m('pen_rel')}")
    if m("rec") is None or abs(m("rec")) > 0.04: f.append(f"G5 骨盆高度变化{m('rec')}")
    if m("acc") > 40: f.append(f"G6 加速度峰值{m('acc')}")
    if abs(m("total2") - d) > 0.15 + 1e-9: f.append(f"G8 总位移{m('total2')}（指令{d}）")
    return f


def jump_part(runs, label):
    E = [load(r, "eval024.json") for r in runs]; out = {}
    for mode in ("engine", "model"):
        for cond in ("向前", "原地"):
            fails = [g(e["做法"][mode][cond]) for e in E]; ok = sum(not x for x in fails); out[(mode, cond)] = ok >= 2
            print(f"   {label} {NAMES[mode]} · {cond}: 满足的种子 {ok}/3 → {'成立' if ok >= 2 else '不成立'}")
            for s, x in enumerate(fails): print(f"      种子 {s}: {x or '全部满足'}")
    return out, E


if __name__ == "__main__":
    print("== J 跳（每种做法 × 每个条件，3 个种子至少 2 个满足 G1–G6、G8）")
    J, E = jump_part(ARM, "本实验")
    print("== W 没学坏走跑（实验 023 的三条，对照同样 6 个模型）")
    R = [J23.load(r) for r in J23.REF]; A = [J23.load(r) for r in ARM]
    assert all(a["程序定位置"] and a["接法"] == "glide5" for a in A)
    hs = []
    for key, nm in (("skate", "脚滑"), ("acc", "加速度峰")):
        over, better = J23.compare(A, R, key, "本实验"); hs.append(len(over) <= 2); print(f"   {nm} 超出 {len(over)} 项 {over or ''} → {'成立' if hs[-1] else '不成立'}；比对照全部都小的有 {better} 项")
    n3 = sum(not J23.absolute(a, R) for a in A); hs.append(n3 >= 2)
    for s, a in enumerate(A): print(f"   种子 {s} 绝对线不满足: {J23.absolute(a, R) or '无'}")
    idle = [e["没按键时双脚同时离地的次数"] for e in E]; idle_ok = sum(all(v == 0 for v in x.values()) for x in idle) >= 2; hs.append(idle_ok)
    print(f"   绝对线 {n3}/3 → {'成立' if n3 >= 2 else '不成立'}；没按键时双脚离地 {idle} → {'成立' if idle_ok else '不成立'}")
    W = all(hs); print(f"   W {'成立' if W else '不成立'}")
    print("== 结论")
    if not W: print("   W 不成立：这组网络不能替换现有模型，不管跳得怎么样")
    for (mode, cond), v in J.items(): print(f"   {NAMES[mode]} · {cond}: {'可用' if v and W else '不可用'}")
    try:
        print("== 只报告：实验 020 的模型（位置由模型定）用同样的量法")
        jump_part(REF20, "实验 020")
    except FileNotFoundError: print("   （没有实验 020 的 eval024.json）")
