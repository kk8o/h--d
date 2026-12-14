"""实验 020 按登记逐条判定。用法（在 motion/ 下）: python model/judge020.py"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
NAMES = {"canned": "引擎全包", "engine": "模型管起跳和落地", "model": "模型全包"}


def g16(s):
    """一个种子、一种做法、一个条件：返回不满足的项目（空 = G1 到 G6 都满足）。"""
    f = []
    if s["成功"] != s["n"] or s["多跳了一下"]: f.append(f"G1 成功{s['成功']}/{s['n']} 多跳{s['多跳了一下']}")
    if s["成功"] == 0: return f
    m = lambda k: s[k][0] if s[k] else None
    tf = s["指令"]["腾空"]
    if not 0.11 <= m("dip") <= 0.22: f.append(f"G2 下沉{m('dip')}")
    if abs(m("fl") - tf) > 0.07 + 1e-9: f.append(f"G3 腾空{m('fl')}（指令{round(tf, 3)}）")
    if not 0.14 <= m("rise") <= 0.40: f.append(f"G3 升高{m('rise')}")
    if m("g") is None or not 8.8 <= m("g") <= 10.5: f.append(f"G4 下落加速度{m('g')}")
    if m("skate") > 0.26: f.append(f"G5 脚滑{m('skate')}")
    if m("pen") < -0.03: f.append(f"G5 脚最低{m('pen')}")
    if m("rec") is None or abs(m("rec")) > 0.04: f.append(f"G5 骨盆高度变化{m('rec')}")
    if m("acc") > 40: f.append(f"G6 加速度峰值{m('acc')}")
    return f


def f2(c, e):
    """实验 019 的 F2：c 是对照（实验 015 同种子），e 是本实验；都取“新规则”。"""
    C, E, fails = c["新规则"], e["新规则"], []
    for g in ("走", "跑"):
        a, b = C["匀速"][g], E["匀速"][g]
        if not 0.95 <= b["follow"] <= 1.05: fails.append(f"匀速{g}跟随{b['follow']}")
        if b["skate"] > a["skate"] * 1.1 + 1e-9: fails.append(f"匀速{g}脚滑{b['skate']}>{a['skate']}x1.1")
    for g in ("慢走", "走", "跑"):
        b = E["起步"][g]
        if b["ok"] != b["n"] or abs(b["end_dev"]) > 0.15: fails.append(f"起步{g}")
        b = E["停步"][g]
        if b["ok"] != b["n"] or b["end_speed"] >= 0.10: fails.append(f"停步{g}")
    t = E["停步"]["慢走"]["t"]
    if not 0.17 <= t <= 0.89: fails.append(f"慢走停步用时{t}")
    t = E["停步"]["走"]["t"]
    if not 0.47 <= t <= 1.67: fails.append(f"走停步用时{t}")
    d = E["停步"]["走"]["dist"]
    if not 0.30 <= d <= 0.63: fails.append(f"走停步距离{d}")
    for k, b in E["换方向"].items():
        a = C["换方向"][k]
        if not 0.8 <= b["follow"] <= 1.2: fails.append(k + "跟随")
        if b["yaw_dev"] >= 20: fails.append(k + "偏转")
        if b["min_pelvis"] < 0.85: fails.append(k + "骨盆")
        if b["settle"] is None: fails.append(k + "未到位")
        if b["skate"] > a["skate"] * 1.2 + 1e-9: fails.append(f"{k}脚滑{b['skate']}>{a['skate']}x1.2")
    for k, b in E["转弯"].items():
        a = C["转弯"][k]
        if abs(b["v"] / b["want"] - 1) > 0.10: fails.append(k + "末速")
        if b["min_pelvis"] < 0.85: fails.append(k + "骨盆")
        if b["skate"] > a["skate"] * 1.1 + 1e-9: fails.append(f"{k}脚滑{b['skate']}>{a['skate']}x1.1")
        if b["dev"] > a["dev"] + 0.3 + 1e-9: fails.append(f"{k}偏离{b['dev']}>{a['dev']}+0.3")
    return fails


if __name__ == "__main__":
    R = [json.load(open(f"runs/e020_s{s}/eval020.json", encoding="utf-8")) for s in range(3)]
    for mode in NAMES:
        for cond in R[0]["做法"][mode]:
            fs = [g16(R[s]["做法"][mode][cond]) for s in range(3)]; n = sum(1 for f in fs if not f)
            judged = R[0]["做法"][mode][cond]["指令"]["计入判定"]
            print(f"== {NAMES[mode]} / {cond}: {n}/3 个种子满足 → {'成立' if n >= 2 else '不成立'}{'' if judged else '（只报告）'}")
            for s in range(3):
                x = R[s]["做法"][mode][cond]; md = {k: (x[k][0] if x.get(k) else None) for k in ("prep", "dip", "fl", "rise", "dist", "total", "g", "skate", "settle", "pen", "rec", "acc")}
                print(f"   种子 {s}: 成功 {x['成功']}/{x['n']} 多跳 {x['多跳了一下']} 没站稳 {x['没站稳']} {md}")
                print(f"      不满足: {fs[s] or '无'}")
    ok7 = 0
    for s in range(3):
        idle = R[s]["没按键时双脚同时离地的次数"]
        c = json.load(open(f"runs/e015_s{s}/eval019.json", encoding="utf-8")); e = json.load(open(f"runs/e020_s{s}/eval019.json", encoding="utf-8"))
        fl = f2(c, e) + [f"没按键时离地 {k} {v} 次" for k, v in idle.items() if v]
        ok7 += not fl
        print(f"== G7 种子 {s}: 没按键时离地 {idle}；侧移 对照/本实验 {[(g, c['新规则']['起步'][g]['lat'], e['新规则']['起步'][g]['lat']) for g in ('慢走', '走', '跑')]}")
        print(f"   不满足: {fl or '无'}")
    print(f"== G7: {ok7}/3 个种子满足 → {'成立' if ok7 >= 2 else '不成立'}")
