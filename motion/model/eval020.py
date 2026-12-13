"""实验 020：站着起跳，三种做法的对比。

用法:
  python model/eval020.py real                      量真人的跳（数据集里选用的那些），写 runs/e020_real.json
  python model/eval020.py runs/e020_s0 [...]        量模型：三种做法 × 各条件 × 10 次按键，写 runs/<x>/eval020.json

三种做法：
  canned  引擎全包：按键后直接播一段真人的跳（挑腾空时长和位移最接近指令的一段），头尾各用 6 帧和模型的站姿过渡；模型不参与
  engine  模型管起跳和落地，腾空期间骨盆高度按抛物线走（eval001.rollout 的 jump["air"]="engine"）
  model   模型全包
"""
from __future__ import annotations
import sys, os, json, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F

FPS = F.FPS
COND = [("原地", 0.0, None, None, True), ("向前", 1.0, None, None, True),            # (名字, 水平总位移 米, 腾空 秒, 预备 秒, 是否计入判定)；None = 数据的中位数
        ("向前·跳高一点", 1.0, 0.5, None, False), ("向前·预备快一点", 1.0, None, 0.45, False)]
N_PRESS = 10
BLEND = 6


def runs(m, n):
    out = []; t = 0
    while t < len(m):
        if m[t]:
            e = t
            while e < len(m) and m[e]: e += 1
            if e - t >= n: out.append((t, e))
            t = e
        else: t += 1
    return out


def clearance(P):
    return np.minimum(P[:, [3, 7], 1] - 0.06, P[:, [4, 8], 1])


def measure(A, o):
    """A: (T,22,3) 世界坐标；o: 按键（预备开始）的帧。量这一次跳。"""
    T = len(A); y = A[:, 0, 1]; xz = A[:, 0, [0, 2]]; y0 = float(np.median(y[max(o - 15, 0):o + 1]))
    air = (clearance(A) > 0.05).all(1); fl = [r for r in runs(air, 3) if o <= r[0] < o + 60]
    if not fl or fl[0][1] - fl[0][0] < 5: return dict(ok=False)
    a, b = fl[0]; e = min(b + 30, T - 1)
    V = np.zeros_like(A); V[1:] = (A[1:] - A[:-1]) * FPS
    feet = A[b:e + 1][:, F.FEET]; hv = np.linalg.norm(V[b:e + 1][:, F.FEET][:, :, [0, 2]], axis=-1); low = feet[:, :, 1] < F.FOOT_H
    ps = np.linalg.norm(V[:, 0], axis=1); settle = None
    for t in range(b, min(b + 60, T - 15)):
        if ps[t:t + 15].max() < 0.15: settle = (t - b) / FPS; break
    acc = np.zeros(T); acc[1:-1] = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1).mean(1) * FPS * FPS
    return dict(ok=True, extra=len([r for r in fl[1:] if r[0] < b + 45]), prep=(a - o) / FPS, dip=float(y0 - y[o:a + 1].min()), fl=(b - a) / FPS, rise=float(y[a:b].max() - y0),
                dist=float(np.linalg.norm(xz[b] - xz[a])), total=float(np.linalg.norm(xz[min(b + F.JUMP_REC, T - 1)] - xz[o])),
                g=float(-2 * np.polyfit(np.arange(a, b) / FPS, y[a:b], 2)[0]) if b - a >= 6 else None,
                skate=float(hv[low].mean()) if low.any() else None, settle=settle, pen=float(A[o:e + 1][:, F.FEET, 1].min()),
                rec=float(np.median(y[min(b + 30, T - 2):min(b + 45, T)]) - y0), acc=float(acc[o:e + 1].max()))


KEYS = [("预备时长 秒", "prep"), ("预备下沉 米", "dip"), ("腾空 秒", "fl"), ("升高 米", "rise"), ("腾空时水平距离 米", "dist"), ("总位移 米", "total"), ("腾空时下落加速度 米/秒²", "g"),
        ("落地后 1 秒内贴地脚的水平速度 米/秒", "skate"), ("落地到站稳 秒", "settle"), ("脚的最低高度 米", "pen"), ("站稳后骨盆高度变化 米", "rec"), ("关节加速度峰值 米/秒²", "acc")]


def summary(rows):
    ok = [r for r in rows if r.get("ok")]; out = dict(n=len(rows), 成功=len(ok), 多跳了一下=sum(1 for r in ok if r["extra"]))
    for _, k in KEYS:
        v = [r[k] for r in ok if r[k] is not None]
        out[k] = [round(float(np.percentile(v, p)), 3) for p in (50, 10, 25, 75, 90)] if v else None
    out["没站稳"] = sum(1 for r in ok if r["settle"] is None)
    return out


def real_clips(canon=None):
    d = np.load("dataset/locomotion4.npz"); st, n3, ev = d["starts"], int(d["n3"]), d["jump_ev"]; out = []
    for i in range(n3, len(st) - 1):
        c = d["pos"][st[i]:st[i + 1]].astype(np.float64)
        if canon is not None: c = F.project(c, d["parents"], canon); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
        out.append((str(d["names"][i]), c, tuple(int(v) for v in ev[i])))
    return out


def real():
    rows = [dict(measure(c, o), name=n) for n, c, (o, a, b) in real_clips()]
    g = {"全部": rows, "原地（总位移 < 0.3 米）": [r for r in rows if r.get("ok") and r["total"] < 0.3], "向前等（总位移 ≥ 0.3 米）": [r for r in rows if r.get("ok") and r["total"] >= 0.3]}
    res = {k: summary(v) for k, v in g.items()}
    json.dump(res, open("runs/e020_real.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, s in res.items():
        print(f"== 真人 {k}: {s['n']} 次，量得出的 {s['成功']} 次，多跳了一下 {s['多跳了一下']}，没站稳 {s['没站稳']}")
        for nm, kk in KEYS: print(f"   {nm}: 中位 {s[kk][0]}（10–90 分位 {s[kk][1]}–{s[kk][4]}；25–75 分位 {s[kk][2]}–{s[kk][3]}）" if s[kk] else f"   {nm}: —")


def presses():
    """10 次按键：偶数次从起始站姿直接跳；奇数次先走一段、停下、站 2.5 秒再跳（停下时的步伐周期各不相同）。返回 (总秒数, sched, 按键时刻)。"""
    out = []
    for k in range(N_PRESS):
        if k % 2 == 0: t = 1.0 + 0.2 * k; out.append((t + 4.0, None, t))
        else: t1 = 2.5 + 0.2 * k; out.append((t1 + 2.5 + 4.0, [(0.5, 1.3, (0, 1), 0, 0), (t1, 0.0, (0, 1), 0, 0)], t1 + 2.5))
    return out


def canned(A, roots, o, clip, ev):
    """引擎全包：从第 o 帧起播 clip（真人的一次跳，已换成同一副骨架），之后回到模型的站姿（整体平移到落点）。A 是模型一直站着的帧。"""
    co, ca, cb = ev; ce = min(cb + F.JUMP_REC + 15, len(clip) - 1); seg = clip[co:ce + 1].copy(); L = len(seg)
    fc = F.facing(clip)[co]; yc = math.atan2(fc[0], fc[1]); fm = F.facing(A[max(o - 20, 0):o + 20])[min(o, 20)]; ym = math.atan2(fm[0], fm[1])
    rel = seg[:, :, [0, 2]] - seg[0, 0, [0, 2]]; w = F.to_world(F.to_local(rel, yc), ym)      # 把片段转到模型当时的朝向，骨盆对齐
    seg[:, :, 0] = w[..., 0] + A[o, 0, 0]; seg[:, :, 2] = w[..., 1] + A[o, 0, 2]
    out = A.copy(); n = min(L, len(A) - o); out[o:o + n] = seg[:n]
    shift = np.array([seg[-1, 0, 0] - A[o, 0, 0], 0.0, seg[-1, 0, 2] - A[o, 0, 2]]); out[o + n:] = A[o + n:] + shift
    for k in range(BLEND):      # 头尾各 6 帧，按关节位置线性过渡
        f = (k + 1) / (BLEND + 1)
        if k < n: out[o + k] = (1 - f) * A[o + k] + f * seg[k]
        j = o + n - BLEND + k
        if o + BLEND <= j < len(A): out[j] = (1 - f) * seg[j - o] + f * (A[j] + shift)
    return out


def evaluate(run):
    import eval001 as E, lead as LDM
    from plan import NEW
    LDM.RULES = True; S = E.load(run); assert S["jump"], "这个模型没有跳的输入"
    js = S["jstats"]; clips = real_clips(S["canon"]); meas = [dict(measure(c, ev[0]), i=i) for i, (n, c, ev) in enumerate(clips)]
    res = {"jstats": js, "做法": {}}; P = presses()
    for mode in ("canned", "engine", "model"):
        res["做法"][mode] = {}
        for name, d, tf, tp, judged in COND:
            rows = []
            for sec, sched, t in P:
                o = int(round(t * FPS))
                if mode == "canned":
                    A, cons, roots, _ = E.rollout(S, sec, sched=sched, plan=NEW)
                    want_tf = tf or js["tf"]; cand = [m for m in meas if m.get("ok") and ((m["total"] < 0.3) if d < 0.3 else (0.7 <= m["total"] <= 1.3))]
                    best = min(cand, key=lambda m: abs(m["fl"] - want_tf) + 0.3 * abs(m["total"] - d)); A = canned(A, roots, o, clips[best["i"]][1], clips[best["i"]][2])
                else:
                    A, cons, roots, _ = E.rollout(S, sec, sched=sched, plan=NEW, jump=dict(t=t, tf=tf, tp=tp, d=d, air=mode))
                rows.append(measure(A, o))
            s = summary(rows); s["指令"] = dict(位移=d, 腾空=tf or js["tf"], 预备=tp or js["tp"], 计入判定=judged); res["做法"][mode][name] = s
            print(run, mode, name, f"成功 {s['成功']}/{s['n']} 多跳 {s['多跳了一下']} 没站稳 {s['没站稳']} |", " | ".join(f"{nm.split(' ')[0]} {s[k][0]}" for nm, k in KEYS if s[k]), flush=True)
    # 不按跳的时候不该自己跳：站 20 秒、走 20 秒，数双脚同时离地的次数
    idle = {}
    for nm, sched in (("站 20 秒", None), ("走 20 秒", [(1.0, 1.3, (0, 1), 0, 0)])):
        A, _, _, _ = E.rollout(S, 20, sched=sched, plan=NEW); idle[nm] = len(runs((clearance(A) > 0.05).all(1), 5))
    res["没按键时双脚同时离地的次数"] = idle; print(run, "没按键时双脚离地：", idle, flush=True)
    json.dump(res, open(os.path.join(run, "eval020.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "real": real()
    else:
        for r in sys.argv[1:]: evaluate(r)
