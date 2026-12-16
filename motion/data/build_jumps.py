"""在 locomotion3 的基础上加入 CMU 里"站着双脚起跳"的片段，写 dataset/locomotion4.npz（实验 020）。

用法: python data/build_jumps.py <cmu目录>            # 写 locomotion4（实验 020 起用的）
      python data/build_jumps.py <cmu目录> --relax    # 写 locomotion5：不按描述筛片段、单次跳落地后的空档从 54 帧放宽到 45 帧、去掉数字完全相同的重复（2026-12-16 数据检查）
每次跳截一个窗口（起跳前至少 1.2 秒、落地后至少 0.8 秒，窗口里没有别的跳，也不含下一次跳的预备），kind = 4；jump_ev 记 (预备开始, 离地, 落地) 三个帧号（相对窗口起点），其他片段是 −1。
前面的片段与 locomotion3 完全相同。
"""
from __future__ import annotations
import sys, os, re, json, glob, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cmu import Skeleton, load_amc

INC = re.compile(r"jump|hop\b|hopping|leap")
PRE, POST, PRE_MAX, POST_MAX = 36, 54, 60, 75
GAP = dict(pre=PRE, post=POST, hi_off=30, all_trials=False, dedupe=False, skip={}, out="dataset/locomotion4.npz", ev="dataset/jump_events.json")      # 默认 = locomotion4
RELAX = dict(pre=PRE, post=45, hi_off=20, all_trials=True, dedupe=True, skip={"55_15": "模仿走鹃，整段头向后仰约 39°（同一人走路时约 1°）"}, out="dataset/locomotion5.npz", ev="dataset/jump_events5.json")
G = 9.81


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
    """每只脚离地的高度：踝（减去站立时的踝高）和趾里低的那个。"""
    return np.minimum(P[:, [3, 7], 1] - 0.06, P[:, [4, 8], 1])


def events(P):
    """返回 (候选事件, 所有腾空段)。P 已对齐地面，30 帧/秒。"""
    lo = clearance(P); air = (lo > 0.05).all(1); flights = runs(air, 3); out = []
    xz = P[:, 0, [0, 2]]; sp = np.r_[0, np.linalg.norm(np.diff(xz, axis=0), axis=1) * 30]; y = P[:, 0, 1]
    hip = P[:, 1] - P[:, 5]; yaw = np.unwrap(np.arctan2(hip[:, 2], hip[:, 0]))
    for a, b in flights:
        why = None
        if b - a < 5 or b - a > 24: continue
        if a < PRE or b + POST > len(P): continue
        if any((a2 < a and b2 > a - GAP["pre"]) or (a2 > a and a2 < b + GAP["post"]) for a2, b2 in flights if (a2, b2) != (a, b)): why = "连续跳"
        off = [int(np.argmax(lo[a - 15:a + 1, k][::-1] <= 0.05)) for k in (0, 1)]; on = [int(np.argmax(lo[b:b + 15, k] <= 0.05)) for k in (0, 1)]
        y0, y1 = float(np.median(y[a - PRE:a - 24])), float(np.median(y[b + 40:b + POST]))
        sep = lambda t0, t1: float(np.median(np.linalg.norm(P[t0:t1, 3, [0, 2]] - P[t0:t1, 7, [0, 2]], axis=1)))
        e = dict(a=a, b=b, fl=(b - a) / 30, rise=float(y[a:b].max() - y0), dist=float(np.linalg.norm(xz[b] - xz[a])), turn=float(abs(np.degrees(yaw[b + 5] - yaw[a - 5]))),
                 pre_v=float(np.median(sp[a - PRE:a - 18])), post_v=float(np.median(sp[b + 30:b + POST])))
        if why is None:
            if abs(off[0] - off[1]) > 2 or abs(on[0] - on[1]) > 2: why = "单脚起跳或落地"
            elif e["pre_v"] >= 0.4: why = "跳之前不是站着"
            elif e["post_v"] >= 0.4: why = "落地后接着走或跑（留到下一个试验）"
            elif e["turn"] > 45: why = "转身"
            elif abs(y1 - y0) > 0.08: why = "落地高度和起跳不同"
            elif abs(sep(b + 8, b + 20) - sep(a - PRE, a - 24)) > 0.25: why = "两脚间距变了（开合跳）"
            elif e["rise"] < 0.05: why = "升高不到 5 厘米"
            elif y[a - 30:a].min() < 0.6 * y0: why = "跳之前蹲得太深（深蹲等）"
            elif b - a >= 6 and not 6.0 < -2 * np.polyfit(np.arange(a, b) / 30, y[a:b], 2)[0] < 14.0: why = "腾空时不像自由下落（抓着东西等）"
        m = a - 24 + int(np.argmin(y[a - 24:a])); o = m
        while o > a - 30 and y[o] < y0 - 0.015: o -= 1
        e.update(o=o, why=why, dip=float(y0 - y[m]), y0=y0, dy=float(y[b] - y[a]))
        out.append(e)
    return out, flights


def main():
    sys.stdout.reconfigure(encoding="utf-8"); base = sys.argv[1]
    if "--relax" in sys.argv[2:]: GAP.update(RELAX)
    seen = set()
    d = np.load("dataset/locomotion3.npz"); st = d["starts"]
    clips = [d["pos"][st[i]:st[i + 1]] for i in range(len(st) - 1)]
    names, descs, gaits = list(d["names"]), list(d["descs"]), list(d["gaits"])
    weight, source, kind = list(d["weight"]), list(d["source"]), list(d["kind"]); n3 = len(clips); ev = [[-1, -1, -1]] * n3
    why = collections.Counter(); rows = []; fps60 = set(); gs = collections.defaultdict(list)
    for mp in sorted(glob.glob(os.path.join(base, "*", "meta.json")), key=lambda p: int(os.path.basename(os.path.dirname(p)))):
        subj = os.path.basename(os.path.dirname(mp)); meta = json.load(open(mp, encoding="utf-8"))
        want = {t: s for t, s in meta["trials"].items() if (GAP["all_trials"] or INC.search(s.lower())) and f"{subj}_{t}" not in GAP["skip"]}      # skip：看过动作后整段排除的片段
        if not want: continue
        sk = Skeleton(os.path.join(base, subj, f"{subj}.asf")); loaded = {}
        for step in (4, 2):      # 先按 120 帧/秒读；腾空时的下落加速度约 4 倍重力的，是 60 帧/秒的片段，重读
            for t, s in sorted(want.items()):
                amc = os.path.join(base, subj, f"{subj}_{t}.amc")
                if not os.path.exists(amc): continue
                try: P = sk.fk(load_amc(amc, step))
                except Exception: continue
                if len(P) < PRE + POST + 5 or not np.isfinite(P).all(): continue
                P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2); loaded[t] = P
            acc = []
            for P in loaded.values():
                for e in events(P)[0]:
                    if e["b"] - e["a"] >= 6:
                        tt = np.arange(e["a"], e["b"]) / 30; acc.append(-2 * np.polyfit(tt, P[e["a"]:e["b"], 0, 1], 2)[0])
            g = float(np.median(acc)) if acc else float("nan")
            if step == 4 and g > 2.2 * G: fps60.add(subj); loaded = {}; continue
            if acc: gs[subj] = g
            break
        for t, P in loaded.items():
            E, flights = events(P)
            for e in E:
                why[e["why"] or "选用"] += 1
                if e["why"]: continue
                key = (round(e["fl"], 3), round(e["pre_v"], 3), round(e["rise"], 3), round(e["dist"], 3))
                if GAP["dedupe"] and key in seen: why["选用"] -= 1; why["和别的片段数字完全相同（重复）"] += 1; continue
                seen.add(key)
                a, b = e["a"], e["b"]
                lo_ = max([0, a - PRE_MAX] + [b2 + 20 for a2, b2 in flights if b2 <= a - GAP["pre"]]); hi_ = min([len(P), b + POST_MAX] + [a2 - GAP["hi_off"] for a2, b2 in flights if a2 >= b + GAP["post"]])
                e["o"] = max(e["o"], lo_ + 3)      # 上一次跳落地不久就开始预备的：预备开始不早于窗口起点
                W = P[lo_:hi_].copy(); W[:, :, 1] -= np.percentile(W[:, [4, 8], 1], 2)
                sp = np.linalg.norm(np.diff(W[:, 0, [0, 2]], axis=0), axis=1) * 30
                if sp.max() > 9: why["数值异常"] += 1; why["选用"] -= 1; continue
                clips.append(W.astype(np.float32)); names.append(f"jump_{subj}_{t}_{a}"); descs.append(f"CMU {subj}_{t} {want[t]}"); gaits.append(0)
                weight.append(2.0); source.append(2); kind.append(4); ev.append([e["o"] - lo_, a - lo_, b - lo_])
                rows.append(dict(e, subj=subj, name=f"{subj}_{t}", n=len(W), tp=(a - e["o"]) / 30))
    starts = np.cumsum([0] + [len(c) for c in clips])
    np.savez_compressed(GAP["out"], kind=np.array(kind), n_base=d["n_base"], n3=n3, jump_ev=np.array(ev), pos=np.concatenate(clips, 0), starts=starts, names=np.array(names), descs=np.array(descs),
                        gaits=np.array(gaits), weight=np.array(weight, np.float32), source=np.array(source), parents=d["parents"], joint_names=d["joint_names"], mirror=d["mirror"], fps=d["fps"])
    q = lambda k: "%.2f（%.2f–%.2f；%.2f–%.2f）" % tuple(np.percentile([r[k] for r in rows], p) for p in (50, 25, 75, 10, 90))
    print("60 帧/秒的受试者：", sorted(fps60, key=int)); print("各受试者腾空时骨盆的下落加速度（米/秒²）：", {k: round(v, 1) for k, v in gs.items()})
    print("筛选：", dict(why))
    print(f"选用 {len(rows)} 次，{len({r['subj'] for r in rows})} 人，{len({r['name'] for r in rows})} 个片段，共 {sum(r['n'] for r in rows) / 1800:.1f} 分钟；原地（<0.2 米）{sum(r['dist'] < 0.2 for r in rows)} 次，向前等 {sum(r['dist'] >= 0.2 for r in rows)} 次")
    print("按人：", collections.Counter(r["subj"] for r in rows).most_common())
    print("中位（25–75 分位；10–90 分位）：预备时长秒", q("tp"), "| 预备下沉米", q("dip"), "| 腾空秒", q("fl"), "| 升高米", q("rise"), "| 水平距离米", q("dist"), "| 落地时骨盆比离地时高（米）", q("dy"))
    json.dump(rows, open(GAP["ev"], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
