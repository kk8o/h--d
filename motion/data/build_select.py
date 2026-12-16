"""按人工入选清单（data/jump_selection.json）建跳的数据，写 dataset/locomotion7.npz 和 dataset/jump_events7.json。

用法（在 motion/ 下）: python -I data/build_select.py <cmu目录>

- 前面的走跑片段与 locomotion3 完全相同（因而也与 locomotion4 的前 n3 个片段相同），头没有校正（实验 027 的校正判为不比实验 024 好）。
- 清单里已在 locomotion4 的跳（按片段名和离地帧对上）：窗口、三个时刻原样拿 locomotion4 的，逐位相同。
- 清单里新的 CMU 跳：按 build_jumps 的放宽规则（--relax 的空档）找到那一次腾空，同样的方法截窗口、定三个时刻。
- ACCAD：data/accad.py 转换（含地面校正）、投到标准骨长，整段使用；双脚离地 5–24 帧的段里骨盆升得最高的就是这次跳，预备开始按 build_jumps 的规则定。
每次跳 kind = 4；jump_ev 记 (预备开始, 离地, 落地)；来源 source：2 = CMU，3 = ACCAD。
"""
from __future__ import annotations
import sys, os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "model"))
import build_jumps as BJ, accad, features as F
from cmu import Skeleton, load_amc

G = 9.81


def prep_start(P, a):
    """预备开始：与 build_jumps.events 相同（离地前 24 帧里骨盆最低处往前找，直到骨盆回到站姿高度 1.5 厘米以内，最多离地前 30 帧）。"""
    y = P[:, 0, 1]; s0 = max(a - 24, 1); y0 = float(np.median(y[max(a - BJ.PRE, 0):max(a - 24, 3)]))      # ACCAD 有的段开头 0.5 秒就起跳：窗口按能拿到的截
    m = s0 + int(np.argmin(y[s0:a])); o = m
    while o > max(a - 30, 1) and y[o] < y0 - 0.015: o -= 1
    return o, float(y0 - y[m])


def load_cmu(base, subj, trial):
    """与 build_jumps 相同：先按 120 帧/秒读，腾空时下落加速度约 4 倍重力的是 60 帧/秒的受试者，重读。"""
    sk = Skeleton(os.path.join(base, subj, f"{subj}.asf")); meta = json.load(open(os.path.join(base, subj, "meta.json"), encoding="utf-8"))
    for step in (4, 2):
        Ps = {}
        for t in meta["trials"]:
            amc = os.path.join(base, subj, f"{subj}_{t}.amc")
            if not os.path.exists(amc): continue
            try: P = sk.fk(load_amc(amc, step))
            except Exception: continue
            if len(P) < BJ.PRE + BJ.POST + 5 or not np.isfinite(P).all(): continue
            P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2); Ps[t] = P
        acc = [-2 * np.polyfit(np.arange(e["a"], e["b"]) / 30, P[e["a"]:e["b"], 0, 1], 2)[0] for P in Ps.values() for e in BJ.events(P)[0] if e["b"] - e["a"] >= 6]
        if step == 4 and acc and np.median(acc) > 2.2 * G: continue
        return Ps[trial], meta["trials"][trial]


def main():
    sys.stdout.reconfigure(encoding="utf-8"); base = sys.argv[1]
    BJ.GAP.update(BJ.RELAX)
    sel = json.load(open(os.path.join(HERE, "jump_selection.json"), encoding="utf-8"))["清单"]
    d3 = np.load("dataset/locomotion3.npz"); st3 = d3["starts"]
    clips = [d3["pos"][st3[i]:st3[i + 1]] for i in range(len(st3) - 1)]
    names, descs, gaits = list(d3["names"]), list(d3["descs"]), list(d3["gaits"])
    weight, source, kind = list(d3["weight"]), list(d3["source"]), list(d3["kind"]); n3 = len(clips); ev = [[-1, -1, -1]] * n3
    d4 = np.load("dataset/locomotion4.npz"); st4 = d4["starts"]; n4 = list(d4["names"])
    assert int(d4["n3"]) == n3 and np.array_equal(d4["pos"][:st4[n3]], d3["pos"][:st3[n3]])
    canon = F.canon_lengths(d3["pos"], d3["parents"], d3["mirror"])
    rows = []

    def add(W, nm, desc, src, o, a, b, extra):
        W = W.astype(np.float32); clips.append(W); names.append(nm); descs.append(desc); gaits.append(0); weight.append(2.0); source.append(src); kind.append(4); ev.append([o, a, b])
        xz = W[:, 0, [0, 2]].astype(np.float64); sp = np.r_[0, np.linalg.norm(np.diff(xz, axis=0), axis=1) * 30]
        rows.append(dict(name=nm, desc=desc, source=src, n=len(W), o=int(o), a=int(a), b=int(b), tp=(a - o) / 30, fl=(b - a) / 30, rise=float(W[a:b, 0, 1].max() - np.median(W[max(o - 15, 0):o + 1, 0, 1])),
                         dist=float(np.linalg.norm(xz[b] - xz[a])), pre_v=float(np.median(sp[max(a - 30, 0):max(a - 10, 1)])), post_v=float(np.median(sp[min(b + 20, len(W) - 2):b + 45])), **extra))

    for s in sel:
        if s["source"] == "CMU":
            subj, t = s["clip"].split("_"); a = int(s["flight_frame"]); key = f"jump_{subj}_{t}_{a}"
            if key in n4:      # 已在 locomotion4：原样拿过来
                i = n4.index(key); o_, a_, b_ = (int(v) for v in d4["jump_ev"][i])
                add(d4["pos"][st4[i]:st4[i + 1]], key, str(d4["descs"][i]), 2, o_, a_, b_, dict(kind=s["kind"], 来自="locomotion4")); continue
            P, desc = load_cmu(base, subj, t); E, flights = BJ.events(P); e = next(e for e in E if e["a"] == a); b = e["b"]
            lo_ = max([0, a - BJ.PRE_MAX] + [b2 + 20 for a2, b2 in flights if b2 <= a - BJ.GAP["pre"]]); hi_ = min([len(P), b + BJ.POST_MAX] + [a2 - BJ.GAP["hi_off"] for a2, b2 in flights if a2 >= b + BJ.GAP["post"]])
            o = max(e["o"], lo_ + 3); W = P[lo_:hi_].copy(); W[:, :, 1] -= np.percentile(W[:, [4, 8], 1], 2)
            add(W, key, f"CMU {subj}_{t} {desc}", 2, o - lo_, a - lo_, b - lo_, dict(kind=s["kind"], 来自="新截", 原规则判为=e["why"]))
        else:
            f = glob.glob(os.path.join("data", "raw", "accad", "*", s["clip"] + ".bvh")); assert len(f) == 1, s["clip"]
            P = F.project(accad.convert(f[0]), d3["parents"], canon); P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2)
            fl = [r for r in BJ.runs((BJ.clearance(P) > 0.05).all(1), 3) if 5 <= r[1] - r[0] <= 24]
            a, b = max(fl, key=lambda r: P[r[0]:r[1], 0, 1].max() - np.median(P[:, 0, 1]))      # 骨盆升得最高的那段（Male1 走路时脚也离地 3–6 厘米，最长的离地段不一定是跳）
            o, dip = prep_start(P, a); assert b + F.JUMP_REC < len(P) and o >= 1, (s["clip"], o, a, b, len(P))
            add(P, "accad_" + s["clip"], f"ACCAD {s['clip']}", 3, o, a, b, dict(kind=s["kind"], 来自="ACCAD", 预备下沉=dip, 其他腾空=[(int(x), int(y)) for x, y in fl if (x, y) != (a, b)]))

    starts = np.cumsum([0] + [len(c) for c in clips])
    np.savez_compressed("dataset/locomotion7.npz", kind=np.array(kind), n_base=d3["n_base"], n3=n3, jump_ev=np.array(ev), pos=np.concatenate(clips, 0), starts=starts, names=np.array(names), descs=np.array(descs),
                        gaits=np.array(gaits), weight=np.array(weight, np.float32), source=np.array(source), parents=d3["parents"], joint_names=d3["joint_names"], mirror=d3["mirror"], fps=d3["fps"])
    json.dump(rows, open("dataset/jump_events7.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in rows: print(f"{r['name']:38s} {r['来自']:10s} 预备 {r['tp']:.2f} 腾空 {r['fl']:.2f} 升高 {r['rise']:.2f} 距离 {r['dist']:.2f} 起跳前 {r['pre_v']:.2f} 落地后 {r['post_v']:.2f}")
    q = lambda k, sub: "%.2f（%.2f–%.2f）" % tuple(np.percentile([r[k] for r in sub], p) for p in (50, 10, 90))
    print(f"共 {len(rows)} 次：原地（<0.2 米）{sum(r['dist'] < 0.2 for r in rows)}，向前 {sum(r['dist'] >= 0.2 for r in rows)}；起跳前速度 ≥ 0.4 米/秒 {sum(r['pre_v'] >= 0.4 for r in rows)}，落地后 ≥ 0.4 米/秒 {sum(r['post_v'] >= 0.4 for r in rows)}")
    print("中位（10–90 分位）：预备秒", q("tp", rows), "| 腾空秒", q("fl", rows), "| 升高米", q("rise", rows), "| 距离米", q("dist", rows))


if __name__ == "__main__":
    main()
