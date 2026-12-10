"""实验 007 之后的审查（事后核对，不在登记里）。只用校准半边（编号偶数的片段）。
用法（在 motion/ 下）: python experiments/007-audit.py
"""
import sys, json, importlib.util
import numpy as np
sys.path.insert(0, "model")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R4 = load("e004", "experiments/004-run.py"); R7 = load("e007", "experiments/007-run.py")
sys.stdout.reconfigure(encoding="utf-8")
C = [c for c in R7.clips() if c["i"] % 2 == 0]


def episodes(P, merge=0):
    sp, D, strike, com = R7.signals(P); unb = D > 0; T = len(P)
    if merge:                                            # 把不超过 merge 帧的"平衡"空隙并进失衡段
        t = 0
        while t < T:
            if not unb[t]:
                e = t
                while e < T and not unb[e]: e += 1
                if t > 0 and e < T and e - t <= merge: unb[t:e] = True
                t = e
            else: t += 1
    out = []; t = 0
    while t < T:
        if unb[t]:
            e = t
            while e < T and unb[e]: e += 1
            if t > 0 and e < T: out.append(((e - t) / 30, float(sp[t:e].mean()), bool(strike[max(e - 3, 0):e + 3].any()), bool(strike[max(t - 3, 0):t + 3].any())))
            t = e
        else: t += 1
    return out, unb, sp


def slow_stats(clips, merge=0, rev=False):
    E = []
    for c in clips:
        if len(c["P"]) >= 60: E += [e for e in episodes(c["P"][::-1] if rev else c["P"], merge)[0] if e[1] < 1.0]
    d = np.array([e[0] for e in E]); return dict(个数=len(E), 时长中位=round(float(np.median(d)), 3), 时长90分位=round(float(np.percentile(d, 90)), 3), 以落脚结束=round(float(np.mean([e[2] for e in E])), 3), 以落脚开始=round(float(np.mean([e[3] for e in E])), 3))


print("一、基准（校准半边，速度低于 1.0 的失衡段）", slow_stats(C))
print("二、倒放", slow_stats(C, rev=True))
print("三、失衡段闪烁：并掉 ≤2 帧的空隙", slow_stats(C, merge=2), "；≤4 帧", slow_stats(C, merge=4))
for m in (0.04, 0.12):
    R7.MARGIN = m; n = np.zeros(4); u = np.zeros(4)
    for c in C:
        a = R7.analyse(c)
        if a: n += a["bin_n"]; u += a["bin_unb"]
    print(f"四、脚的外扩 {m} 米：各档失衡占比", np.round(u / n, 3), slow_stats(C))
R7.MARGIN = 0.08
idle = [c for c in C if c["kind"] == 3]; walk = [c for c in C if c["kind"] == 0 and c["gait"] == 0][::5]
F = {"真人原地": [w for c in idle for w in R4.windows(c)], "雕像被推 0.3": [w for c in idle for w in R4.statue(c, 0.3)], "雕像被推 0.6": [w for c in idle for w in R4.statue(c, 0.6)], "雕像被推 1.0": [w for c in idle for w in R4.statue(c, 1.0)],
     "雕像被推 2.0": [w for c in idle for w in R4.statue(c, 2.0)], "斜站 25 度": [w for c in idle for w in R4.tilted(c, 25)], "真人向前走": [w for c in walk for w in R4.windows(c)], "横着滑行": [w for c in walk for w in R4.glide(c)]}
print("五、假动作在时间尺子下（每个 2 秒窗口）")
for name, W in F.items():
    has = []; nostep = []; frac = []; moved = []
    for w in W:
        E, unb, sp = episodes(w); has.append(bool(E) or bool(unb.any())); nostep.append(any(not e[2] for e in E) or bool(unb[-1] and unb.any() and not E)); frac.append(float(unb.mean()))
        moved.append(float(np.linalg.norm(w[-1, 0, [0, 2]] - w[0, 0, [0, 2]])))
    print(f"  {name}: 窗口 {len(W)}，出现过失衡 {np.mean(has):.2f}，有失衡段不是以落脚结束 {np.mean(nostep):.2f}，失衡帧占比 {np.mean(frac):.3f}，身体移动 {np.median(moved):.2f} 米")

# 六、"没有一只脚踩实的时候，身体应该只受重力"：看没有脚踩住的帧上，需要的竖直地面力（体重的倍数；腾空应接近 0，被地面托着是 1）
import physcheck as PC
print("六、没有脚踩住的帧上需要的竖直地面力")
for pv in (0.6, 0.3):
    R7.PLANT_V = pv
    def fv_noplant(P):
        sp, D, strike, com = R7.signals(P); m, x = PC.measure(P); k = np.isinf(D); k[:2] = False; k[-2:] = False; return x["fv"][k], sp[k], float(k.mean())
    for b, name in enumerate(R7.BIN):
        vals = []
        for c in C:
            if len(c["P"]) >= 60:
                f, s, _ = fv_noplant(c["P"]); vals.append(f[np.digitize(s, R7.EDGES) == b])
        vals = np.concatenate(vals)
        if len(vals) > 30: print(f"  踩住的速度线 {pv}：真人 {name}：{len(vals)} 帧，竖直力分位 10/50/90 = {np.round(np.percentile(vals, [10, 50, 90]), 2)}，超过 0.5 的比例 {np.mean(vals > 0.5):.2f}")
    for name in ("雕像被推 0.3", "雕像被推 0.6", "雕像被推 1.0", "横着滑行", "真人向前走", "真人原地"):
        r = [fv_noplant(w) for w in F[name]]; vals = np.concatenate([a for a, _, _ in r]); fr = np.mean([q for _, _, q in r])
        print(f"  踩住的速度线 {pv}：{name}：没有脚踩住的帧占 {fr:.3f}" + (f"，其中竖直力超过 0.5 的比例 {np.mean(vals > 0.5):.2f}" if len(vals) else ""))
