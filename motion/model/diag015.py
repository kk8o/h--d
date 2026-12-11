"""实验 015 登记前做的三项检查（不训练）：起步片段盘点；按不同时刻对齐后的侧移平均；给真人输入时模型单步预测的侧移。

用法（在 motion/ 下）: python model/diag015.py runs/e002_s1        （再多给一个任意参数时，只做到单步预测为止）
"""
import sys, os, json, math
import numpy as np, torch
sys.path.insert(0, "model")
import features as F, eval001 as E, eval011 as V
sys.stdout.reconfigure(encoding="utf-8")
F.CTRL_SIGMA = 15.0
d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st, gaits, kind, par = d["pos"], d["starts"], d["gaits"], d["kind"], d["parents"]
ALL = [r for h in ("calib", "test") for r in json.load(open(f"runs/e011_real_{h}.json"))]
EV = [r for r in ALL if r["kind"] == 0 and r["cruise"] < 1.8]
Sm = E.load(sys.argv[1]); NPAST = len(F.PAST); NT = len(F.OFFSETS); W0, W1 = 45, 30
q = lambda v: f"{np.median(v):.2f}（{np.percentile(v,25):.2f}–{np.percentile(v,75):.2f}）"
print(f"数据：{len(st)-1} 个片段，{len(P)} 帧（{len(P)/30/60:.0f} 分钟）；起步事件共 {len(ALL)} 次，其中向前且巡航<1.8 的 {len(EV)} 次，来自 {len(set(r['clip'] for r in EV))} 个片段")
rows = []; PRE_ = []
def onestep(X, a, end, mod=None):
    net = Sm["net"]; h = None; out = []
    with torch.no_grad():
        for t in range(max(0, a - 30), end):
            x = X[t].copy()
            if mod and t >= a: mod(x, t)
            o, h = net.step(torch.from_numpy(((x - Sm["xm"]) / Sm["xs"]).astype(np.float32))[None], h)
            if t >= a: out.append((o[0].numpy() * Sm["ys"] + Sm["ym"])[F.D_POSE:F.D_POSE + 2])
    return np.array(out)
for r in EV:
    i = r["clip"]; g = int(gaits[i]); c = F.project(P[st[i]:st[i + 1]].astype(np.float64), par, Sm["canon"]); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    ex = F.extract(c, g, (0.0, 0.0))
    if ex is None: continue
    X = ex[0]; pv, fv = V.speeds(c); m = V.start_at(c, pv, fv, r["e"])
    if m is None: continue
    tf, e, t70 = m["tf"], m["e"], m["t70"]; a = max(e - V.PRE, 0)
    if tf - W0 < 0 or tf + W1 >= len(X): continue
    swing = int(np.argmax(fv[tf])); stance = (7, 3)[swing]; ref = c[a:min(a + 9, tf) + 1].mean(0); p0 = ref[0, [0, 2]]
    dd = c[min(tf + 45, len(c) - 1), 0, [0, 2]] - c[tf, 0, [0, 2]]; fw = dd / np.linalg.norm(dd)
    to_st = ref[stance, [0, 2]] - p0; to_st -= fw * (to_st @ fw); to_st /= np.linalg.norm(to_st) + 1e-9
    root, yaw = F.root_traj(c)
    lat_raw = 100 * ((c[:, 0, [0, 2]] - p0) @ to_st); lat_sm = 100 * ((root - root[a]) @ to_st)
    # 输入里能看到"要走了"的时刻：未来最远的点（1 秒后）前移超过 10 厘米
    far = X[:, :F.D_TRAJ].reshape(-1, NT, 4)[:, -1, :2]; vis = np.nonzero(np.linalg.norm(far[a:], axis=1) > 0.10)[0]; t_vis = a + int(vis[0]) if len(vis) else None
    ph = np.unwrap(np.arctan2(X[:, -2], X[:, -1])); k_next = math.ceil(ph[tf - 15] / math.pi - 1e-9) ; ev = np.nonzero(ph >= k_next * math.pi)[0]; t_ev = int(ev[0]) if len(ev) else None
    # 单步预测：全部输入照真人
    def integ(dr): 
        w = np.array([F.to_world(dr[k], yaw[a + k]) for k in range(len(dr))]); return 100 * np.concatenate([[0], np.cumsum(w @ to_st)])
    end = tf + W1
    A_ = integ(onestep(X, a, end))
    def freeze_phase(x, t): x[-2:] = X[a, -2:]; x[F.D_TRAJ + F.D_POSE + 3] = X[a, F.D_TRAJ + F.D_POSE + 3]
    def flat_past(x, t):
        tr = x[:F.D_TRAJ].reshape(NT, 4); tr[:NPAST, 0] = 0.0
    def flat_fut(x, t):
        tr = x[:F.D_TRAJ].reshape(NT, 4); tr[NPAST:, 0] = 0.0; tr[NPAST:, 2] = 0.0; tr[NPAST:, 3] = 1.0
    def both(x, t): freeze_phase(x, t); flat_past(x, t); flat_fut(x, t)
    B_, C_, D_, E_ = (integ(onestep(X, a, end, f)) for f in (freeze_phase, flat_past, flat_fut, both))
    sl = slice(tf - W0, tf + W1 + 1)
    Xm = F.extract(F.mirror(c, d['mirror']), g, (0.0, 0.0))[0]; PRE_.append((i, swing, [X[tf - k] for k in (45, 30, 15, 0)], [Xm[tf - k] for k in (45, 30, 15, 0)]))
    rows.append(dict(clip=i, swing=swing, cruise=m["cruise"], tf=tf, e=e, t70=t70, a=a, t_vis=t_vis, t_ev=t_ev, lat_tf=m["lat"], raw=lat_raw[sl], sm=lat_sm[sl], sgn=(1 if stance == 3 else -1),
                     sm_tf=lat_sm[tf], os=[z[tf - a] for z in (A_, B_, C_, D_, E_)], phase_tf=float(np.mod(ph[tf], 2 * math.pi)), dph_pre=float((ph[tf] - ph[tf - 15]) / 15),
                     vis_curve=(lat_raw[t_vis - 30:t_vis + 46] if t_vis is not None and t_vis - 30 >= 0 and t_vis + 46 <= len(lat_raw) else None)))
n = len(rows); L = sum(r["swing"] == 0 for r in rows)
print(f"\n== 盘点（可用 {n} 次）==")
print(f"先迈左脚 {L}，先迈右脚 {n-L}（训练时每个片段再加一份左右镜像，所以实际各 {n}）")
cr = np.array([r["cruise"] for r in rows]); print("巡航速度分布：", {f"{lo}-{hi}": int(((cr >= lo) & (cr < hi)).sum()) for lo, hi in ((0.4, 0.7), (0.7, 1.0), (1.0, 1.3), (1.3, 1.8))})
fr = sum(r["t70"] - (r["tf"] - 24) for r in rows); print(f"起步段（抬脚前 0.8 秒到到速）合计 {fr} 帧，占全部数据 {100*fr/len(P):.2f}%")
cl = {}; 
for r in rows: cl[r["clip"]] = cl.get(r["clip"], 0) + 1
top = sorted(cl.items(), key=lambda kv: -kv[1])[:5]; print("起步最多的片段：", [(str(d["names"][k]), v) for k, v in top], "；片段数", len(cl))
src = d["source"]; print("按来源：", {int(s): sum(1 for r in rows if src[r["clip"]] == s) for s in np.unique(src)})
print("\n== 检查 1：对齐后求平均（骨盆原始位置，向支撑脚为正，厘米）==")
raw = np.stack([r["raw"] for r in rows]); t_ax = np.arange(-W0, W1 + 1)
mean_tf = raw.mean(0); print(f"按抬脚对齐：每次各自在抬脚时的侧移 中位 {q(raw[:, W0])}；平均曲线在抬脚时 {mean_tf[W0]:.2f}，峰值 {mean_tf.max():.2f}（抬脚后 {t_ax[mean_tf.argmax()]/30:+.2f} 秒）")
print("  平均曲线（每 5 帧）:", " ".join(f"{t_ax[k]/30:+.2f}s:{mean_tf[k]:.1f}" for k in range(0, len(t_ax), 5)))
vc = [r["vis_curve"] for r in rows if r["vis_curve"] is not None]; mv = np.stack(vc).mean(0); tv = np.arange(-30, 46)
dt = np.array([r["tf"] - r["t_vis"] for r in rows if r["t_vis"] is not None]) / 30
print(f"按'输入里看得出要走'对齐（{len(vc)} 次）：平均曲线峰值 {mv.max():.2f}（该时刻后 {tv[mv.argmax()]/30:+.2f} 秒）；抬脚相对这个时刻 中位 {q(dt)} 秒，标准差 {dt.std():.2f} 秒")
print("  平均曲线（每 5 帧）:", " ".join(f"{tv[k]/30:+.2f}s:{mv[k]:.1f}" for k in range(0, len(tv), 5)))
sg = np.array([r["sgn"] for r in rows])[:, None]; ml = (raw * sg).mean(0); print(f"不分左右脚（向左为正）按抬脚对齐：平均曲线在抬脚时 {ml[W0]:.2f}，绝对值最大 {np.abs(ml).max():.2f}；加上镜像后恒为 0")
peak_t = np.array([t_ax[r["raw"][:W0 + 16].argmax()] for r in rows]) / 30; print(f"每次侧移峰值出现的时刻（相对抬脚）{q(peak_t)} 秒，标准差 {peak_t.std():.2f}")
print("\n== 周期输入在起步前带了什么 ==")
ph_tf = np.array([r["phase_tf"] for r in rows]); sw = np.array([r["swing"] for r in rows])
for s_, nm in ((0, "先迈左脚"), (1, "先迈右脚")):
    v = ph_tf[sw == s_]; print(f"{nm}: 抬脚时周期角 圆平均 {np.degrees(np.arctan2(np.sin(v).mean(), np.cos(v).mean()))%360:.0f} 度，集中度 {np.hypot(np.sin(v).mean(), np.cos(v).mean()):.2f}（1 = 完全一致）")
dte = np.array([r["t_ev"] - r["tf"] for r in rows if r["t_ev"] is not None]) / 30; print(f"周期下一个半圈点相对抬脚的时刻 {q(dte)} 秒，标准差 {dte.std():.2f}；抬脚前 0.5 秒内周期每帧推进 {q([r['dph_pre'] for r in rows])} 弧度")
print(f"\n== 检查 3：给真人输入、只预测下一帧（{sys.argv[1]}），把预测的根位移从参照期累加到抬脚，厘米 ==")
print(f"真人（平滑后的根，训练目标）{q([r['sm_tf'] for r in rows])}；真人（骨盆原始）{q([r['lat_tf'] for r in rows])}")
for k, nm in enumerate(["全部输入照真人", "周期和步频冻结在起步前的值", "过去的路去掉左右", "未来的路去掉左右", "三样都去掉"]):
    v = np.array([r["os"][k] for r in rows]); t = np.array([r["sm_tf"] for r in rows]); print(f"  {nm}: {q(v)}；与真人的相关 {np.corrcoef(v, t)[0,1]:.2f}")

print("\n== 站着的时候，从模型看得到的输入能不能判断先迈哪只脚（按片段分 10 组交叉验证，含镜像，乱猜 = 50%）==")
if len(sys.argv) > 2: sys.exit()
PS = slice(F.D_TRAJ, F.D_TRAJ + F.N_J * 3); PV = slice(F.D_TRAJ + F.N_J * 3, F.D_TRAJ + F.D_POSE)
clips_ = np.array([p[0] for p in PRE_]); uc = np.unique(clips_); rng = np.random.default_rng(0); fold = dict(zip(uc, rng.integers(0, 10, len(uc))))
def cv(sel, ki):
    Xa = np.concatenate([np.stack([sel(p[2][ki]) for p in PRE_]), np.stack([sel(p[3][ki]) for p in PRE_])]); ya = np.concatenate([[1.0 if p[1] == 0 else -1.0 for p in PRE_], [-1.0 if p[1] == 0 else 1.0 for p in PRE_]])
    f = np.concatenate([[fold[p[0]] for p in PRE_]] * 2); ok = 0
    for k in range(10):
        tr, te = f != k, f == k
        if not te.any(): continue
        mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-6; A = (Xa[tr] - mu) / sd; B = (Xa[te] - mu) / sd
        w = np.linalg.solve(A.T @ A + 30.0 * np.eye(A.shape[1]), A.T @ ya[tr]); ok += ((B @ w > 0) == (ya[te] > 0)).sum()
    return 100 * ok / len(ya)
for nm, sel in (("只看周期 (sin,cos)", lambda x: x[-2:]), ("只看姿态（关节位置）", lambda x: x[PS]), ("姿态位置+速度+周期", lambda x: np.concatenate([x[PS], x[PV], x[-2:]])), ("过去的路", lambda x: x[:12]), ("未来的路", lambda x: x[12:F.D_TRAJ])):
    print(f"  {nm}: " + "，".join(f"抬脚前 {k/30:.1f} 秒 {cv(sel, j):.0f}%" for j, k in enumerate((45, 30, 15, 0))))
