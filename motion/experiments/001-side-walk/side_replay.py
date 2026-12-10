"""用真实侧走片段的控制输入驱动模型（姿态由模型自己接自己），看它会不会做出侧走。逐项把输入换成评测里的合成值。"""
import sys, math, numpy as np, torch
sys.path.insert(0, "model"); sys.path.insert(0, "experiments/001-side-walk"); import features as F, eval001 as E
from side_diag import stats, show
from generate import NF, TAU
run, clipname = sys.argv[1], sys.argv[2]
S = E.load(run); ck = torch.load(run + "/model.pt", weights_only=False); ss = ck["style_stats"]
d = np.load("dataset/locomotion3.npz"); names = list(d["names"]); i = names.index(clipname); st = d["starts"]
c = F.project(d["pos"][st[i]:st[i + 1]], d["parents"], ck["bone_len"]); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
z = (F.style_raw(c) - ss[0, 0]) / ss[0, 1]
X, Y = F.extract(c, 0, z, side=True); r0, y0 = F.root_traj(c)
T0, N = 60, 600
PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE); CAD = F.D_TRAJ + F.D_POSE + F.D_GAIT + F.D_STYLE
print("片段", clipname, "帧数", len(X), "真实步频输入 中位", round(float(np.median(X[:, CAD])), 2), "真实相位推进/帧 中位", round(float(np.median(Y[:, -1])), 3))
show("真实片段本身", {k: v for k, v in stats(c[T0:T0 + N]).items() if k in ("速度", "几何脚滑", "踝着地次数每秒", "踝最高_95", "脚间距_5", "脚间距_95")})

def run_(own_phase=True, synth_traj=False, synth_cad=None, const_z=None, parts="pfd"):
    net = S["net"]; pose = X[T0, PS].copy(); h = None; root = r0[T0].copy(); yaw = float(y0[T0])
    phase = math.atan2(X[T0, -2], X[T0, -1]); frames, cons = [], []
    hist = [(r0[k].copy(), float(y0[k])) for k in range(T0 - 15, T0 + 1)]
    for t in range(T0, T0 + N):
        x = X[t].copy(); x[PS] = pose
        if own_phase: x[-2:] = [math.sin(phase), math.cos(phase)]
        if synth_cad is not None: x[CAD] = synth_cad
        if const_z is not None: x[CAD - 2:CAD] = const_z
        if synth_traj:      # 像评测那样：过去用自己走过的，未来 = 匀速直线侧移、朝向不变
            v = F.to_local((r0[min(t + 30, len(r0) - 1)] - r0[t])[None], y0[t])[0]      # 真实片段未来 1 秒的平均移动方向与速度
            past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
            past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
            fp = v[None] * TAU[:, None]; fd = np.tile([0.0, 1.0], (NF, 1))
            tr = x[:F.D_TRAJ].reshape(9, 4).copy(); nP = len(F.PAST)
            if "p" in parts: tr[:nP, :2] = past_p; tr[:nP, 2:] = past_d      # 过去：自己走过的
            if "f" in parts: tr[nP:, :2] = fp                                # 未来位置：匀速直线
            if "d" in parts: tr[nP:, 2:] = fd                                # 未来朝向：保持不变
            x[:F.D_TRAJ] = tr.reshape(-1)
        with torch.no_grad():
            o, h = net.step(torch.from_numpy(((x - S["xm"]) / S["xs"]).astype(np.float32))[None], h)
        y = o[0].numpy() * S["ys"] + S["ym"]
        pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]; con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
        phase += float(np.clip(y[-1], 0.0, 0.6))
        root = root + F.to_world(dr[:2], yaw); yaw += float(dr[2]); hist.append((root.copy(), yaw)); hist = hist[-16:]
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), S["parents"], S["canon"]); pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        w = F.to_world(lp[:, [0, 2]], yaw); frames.append(np.stack([w[:, 0] + root[0], lp[:, 1], w[:, 1] + root[1]], 1)); cons.append(con)
    o = stats(np.array(frames), np.array(cons))
    return {k: o[k] for k in ("速度", "模型口径脚滑", "几何脚滑", "踝着地次数每秒", "踝最高_95", "脚间距_5", "脚间距_95")}

show("A 全用真实输入+真实相位", run_(own_phase=False))
show("B 相位由模型自己推进", run_())
show("C B+合成路线", run_(synth_traj=True))
show("C1 只换过去(自己走过的)", run_(synth_traj=True, parts="p"))
show("C2 只换未来位置(匀速直线)", run_(synth_traj=True, parts="f"))
show("C3 只换未来朝向(不变)", run_(synth_traj=True, parts="d"))
show("C4 未来位置+朝向", run_(synth_traj=True, parts="fd"))
# 真实路线的特点
vl = F.to_local(np.gradient(r0, axis=0) * 30, y0); sp = np.linalg.norm(vl, axis=1); w = slice(T0, T0 + N)
fut = X[w, :F.D_TRAJ].reshape(-1, 9, 4)[:, 3:]
print("真实路线: 速度 均值 %.2f 标准差 %.2f | 朝向每帧变化(度) 标准差 %.2f | 未来1秒终点 侧向 %.2f±%.2f 前向 %.2f±%.2f | 未来1秒朝向偏转(度) 标准差 %.1f" % (
    sp[w].mean(), sp[w].std(), np.degrees(np.diff(np.unwrap(y0[w]))).std(), fut[:, -1, 0].mean(), fut[:, -1, 0].std(), fut[:, -1, 1].mean(), fut[:, -1, 1].std(),
    np.degrees(np.arctan2(fut[:, -1, 2], fut[:, -1, 3])).std()))
