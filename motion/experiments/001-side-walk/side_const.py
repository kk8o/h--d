"""从真实侧走片段的状态起步（先按真实输入走 2 秒），然后切换成"匀速直线侧移、朝向不变"的合成路线走 20 秒。"""
import sys, math, numpy as np, torch
sys.path.insert(0, "model"); sys.path.insert(0, "experiments/001-side-walk"); import features as F, eval001 as E
from side_diag import stats, show
from generate import NF, TAU, W_POS, W_DIR
run, clipname = sys.argv[1], sys.argv[2]
S = E.load(run); ck = torch.load(run + "/model.pt", weights_only=False); ss = ck["style_stats"]
d = np.load("dataset/locomotion3.npz"); names = list(d["names"]); i = names.index(clipname); st = d["starts"]
c = F.project(d["pos"][st[i]:st[i + 1]], d["parents"], ck["bone_len"]); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
z = (F.style_raw(c) - ss[0, 0]) / ss[0, 1]
X, Y = F.extract(c, 0, z, side=True); r0, y0 = F.root_traj(c)
PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE); CAD = F.D_TRAJ + F.D_POSE + F.D_GAIT + F.D_STYLE
# 找一段方向稳定的 2 秒作起点：未来 2 秒位移最大处
disp = np.linalg.norm(r0[60:] - r0[:-60], axis=1); T0 = int(np.argmax(disp[60:len(X) - 120])) + 60
vl = F.to_local(np.gradient(r0, axis=0) * 30, y0); sp_ = np.linalg.norm(vl, axis=1)
k = np.ones(31) / 31; hp = sp_ - np.convolve(sp_, k, "same")
print(f"{clipname}: 起点帧 {T0}，该 2 秒平均速度 {disp[T0]/2:.2f}；整段 速度均值 {sp_.mean():.2f}，一步之内的速度起伏(去掉1秒滑动平均后的标准差) {hp[30:-30].std():.2f}")

def go(speed, blend=True, pulse=0.0, cad=None, warm=60, secs=20):
    net = S["net"]; pose = X[T0, PS].copy(); h = None; root = r0[T0].copy(); yaw = float(y0[T0]); fut_pred = None
    phase = math.atan2(X[T0, -2], X[T0, -1]); frames, cons = [], []
    hist = [(r0[k_].copy(), float(y0[k_])) for k_ in range(T0 - 15, T0 + 1)]
    dv = r0[T0 + 60] - r0[T0]; dv /= np.linalg.norm(dv); yawc = float(y0[T0 + 60]); cad_ = float(np.median(X[T0:T0 + 60, CAD])) if cad is None else cad
    for n in range(warm + secs * 30):
        t = T0 + n
        if n < warm: x = X[t].copy(); x[PS] = pose; x[-2:] = [math.sin(phase), math.cos(phase)]
        else:
            past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
            past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
            # pulse>0：未来各点的位移按"每步一快一慢"起伏（与相位同步），而不是匀速
            ph = phase + cad_ * math.pi / 30 * (TAU * 30); s_int = speed * (TAU - pulse * (np.sin(2 * ph) - math.sin(2 * phase)) / (2 * cad_ * math.pi)) if pulse else speed * TAU
            fp = F.to_local(dv[None] * s_int[:, None], yaw); fd = np.tile([math.sin(yawc - yaw), math.cos(yawc - yaw)], (NF, 1))
            if blend and fut_pred is not None:
                pp, pd = fut_pred[:, :2], fut_pred[:, 2:]; fp = pp + (fp - pp) * W_POS[:, None]; fd = pd + (fd - pd) * W_DIR[:, None]; fd /= np.linalg.norm(fd, axis=1, keepdims=True) + 1e-8
            traj = np.concatenate([np.concatenate([past_p, fp]), np.concatenate([past_d, fd])], 1).reshape(-1)
            x = np.concatenate([traj, pose, [0.0], z, [cad_], [math.sin(phase), math.cos(phase)]])
        with torch.no_grad():
            o, h = net.step(torch.from_numpy(((x - S["xm"]) / S["xs"]).astype(np.float32))[None], h)
        y = o[0].numpy() * S["ys"] + S["ym"]
        pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]; con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
        fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4); phase += float(np.clip(y[-1], 0.0, 0.6))
        root = root + F.to_world(dr[:2], yaw); yaw += float(dr[2]); hist.append((root.copy(), yaw)); hist = hist[-16:]
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), S["parents"], S["canon"]); pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        w = F.to_world(lp[:, [0, 2]], yaw); frames.append(np.stack([w[:, 0] + root[0], lp[:, 1], w[:, 1] + root[1]], 1)); cons.append(con)
    A, C = np.array(frames), np.array(cons); out = {}
    for nm, sl in (("切换后0-3秒", slice(warm, warm + 90)), ("10-20秒", slice(warm + 300, warm + 600))):
        o = stats(A[sl], C[sl]); out.update({f"{nm}:{k_}": o[k_] for k_ in ("模型口径脚滑", "脚间距_5", "脚间距_95", "踝着地次数每秒")})
    return out

v = round(float(disp[T0] / 2), 2)
show(f"匀速{v} 混合模型预测", go(v))
show(f"匀速{v} 不混合", go(v, blend=False))
show("匀速0.4 混合", go(0.4))
show(f"起伏0.5 {v} 不混合", go(v, blend=False, pulse=0.5))
show(f"起伏0.5 {v} 混合", go(v, pulse=0.5))
