"""侧走诊断：真实侧走片段 与 模型侧走 的并排对比。"""
import sys, numpy as np
sys.path.insert(0, "model"); import features as F, eval001 as E, footlock

def stats(A, con=None, tag=""):
    """A: (T,22,3) 世界坐标。返回一组描述脚在做什么的数。"""
    r, yaw = F.root_traj(A); T = len(A)
    v = np.zeros_like(A); v[1:] = (A[1:] - A[:-1]) * 30
    geo = (A[:, F.FEET, 1] < F.FOOT_H) & (np.linalg.norm(v[:, F.FEET], axis=-1) < F.FOOT_V)
    hv = np.linalg.norm(v[:, F.FEET][:, :, [0, 2]], axis=-1)
    vl = F.to_local(np.gradient(r, axis=0) * 30, yaw)
    loc = F.to_local(A[:, [3, 7]][:, :, [0, 2]] - A[:, :1, [0, 2]], yaw[:, None]); dx = loc[:, 0, 0] - loc[:, 1, 0]
    td = int((geo[1:, [0, 2]] & ~geo[:-1, [0, 2]]).sum())
    out = dict(速度=np.linalg.norm(vl, axis=1).mean(), 侧向占比=np.abs(vl[:, 0]).mean() / (np.linalg.norm(vl, axis=1).mean() + 1e-9),
               几何着地占比=geo[:, [0, 2]].mean(), 几何脚滑=hv[geo].mean(), 踝着地次数每秒=td / (T / 30),
               踝最高_95=np.percentile(A[:, [3, 7], 1], 95), 脚间距_5=np.percentile(dx, 5), 脚间距_95=np.percentile(dx, 95),
               双脚都离地占比=(~geo[:, 0] & ~geo[:, 2]).mean())
    if con is not None:
        on = con > 0.5
        out.update(模型着地占比=on[:, [0, 2]].mean(), 模型口径脚滑=footlock.skate(A, con), 模型说着地但几何不算=(on & ~geo).mean() / max(on.mean(), 1e-9))
    return out

def show(name, o): print(f"{name:22s}", " ".join(f"{k}={v:.3f}" for k, v in o.items()), flush=True)

if __name__ == "__main__":
    d = np.load("dataset/locomotion3.npz"); P, st, kind, g, names = d["pos"], d["starts"], d["kind"], d["gaits"], d["names"]
    print("== 真实侧走片段（每个风格一个）")
    acc = []
    for i in np.where((kind == 2) & (g == 0))[0]:
        o = stats(P[st[i]:st[i + 1]]); acc.append(o); show(str(names[i])[5:], o)
    show("真实平均", {k: float(np.mean([a[k] for a in acc])) for k in acc[0]})
    print("== 真实向前走（100STYLE，同样量法，作参照）")
    acc = [stats(P[st[i]:st[i + 1]]) for i in np.where((kind == 0) & (g == 0) & (d["source"] == 1))[0]]
    show("真实向前走平均", {k: float(np.mean([a[k] for a in acc])) for k in acc[0]})
    for run in sys.argv[1:]:
        S = E.load(run); print("==", run)
        for nm, sp, mv, dc in (("向前走0.6", 0.6, (0, 1), 0), ("向前走1.2", 1.2, (0, 1), 0), ("后退走0.6", 0.6, (0, -1), 1), ("左侧走0.4", 0.4, (1, 0), 2), ("右侧走0.4", 0.4, (-1, 0), 2), ("左侧走0.6", 0.6, (1, 0), 2), ("左侧走0.8", 0.8, (1, 0), 2)):
            A, con, roots, _ = E.rollout(S, 20, sp, mv, 0, dc, t_on=1.0); w = slice(300, 600)
            show(nm, stats(A[w], con[w]))
