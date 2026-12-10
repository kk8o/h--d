import sys, numpy as np, torch
sys.path.insert(0, "model"); sys.path.insert(0, "experiments/001-side-walk"); import features as F, eval001 as E
from side_diag import stats, show
run = sys.argv[1]; ck = torch.load(run + "/model.pt", weights_only=False); ss = ck["style_stats"]
d = np.load("dataset/locomotion3.npz"); P, st, kind, g, par = d["pos"], d["starts"], d["kind"], d["gaits"], d["parents"]
Z = {}
for i in range(len(g)):
    if d["source"][i] != 1: continue
    c = F.project(P[st[i]:st[i + 1]], par, ck["bone_len"]); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    raw = F.style_raw(c); Z.setdefault((int(kind[i]), int(g[i])), []).append(np.r_[raw, (raw - ss[g[i], 0]) / ss[g[i], 1]])
print("各类片段的体态输入（前倾度, 摆臂厘米 | 标准化后 z前倾, z摆臂），100STYLE 13 种风格的均值 [最小,最大]")
nm = {0: "向前", 1: "后退", 2: "侧向", 3: "原地"}
for k, v in sorted(Z.items()):
    v = np.array(v); print(f"  {nm[k[0]]}{'跑' if k[1] else '走'}: 前倾 {v[:,0].mean():.1f} 摆臂 {v[:,1].mean():.1f} | z前倾 {v[:,2].mean():+.2f} [{v[:,2].min():+.2f},{v[:,2].max():+.2f}]  z摆臂 {v[:,3].mean():+.2f} [{v[:,3].min():+.2f},{v[:,3].max():+.2f}]")
S = E.load(run); print("评测时喂给模型的 z:", np.round(S["z"], 2))
zs = np.array(Z[(2, 0)])[:, 2:].mean(0)
for tag, z in (("评测用的z", S["z"]), ("侧走片段的平均z", zs)):
    S["z"] = z
    for nm_, sp, mv in (("左侧走0.4", 0.4, (1, 0)), ("右侧走0.4", 0.4, (-1, 0)), ("左侧走0.6", 0.6, (1, 0))):
        A, con, _, _ = E.rollout(S, 20, sp, mv, 0, 2, t_on=1.0); w = slice(300, 600); o = stats(A[w], con[w])
        show(tag + " " + nm_, {k: o[k] for k in ("模型口径脚滑", "几何脚滑", "踝着地次数每秒", "踝最高_95", "脚间距_5", "脚间距_95")})
