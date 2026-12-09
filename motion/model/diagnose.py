"""把模型生成的动作和同速度的真实数据逐项对比：躯干前后倾、摆臂、手脚配合、步幅随时间的变化。

用法: python model/diagnose.py [viewer/rollouts.js]
"""
from __future__ import annotations
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F

PELVIS, NECK, L_ANK, R_ANK, L_SH, R_SH, L_WR, R_WR = 0, 12, 3, 7, 14, 18, 16, 20


def local(P):
    f = F.facing(P); yaw = np.arctan2(f[:, 0], f[:, 1])
    rel = P - P[:, :1]
    xz = F.to_local(rel[:, :, [0, 2]], yaw[:, None])
    return np.stack([xz[..., 0], rel[..., 1], xz[..., 1]], -1)       # 相对骨盆、朝向对齐


def p2p(x):
    return float(np.percentile(x, 95) - np.percentile(x, 5))


def measure(P):
    L = local(P)
    spine = L[:, NECK]
    lean = np.degrees(np.arctan2(spine[:, 2], spine[:, 1]))          # 正值为前倾
    lw = L[:, L_WR, 2] - L[:, L_SH, 2]; rw = L[:, R_WR, 2] - L[:, R_SH, 2]
    la, ra = L[:, L_ANK, 2], L[:, R_ANK, 2]
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-4 and b.std() > 1e-4 else 0.0
    return dict(前倾角=float(lean.mean()), 摆臂幅度=(p2p(lw) + p2p(rw)) / 2 * 100, 步幅=(p2p(la) + p2p(ra)) / 2 * 100,
                手脚配合=(cc(lw, ra) + cc(rw, la)) / 2, 双臂反相=cc(lw, rw),
                手腕离身=float((np.abs(L[:, L_WR, 0]) + np.abs(L[:, R_WR, 0])).mean() / 2 * 100))


def fmt(m):
    return (f"前倾 {m['前倾角']:5.1f} 度 | 摆臂 {m['摆臂幅度']:5.1f} 厘米 | 步幅 {m['步幅']:5.1f} 厘米 | "
            f"手脚配合 {m['手脚配合']:5.2f} | 双臂反相 {m['双臂反相']:5.2f} | 手腕离身 {m['手腕离身']:4.1f} 厘米")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "viewer/rollouts.js"
    d = np.load("dataset/locomotion.npz"); P, st, g = d["pos"], d["starts"], d["gaits"]
    print("== 真实数据（按片段平均速度分组，取各片段指标的中位数）")
    for name, lo, hi in [("慢走 0.4-0.8", 0.4, 0.8), ("常速 1.1-1.5", 1.1, 1.5), ("跑 >2.5", 2.5, 9)]:
        ms = []
        for i in range(len(g)):
            c = P[st[i]:st[i + 1]]
            sp = np.linalg.norm(c[-1, 0, [0, 2]] - c[0, 0, [0, 2]]) / (len(c) / 30)
            yawchg = np.abs(np.diff(np.unwrap(np.arctan2(*F.facing(c).T)))).sum()
            if lo <= sp < hi and len(c) >= 32 and yawchg < 0.6: ms.append(measure(c))
        if not ms: print(f"  {name} 无片段"); continue
        med = {k: float(np.median([m[k] for m in ms])) for k in ms[0]}
        print(f"  {name:12s} ({len(ms):3d} 段) {fmt(med)}")
    txt = open(path, encoding="utf-8").read()
    R = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    print("== 模型生成")
    for c in R["clips"]:
        A = np.array(c["frames"], dtype=np.float32).reshape(-1, 22, 3)
        print(f"  {c['label'][5:]}")
        print(f"     全程      {fmt(measure(A))}")
        n = len(A) // 4
        for k in range(4):
            m = measure(A[k * n:(k + 1) * n])
            print(f"     第{k*n/30:4.0f}-{(k+1)*n/30:3.0f}秒 步幅 {m['步幅']:5.1f} 摆臂 {m['摆臂幅度']:5.1f} 前倾 {m['前倾角']:5.1f}")


if __name__ == "__main__":
    main()
