"""按人校正头的方向，写 dataset/locomotion6.npz（2026-12-16 数据检查）。

不同的人“头相对脖子”的方向差得很多（前倾中位数从 −45° 到 68°），同一个人前后却很稳定，所以看作各人骨架/标记点定义不同，而不是姿态。
做法：对每个人，算全部帧里“脖子→头”相对竖直的前倾、侧倾中位数（在身体朝向的局部系里），整段绕脖子转一个固定角度，
让中位数变成 TARGET（各人中位数的中位数，约 13° 前倾、0° 侧倾）。只动“头”这一个点（它没有子关节），骨长不变；动作里头的起伏照样保留。
CMU 41 号去掉（头前倾 68°、侧倾 50°，校正后也不可信）。其余与输入逐位相同。

用法（在 motion/ 下）: python data/fix_heads.py [输入，默认 dataset/locomotion5.npz] [输出，默认 dataset/locomotion6.npz]
"""
from __future__ import annotations
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import features as F

TARGET = (13.0, 0.0)      # 前倾、侧倾（度）
DROP = {"CMU 41": "头前倾 68°、侧倾 50°"}


def person(name, src):
    if src == 1: return "100STYLE"
    p = name.split("_"); return "CMU " + (p[1] if src == 2 else p[0])


def tilt(P, H, N):
    """每帧“脖子→头”在身体局部系里的 (x 右, y 上, z 前) 和朝向。"""
    fc = F.facing(P); yaw = np.arctan2(fc[:, 0], fc[:, 1]); v = P[:, H] - P[:, N]; l = F.to_local(v[:, [0, 2]], yaw)
    return np.stack([l[:, 0], v[:, 1], l[:, 1]], 1), yaw


def rotate(v, df, ds):
    """先绕局部 x 轴把前倾加 df，再绕局部 z 轴把侧倾加 ds（弧度）。"""
    x, y, z = v[:, 0], v[:, 1] * np.cos(df) - v[:, 2] * np.sin(df), v[:, 1] * np.sin(df) + v[:, 2] * np.cos(df)
    return np.stack([x * np.cos(ds) + y * np.sin(ds), -x * np.sin(ds) + y * np.cos(ds), z], 1)


def ang(v): return np.degrees(np.arctan2(v[:, 2], v[:, 1])), np.degrees(np.arctan2(v[:, 0], v[:, 1]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src_p = sys.argv[1] if len(sys.argv) > 1 else "dataset/locomotion5.npz"; out_p = sys.argv[2] if len(sys.argv) > 2 else "dataset/locomotion6.npz"
    d = np.load(src_p); st = d["starts"]; names = list(d["names"]); source = d["source"]; J = [str(j) for j in d["joint_names"]]
    H, N = J.index("head"), J.index("neck"); n = len(st) - 1
    who = [person(names[i], int(source[i])) for i in range(n)]
    clips = [d["pos"][st[i]:st[i + 1]].astype(np.float64) for i in range(n)]
    V = [tilt(c, H, N) for c in clips]
    fixed = {}
    for p in sorted(set(who)):
        if p in DROP: continue
        ii = [i for i in range(n) if who[i] == p]; allv = np.concatenate([V[i][0] for i in ii])
        df, ds = 0.0, 0.0
        for _ in range(3):      # 两个转动不完全独立：迭代几次让中位数对上
            f, s = ang(rotate(allv, df, ds)); df += np.radians(TARGET[0] - np.median(f)); ds += np.radians(TARGET[1] - np.median(s))
        f0, s0 = ang(allv); f1, s1 = ang(rotate(allv, df, ds))
        fixed[p] = (df, ds); print(f"{p:>9}: 前倾 {np.median(f0):6.1f}° → {np.median(f1):5.1f}°，侧倾 {np.median(s0):6.1f}° → {np.median(s1):5.1f}°（转 {np.degrees(df):6.1f}°、{np.degrees(ds):6.1f}°）")
    keep = [i for i in range(n) if who[i] not in DROP]; out = []
    for i in keep:
        c = clips[i].copy(); v, yaw = V[i]; df, ds = fixed[who[i]]; r = rotate(v, df, ds)
        w = F.to_world(r[:, [0, 2]], yaw); c[:, H] = c[:, N] + np.stack([w[:, 0], r[:, 1], w[:, 1]], 1)
        assert np.allclose(np.linalg.norm(c[:, H] - c[:, N], axis=1), np.linalg.norm(clips[i][:, H] - clips[i][:, N], axis=1), atol=1e-5)
        out.append(c.astype(d["pos"].dtype))
    print("去掉：", {p: (r, sum(w_ == p for w_ in who)) for p, r in DROP.items()}, "段")
    starts = np.cumsum([0] + [len(c) for c in out]); kind = d["kind"][keep]; n3 = int((np.array(keep) < int(d["n3"])).sum())
    per_clip = {k: d[k][keep] for k in ("kind", "jump_ev", "names", "descs", "gaits", "weight", "source")}
    rest = {k: d[k] for k in d.files if k not in per_clip and k not in ("pos", "starts", "n3", "n_base")}
    n_base = int((np.array(keep) < int(d["n_base"])).sum())
    np.savez_compressed(out_p, pos=np.concatenate(out, 0), starts=starts, n3=n3, n_base=n_base, **per_clip, **rest)
    print(f"写 {out_p}：{len(out)} 段（原 {n}），跳 {int((kind == 4).sum())} 次")


if __name__ == "__main__":
    main()
