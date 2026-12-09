"""生成后的脚步锁定：模型说脚着地时，把脚钉在地上，再用两段骨骼的反解重新摆腿。

只改显示出来的腿（髋以下），不回喂给模型，所以不影响模型自己的节奏。
这是运动学角色动画里的常规后处理（PFNN 等都这么做）。
"""
from __future__ import annotations
import numpy as np

LEGS = [(1, 2, 3, 4, 0, 1), (5, 6, 7, 8, 2, 3)]     # (髋, 膝, 踝, 趾, 踝着地列, 趾着地列)
ANK_H, TOE_H = 0.061, 0.0175                          # 真实数据里着地时踝、趾的平均高度（米）


def _ik(hip, knee0, ank0, target, l1, l2, fwd):
    d = target - hip; dist = np.linalg.norm(d); L = l1 + l2
    if dist > 0.95 * L:                                            # 腿快伸直时柔和地收住：硬截断会让膝盖抖
        nd = L * (0.95 + 0.048 * np.tanh((dist / L - 0.95) / 0.048))
        target = hip + d / dist * nd; d = target - hip; dist = nd
    dist = max(dist, abs(l1 - l2) + 1e-4); dh = d / (np.linalg.norm(d) + 1e-9)
    a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist); h = np.sqrt(max(l1 * l1 - a * a, 0.0))
    # 膝盖的弯曲方向：取原姿态里的方向（腿直时方向不定，往身体前方偏一点），再随"髋→踝"轴的转动一起转过去
    d0 = ank0 - hip; d0 = d0 / (np.linalg.norm(d0) + 1e-9)
    b = (knee0 - hip) + 0.04 * fwd; b = b - d0 * (b @ d0); b = b / (np.linalg.norm(b) + 1e-9)
    ax = np.cross(d0, dh); sn = np.linalg.norm(ax); cs = float(d0 @ dh)
    if sn > 1e-6:
        ax = ax / sn; b = b * cs + np.cross(ax, b) * sn + ax * (ax @ b) * (1 - cs)
    b = b - dh * (b @ dh); b = b / (np.linalg.norm(b) + 1e-9)
    return hip + dh * a + b * h, target


def lock(A, con, release=0.75, min_len=2, reach=0.985, max_drop=0.03):
    """A: (T,22,3) 世界坐标；con: (T,4) 着地概率 [左踝,左趾,右踝,右趾]。返回修正后的 A。

    三步：① 算出每只脚该在哪（着地时钉住并收到贴地高度）；② 腿伸直了还够不到的，把整个身体放低；③ 重新摆腿。
    """
    A = A.copy(); T = len(A)
    side = A[:, 5] - A[:, 1]; fw = np.stack([-side[:, 2], np.zeros(T), side[:, 0]], 1)
    fw /= np.linalg.norm(fw, axis=1, keepdims=True) + 1e-9
    if ((A[:, [4, 8]].mean(1) - A[:, [3, 7]].mean(1)) * fw).sum() < 0: fw = -fw      # 脚尖指的方向是前
    tgt, stance, need = [], [], np.zeros(T)
    for hip, knee, ank, toe, ca, ct in LEGS:
        on_a, on_t = con[:, ca] > 0.5, con[:, ct] > 0.5
        for on in (on_a, on_t):                                    # 去掉只有一两帧的着地抖动
            e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
            for s, t in zip(e[::2], e[1::2]):
                if t - s < min_len: on[s:t] = False
        R = (np.linalg.norm(A[0, knee] - A[0, hip]) + np.linalg.norm(A[0, ank] - A[0, knee])) * reach
        off = np.zeros(3); pin = None; mode = 0                    # mode: 0 腾空，1 钉脚趾，2 钉脚踝
        tg = np.zeros((T, 3)); st = np.zeros(T, bool)
        for t in range(T):
            want = 1 if on_t[t] else (2 if on_a[t] else 0)
            j = toe if want == 1 else ank
            if want == 0:
                off = off * release; pin = None                    # 腾空时把修正量逐步放掉
            else:
                if want != mode or pin is None:
                    pin = A[t, j] + off                            # 从当前（已修正）位置开始钉，保证连续
                else:
                    pin[1] += ((TOE_H if want == 1 else ANK_H) - pin[1]) * 0.3      # 高度收到贴地
                off = pin - A[t, j]
                d = A[t, hip] - (A[t, ank] + off); r2 = d[0] ** 2 + d[2] ** 2
                if r2 < R * R: need[t] = max(need[t], d[1] - np.sqrt(R * R - r2))   # 髋要降多少，腿才不必伸过头
            mode = want; tg[t] = A[t, ank] + off; st[t] = want != 0
        tgt.append(tg); stance.append(st)
    # 身体下降量：取前后几帧的最大值再平滑，避免一顿一顿
    need = np.clip(need, 0, max_drop)
    env = np.array([need[max(0, t - 4):t + 5].max() for t in range(T)])
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2); k /= k.sum()
    drop = np.convolve(np.pad(env, 12, mode="edge"), k, "valid")
    A[:, :, 1] -= drop[:, None]
    for (hip, knee, ank, toe, ca, ct), tg, st in zip(LEGS, tgt, stance):
        l1 = np.linalg.norm(A[0, knee] - A[0, hip]); l2 = np.linalg.norm(A[0, ank] - A[0, knee])
        for t in range(T):
            target = tg[t].copy()
            if not st[t]: target[1] -= drop[t]                     # 腾空的脚跟着身体一起降
            foot = A[t, toe] - A[t, ank]
            k_, a = _ik(A[t, hip], A[t, knee], A[t, ank], target, l1, l2, fw[t])
            A[t, knee], A[t, ank] = k_, a
            A[t, toe] = a + foot
            if A[t, toe, 1] < 0: A[t, toe, 1] = 0.0                # 脚趾不穿地
    return A


def skate(A, con):
    """模型说着地的脚关节的平均水平速度（米/秒）。"""
    v = np.linalg.norm(np.diff(A[:, [3, 4, 7, 8]][:, :, [0, 2]], axis=0), axis=-1) * 30
    on = con[1:] > 0.5
    return float(v[on].mean()) if on.any() else 0.0
