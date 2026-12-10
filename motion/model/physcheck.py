"""一把"像不像"的尺子：只看 22 个关节的位置，检查一段动作在物理上说不说得通。不生成动作，只打分。

输入 P: (T, 22, 3)，米，Y 向上，地面在 0，30 帧/秒。
每项检查给每一帧一个"违反量"（0 表示没问题，越大越离谱），measure() 返回各项的逐帧违反量。

  拉力    地面只能推人，不能往下拉人。需要的竖直地面力（体重的倍数）为负的部分
  过载    需要的竖直地面力超过 PEAK 倍体重的部分
  悬空力  两只脚都不贴地时，身体却还受着力（应当只受重力）。合力偏离重力的大小，体重的倍数
  摩擦    需要的水平地面力超过 MU × 竖直力的部分，体重的倍数
  支撑    按重心的运动算出的"压力中心"落在脚撑住的范围之外多远（米）
  脚滑    贴地的脚关节里动得最慢的那个的速度 ÷ 身体的移动速度（身体慢于 V_REF 时按 V_REF 算）。
          真人总有一处是踩实不动的，所以应接近 0；整个人被拖着走是 1
  穿地    脚关节低于地面多少（米）

各段质量按成年人的标准比例估（Winter 2009 的表，略作归并），不是演员本人的。
"""
from __future__ import annotations
import numpy as np

FPS = 30.0
G = 9.81
MU = 1.0            # 鞋与地面的摩擦系数上限
PEAK = 6.0          # 竖直地面力的上限，体重的倍数（真人跑步峰值约 2.5–3）
SIGMA = 1.0         # 求加速度前对重心做的高斯平滑，帧
FEET = [3, 4, 7, 8]                         # 左踝、左趾、右踝、右趾
FOOT_H = np.array([0.13, 0.08, 0.13, 0.08])  # 低于这个高度算"贴地"（与训练用的着地判定相同）
MARGIN = 0.08       # 脚的实际大小：支撑范围在脚踝、脚趾两点之外再放宽这么多（米）
V_REF = 0.5         # 脚滑按身体速度归一时，身体速度的下限（米/秒）
FV_MIN = 0.3        # 竖直力小于这么多倍体重时，压力中心算不准，不检查支撑
CHECKS = ("拉力", "过载", "悬空力", "摩擦", "支撑", "脚滑", "穿地")

# (近端关节, 远端关节, 质量占比, 质心在这一段上离近端的比例)
SEG = [(0, 9, 0.142, 0.5), (9, 10, 0.139, 0.5), (10, 11, 0.108, 0.5), (11, 12, 0.108, 0.5), (12, 13, 0.081, 1.0)]
for hip, knee, ank, toe in ((1, 2, 3, 4), (5, 6, 7, 8)):
    SEG += [(hip, knee, 0.100, 0.433), (knee, ank, 0.0465, 0.433), (ank, toe, 0.0145, 0.5)]
for sh, el, wr, hand in ((14, 15, 16, 17), (18, 19, 20, 21)):
    SEG += [(sh, el, 0.028, 0.436), (el, wr, 0.016, 0.430), (wr, hand, 0.006, 0.506)]
assert abs(sum(s[2] for s in SEG) - 1) < 1e-9


def com(P):
    """全身重心，(T, 3)。"""
    return sum(m * (P[:, a] + (P[:, b] - P[:, a]) * r) for a, b, m, r in SEG)


def _smooth(x, sigma):
    if sigma <= 0: return x
    k = np.arange(-int(3 * sigma + 0.5), int(3 * sigma + 0.5) + 1); w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    xp = np.concatenate([np.repeat(x[:1], len(k) // 2, 0), x, np.repeat(x[-1:], len(k) // 2, 0)])
    return np.stack([np.convolve(xp[:, i], w, "valid") for i in range(x.shape[1])], 1)


def _outside(p, pts):
    """点 p 到点集 pts 的凸包之外的距离（在里面为 0）。pts 最多 4 个点，二维。"""
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) == 1: return float(np.linalg.norm(p - pts[0]))
    if len(pts) >= 3:      # 凸包（单调链）
        q = pts[np.lexsort((pts[:, 1], pts[:, 0]))]; cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lo, up = [], []
        for v in q:
            while len(lo) >= 2 and cr(lo[-2], lo[-1], v) <= 0: lo.pop()
            lo.append(v)
        for v in q[::-1]:
            while len(up) >= 2 and cr(up[-2], up[-1], v) <= 0: up.pop()
            up.append(v)
        hull = np.array(lo[:-1] + up[:-1])
        if len(hull) >= 3:
            n = len(hull); inside = all(cr(hull[i], hull[(i + 1) % n], p) >= 0 for i in range(n))
            if inside: return 0.0
            pts = hull
    n = len(pts); best = 1e9
    for i in range(n if n > 2 else 1):
        a, b = pts[i], pts[(i + 1) % n]; ab = b - a; t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def measure(P):
    """返回 {检查名: (T,) 逐帧违反量}，以及中间量（重心、地面力、压力中心）。首尾各 2 帧的加速度不可靠，置 0。"""
    P = np.asarray(P, np.float64); T = len(P)
    c = _smooth(com(P), SIGMA)
    a = np.zeros_like(c); a[1:-1] = (c[2:] - 2 * c[1:-1] + c[:-2]) * FPS * FPS
    fv = (a[:, 1] + G) / G; fh = np.linalg.norm(a[:, [0, 2]], axis=1) / G          # 需要的地面力，体重的倍数
    low = P[:, FEET, 1] < FOOT_H; grounded = low.any(1)
    v = np.zeros((T, 4)); v[1:] = np.linalg.norm(np.diff(P[:, FEET][:, :, [0, 2]], axis=0), axis=-1) * FPS
    out = {}
    out["拉力"] = np.where(grounded, np.maximum(-fv, 0), 0.0)
    out["过载"] = np.maximum(fv - PEAK, 0)
    out["悬空力"] = np.where(~grounded, np.hypot(fv, fh), 0.0)
    out["摩擦"] = np.where(grounded, np.maximum(fh - MU * np.maximum(fv, 0), 0), 0.0)
    zmp = c[:, [0, 2]] - (c[:, [1]] / (np.maximum(fv, 1e-3)[:, None] * G)) * a[:, [0, 2]]
    sup = np.zeros(T)
    for t in range(T):
        if grounded[t] and fv[t] > FV_MIN:
            sup[t] = max(_outside(zmp[t], P[t, FEET][low[t]][:, [0, 2]]) - MARGIN, 0.0)
    out["支撑"] = sup
    vc = np.zeros(T); vc[1:] = np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1) * FPS
    out["脚滑"] = np.where(grounded, np.where(low, v, np.inf).min(1), 0.0) / np.maximum(vc, V_REF)
    out["穿地"] = np.maximum(-P[:, FEET, 1].min(1), 0)
    for k in out: out[k][:2] = 0; out[k][-2:] = 0
    return out, dict(com=c, fv=fv, fh=fh, zmp=zmp, grounded=grounded, speed=np.concatenate([vc[1:2], vc[1:]]))


def score(P):
    """一段动作各项检查的得分：逐帧违反量的平均。"""
    m, _ = measure(P)
    return {k: float(m[k][2:-2].mean()) if len(P) > 4 else 0.0 for k in CHECKS}


# ---- 第二版判定（实验 005）：2 秒平均 或 按速度分档的短时峰值，任一超线即不合格 ----
SPEED_EDGES = [0.3, 1.0, 2.2]     # 身体速度分档（米/秒）：站、慢、走、跑
PEAK_N = 5                        # 短时峰值：连续 5 帧（1/6 秒）的平均


def judge(P, th):
    """th: {"平均": {检查: 阈值}, "分档": 4×7, "峰值线": {检查: 线}}。返回 (触发的项的列表, 细节)。"""
    m, x = measure(P); b = np.digitize(x["speed"], SPEED_EDGES); hit = []; det = {}
    for j, k in enumerate(CHECKS):
        mean = float(m[k][2:-2].mean()); z = (m[k] / np.asarray(th["分档"])[b, j])[2:-2]
        pk = float(np.convolve(z, np.ones(PEAK_N) / PEAK_N, "valid").max()) if len(z) >= PEAK_N else 0.0
        det[k] = (mean, pk)
        if mean > th["平均"][k]: hit.append(k + "·平均")
        if pk > th["峰值线"][k]: hit.append(k + "·峰值")
    return hit, det
