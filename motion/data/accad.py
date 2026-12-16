"""把 ACCAD 的 BVH 转成与 CMU 数据相同的 22 关节格式（米，Y 向上，30 帧/秒，腿长统一到 0.86 米）。许可 CC BY 3.0（ACCAD, The Ohio State University）。

做法与 100STYLE 相同（data/style100.py 的 convert_loaded）：骨盆按两髋中点重建，两髋放到 CMU 约定的位置。另有一处不同：
ACCAD 的脊柱点标在背上（比两髋中点靠后 12–15 厘米，CMU、100STYLE 约 4 厘米），所以脊柱 1、2 和胸改放在骨盆到脖子的连线上，比例按 100STYLE（0.21、0.42、0.64）。
2026-12-17 在本地预览里看过（Male1/Male2/Female1 的走/跑 → 跳 → 走）。
"""
from __future__ import annotations
import numpy as np
import bvh
import style100 as S

# 100STYLE 的名字 -> ACCAD 的名字；MID 是 Spine1 和 Neck 的中点（ACCAD 胸口只有一个点，只给 Chest4 占位，随后被连线上的点替换）
NAME = dict(Hips="Hips", LeftHip="LeftUpLeg", LeftKnee="LeftLeg", LeftAnkle="LeftFoot", LeftToe="LeftToeBase",
            RightHip="RightUpLeg", RightKnee="RightLeg", RightAnkle="RightFoot", RightToe="RightToeBase",
            Chest="Spine1", Chest2="Spine", Chest3="Spine1", Chest4="MID", Neck="Neck", Head="Head",
            LeftShoulder="LeftArm", LeftElbow="LeftForeArm", LeftWrist="LeftHand", LeftWrist_End="LeftHand_End",
            RightShoulder="RightArm", RightElbow="RightForeArm", RightWrist="RightHand", RightWrist_End="RightHand_End")
SPINE = ((9, 0.21), (10, 0.42), (11, 0.64))      # 22 关节里的脊柱 1、脊柱 2、胸：骨盆(0) 到脖子(12) 连线上的比例


def convert(path):
    """返回 (T,22,3) float32。"""
    nm, _, pos, ft = bvh.load(path)
    nm = list(nm) + ["MID"]; pos = np.concatenate([pos, (pos[:, [nm.index("Spine1")]] + pos[:, [nm.index("Neck")]]) / 2], 1)
    P = S.convert_loaded(list(NAME), pos[:, [nm.index(NAME[k]) for k in NAME]], ft).astype(np.float64)
    for j, k in SPINE: P[:, j] = P[:, 0] + k * (P[:, 12] - P[:, 0])
    return level(P).astype(np.float32)


def level(P, win=31):
    """ACCAD 的地面在一段里会漂（6 秒里最低的脚慢慢高出 8 厘米左右）：每帧最低的脚高取前后 1 秒里的最小值（跳的腾空不到 1 秒，会被盖过去），
    对帧号拟合一条直线，整段身体按这条线上下平移。只平移高度，骨长、姿态都不变。"""
    lo = np.minimum(P[:, [3, 7], 1] - 0.06, P[:, [4, 8], 1]).min(1); h = win // 2
    rm = np.array([lo[max(t - h, 0):t + h + 1].min() for t in range(len(lo))])
    k, c = np.polyfit(np.arange(len(lo)), rm, 1); P = P.copy(); P[:, :, 1] -= (k * np.arange(len(lo)) + c)[:, None]
    return P
