"""把 100STYLE 的 BVH 转成与 CMU 数据相同的 22 关节格式（米，Y 向上，30 帧/秒，腿长统一到 0.86 米）。"""
from __future__ import annotations
import os, csv
import numpy as np
import bvh

CANON_LEG_M = 0.86
# CMU 的约定：骨盆在两髋连线中点上方约 10.5 厘米并与脊柱在一条竖线上，两髋在这条线前方约 3.5 厘米、半宽约 7.6 厘米。
# 100STYLE 的 Hips 就在两髋连线上、半宽 10.6 厘米。这里把骨盆抬高，并把两条腿整体平移成 CMU 的约定。
PELVIS_UP, HIP_FWD, HIP_HALF = 0.105, 0.035, 0.076


def cuts(root):
    out = {}
    for row in csv.DictReader(open(os.path.join(root, "Frame_Cuts.csv"), encoding="utf-8")):
        for k, v in row.items():
            if k.endswith("_START") and v not in ("N/A", ""):
                out[(row["STYLE_NAME"], k[:-6])] = (int(v), int(row[k[:-6] + "_STOP"]))
    return out


def convert(path, cut=None):
    """返回 (T,22,3)。cut 为 60 帧/秒下的 (起, 止) 帧号。"""
    nm, par, pos, ft = bvh.load(path)
    return convert_loaded(nm, pos, ft, cut)


def convert_loaded(nm, pos, ft, cut=None):
    """convert 的计算部分：nm 关节名（按 100STYLE 的命名），pos (T,J,3) 厘米，ft 帧间隔秒。ACCAD 换好名字后也用它（data/accad.py）。"""
    if cut: pos = pos[cut[0]:cut[1]]
    step = int(round((1 / 30) / ft)); pos = pos[::step] / 100.0
    J = lambda n: pos[:, nm.index(n)]
    leg = (np.linalg.norm(J("LeftKnee") - J("LeftHip"), axis=1) + np.linalg.norm(J("LeftAnkle") - J("LeftKnee"), axis=1)).mean()
    s = CANON_LEG_M / leg
    hips = J("Hips"); up = J("Chest") - hips; up /= np.linalg.norm(up, axis=1, keepdims=True)
    side = J("LeftHip") - J("RightHip"); side /= np.linalg.norm(side, axis=1, keepdims=True)
    fwd = np.cross(side, up); fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    mid = (J("LeftHip") + J("RightHip")) / 2
    pelvis = mid + up * PELVIS_UP / s
    lh, rh = mid + (side * HIP_HALF + fwd * HIP_FWD) / s, mid + (-side * HIP_HALF + fwd * HIP_FWD) / s
    shift_l, shift_r = lh - J("LeftHip"), rh - J("RightHip")           # 整条腿跟着髋关节一起向内平移
    out = [pelvis,
           lh, J("LeftKnee") + shift_l, J("LeftAnkle") + shift_l, J("LeftToe") + shift_l,
           rh, J("RightKnee") + shift_r, J("RightAnkle") + shift_r, J("RightToe") + shift_r,
           J("Chest2"), J("Chest3"), J("Chest4"), J("Neck"), J("Head"),
           J("LeftShoulder"), J("LeftElbow"), J("LeftWrist"), J("LeftWrist_End"),
           J("RightShoulder"), J("RightElbow"), J("RightWrist"), J("RightWrist_End")]
    return (np.stack(out, 1) * s).astype(np.float32)
