"""CMU 动作捕捉（ASF 骨架 + AMC 动作）解析与正向运动学。

只依赖 numpy。输出 22 个关节的世界坐标（米，Y 轴向上）。
"""
from __future__ import annotations
import numpy as np

# ASF 长度单位 -> 米：文件头 length 0.45 表示数值 = 英寸 * 0.45
ASF_TO_M = (1.0 / 0.45) * 0.0254
CANON_LEG_M = 0.86  # 统一身材：大腿 + 小腿的标准长度

# 22 个关节，取自 CMU 各骨骼的末端位置（root 取其自身位置）
JOINTS = [
    ("pelvis", "root"),
    ("l_hip", "lhipjoint"), ("l_knee", "lfemur"), ("l_ankle", "ltibia"), ("l_toe", "lfoot"),
    ("r_hip", "rhipjoint"), ("r_knee", "rfemur"), ("r_ankle", "rtibia"), ("r_toe", "rfoot"),
    ("spine1", "lowerback"), ("spine2", "upperback"), ("chest", "thorax"),
    ("neck", "upperneck"), ("head", "head"),
    ("l_shoulder", "lclavicle"), ("l_elbow", "lhumerus"), ("l_wrist", "lradius"), ("l_hand", "lhand"),
    ("r_shoulder", "rclavicle"), ("r_elbow", "rhumerus"), ("r_wrist", "rradius"), ("r_hand", "rhand"),
]
JOINT_NAMES = [j for j, _ in JOINTS]
PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 11, 14, 15, 16, 11, 18, 19, 20]
# 左右镜像时互换的关节下标
MIRROR = [0, 5, 6, 7, 8, 1, 2, 3, 4, 9, 10, 11, 12, 13, 18, 19, 20, 21, 14, 15, 16, 17]


def _euler(rx, ry, rz):
    """R = Rz @ Ry @ Rx（先绕 x 转）。输入弧度，形状 (...,)，输出 (...,3,3)。"""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    R = np.empty(np.shape(rx) + (3, 3))
    R[..., 0, 0] = cz * cy
    R[..., 0, 1] = cz * sy * sx - sz * cx
    R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy
    R[..., 1, 1] = sz * sy * sx + cz * cx
    R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy
    R[..., 2, 1] = cy * sx
    R[..., 2, 2] = cy * cx
    return R


class Skeleton:
    def __init__(self, path: str):
        self.bones: dict[str, dict] = {}
        self.children: dict[str, list[str]] = {}
        self.root_axis = np.zeros(3)
        self.root_order = ["TX", "TY", "TZ", "RX", "RY", "RZ"]
        section, cur = None, None
        for raw in open(path, encoding="latin-1"):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(":"):
                section = line.split()[0][1:]
                continue
            tok = line.split()
            if section == "root":
                if tok[0] == "order":
                    self.root_order = [t.upper() for t in tok[1:]]
                elif tok[0] == "orientation":
                    self.root_axis = np.array([float(x) for x in tok[1:4]])
            elif section == "bonedata":
                if tok[0] == "begin":
                    cur = {"dof": []}
                elif tok[0] == "end":
                    self.bones[cur["name"]] = cur
                    cur = None
                elif cur is not None:
                    if tok[0] == "name":
                        cur["name"] = tok[1]
                    elif tok[0] == "direction":
                        cur["direction"] = np.array([float(x) for x in tok[1:4]])
                    elif tok[0] == "length":
                        cur["length"] = float(tok[1])
                    elif tok[0] == "axis":
                        cur["axis"] = np.array([float(x) for x in tok[1:4]])
                    elif tok[0] == "dof":
                        cur["dof"] = [t.lower() for t in tok[1:]]
            elif section == "hierarchy":
                if tok[0] in ("begin", "end"):
                    continue
                self.children[tok[0]] = tok[1:]
        self.parent = {c: p for p, cs in self.children.items() for c in cs}
        # 拓扑序
        self.order, stack = [], ["root"]
        while stack:
            b = stack.pop(0)
            self.order.append(b)
            stack.extend(self.children.get(b, []))
        for b in self.bones.values():
            C = _euler(*np.deg2rad(b["axis"]))
            b["C"], b["Cinv"] = C, C.T
        leg = sum(self.bones[n]["length"] for n in ("lfemur", "ltibia", "rfemur", "rtibia")) / 2
        self.scale = CANON_LEG_M / (leg * ASF_TO_M) * ASF_TO_M  # ASF 单位 -> 统一身材后的米

    def fk(self, motion: dict[str, np.ndarray]) -> np.ndarray:
        """motion: 骨骼名 -> (T, 自由度数) 的角度（度）/root 为 (T,6)。返回 (T,22,3) 米。"""
        root = motion["root"]
        T = root.shape[0]
        idx = {k: i for i, k in enumerate(self.root_order)}
        pos = {"root": root[:, [idx["TX"], idx["TY"], idx["TZ"]]]}
        ang = np.deg2rad(root[:, [idx["RX"], idx["RY"], idx["RZ"]]])
        C0 = _euler(*np.deg2rad(self.root_axis))
        G = {"root": C0 @ _euler(ang[:, 0], ang[:, 1], ang[:, 2]) @ C0.T}
        for name in self.order[1:]:
            b, p = self.bones[name], self.parent[name]
            rot = np.zeros((T, 3))
            if b["dof"] and name in motion:
                vals = motion[name]
                for k, d in enumerate(b["dof"]):
                    rot[:, "xyz".index(d[1])] = np.deg2rad(vals[:, k])
            L = b["C"] @ _euler(rot[:, 0], rot[:, 1], rot[:, 2]) @ b["Cinv"]
            G[name] = G[p] @ L
            pos[name] = pos[p] + b["length"] * (G[name] @ b["direction"])
        out = np.stack([pos[src] for _, src in JOINTS], axis=1) * self.scale
        return out.astype(np.float32)


def load_amc(path: str, step: int = 4) -> dict[str, np.ndarray]:
    """读取 AMC，每 step 帧取一帧（120 帧/秒 -> 30 帧/秒）。"""
    lines = open(path, encoding="latin-1").read().split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip().isdigit())
    lines = [l for l in lines[start:] if l.strip()]
    # 每帧的行数：到下一个纯数字行为止
    per = next(i for i in range(1, len(lines)) if lines[i].strip().isdigit())
    n = len(lines) // per
    out: dict[str, list] = {}
    names = [lines[j].split()[0] for j in range(1, per)]
    for j, name in enumerate(names, start=1):
        rows = [lines[f * per + j].split() for f in range(0, n, step)]
        if any(r[0] != name for r in rows):
            raise ValueError(f"AMC 帧布局不一致: {path}")
        out[name] = np.array([r[1:] for r in rows], dtype=np.float64)
    return out
