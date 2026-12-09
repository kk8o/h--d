"""在 CMU 走跑数据的基础上加入 100STYLE 的一部分风格，生成合并训练集 dataset/locomotion2.npz。

用法: python data/build_combined.py [100STYLE 目录]
只取"向前走(FW)"和"向前跑(FR)"两类文件；100STYLE 的跑是小场地慢跑（约 1.3–2.6 米/秒）。
"""
from __future__ import annotations
import sys, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "model"))
import style100 as S
import features as F

# 接近正常走跑、只在体态和摆臂上有差别的风格（全部左右对称，可以镜像）
STYLES = ["Neutral", "Rushed", "Elated", "Proud", "Strutting", "Depressed", "BigSteps", "Angry",
          "WildArms", "ArmsBySide", "Stiff", "BentForward", "LeanBack"]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw/100style/100STYLE"
    d = np.load("dataset/locomotion.npz")
    parents, mir = d["parents"], d["mirror"]
    canon = F.canon_lengths(d["pos"], parents, mir)
    st = d["starts"]
    clips = [d["pos"][st[i]:st[i + 1]] for i in range(len(st) - 1)]
    names, descs, gaits = list(d["names"]), list(d["descs"]), list(d["gaits"])
    weight = [8.0 if g else 1.0 for g in gaits]; source = [0] * len(clips)
    cuts = S.cuts(root); t0 = time.time(); mins = {0: 0.0, 1: 0.0}
    for sty in STYLES:
        for mv, g in (("FW", 0), ("FR", 1)):
            if (sty, mv) not in cuts: print("缺", sty, mv); continue
            P = S.convert(os.path.join(root, sty, f"{sty}_{mv}.bvh"), cuts[(sty, mv)])
            P = F.project(P, parents, canon)                 # 直接换成与 CMU 相同的标准骨长
            P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2)
            sp = np.linalg.norm(np.diff(P[:, 0, [0, 2]], axis=0), axis=1) * 30
            assert np.isfinite(P).all() and sp.max() < 9, (sty, mv, sp.max())
            clips.append(P.astype(np.float32)); names.append(f"100s_{sty}_{mv}"); descs.append(f"100STYLE {sty} {mv}")
            gaits.append(g); weight.append(2.0 if g else 1.0); source.append(1); mins[g] += len(P) / 1800
    starts = np.cumsum([0] + [len(c) for c in clips])
    np.savez_compressed("dataset/locomotion2.npz", pos=np.concatenate(clips, 0), starts=starts, names=np.array(names), descs=np.array(descs),
                        gaits=np.array(gaits), weight=np.array(weight, np.float32), source=np.array(source),
                        parents=parents, joint_names=d["joint_names"], mirror=mir, fps=d["fps"])
    print(f"100STYLE 新增：走 {mins[0]:.1f} 分钟，跑 {mins[1]:.1f} 分钟，{len(STYLES)} 种风格；合计 {len(clips)} 片段 {starts[-1]} 帧；用时 {time.time()-t0:.0f} 秒")


if __name__ == "__main__":
    main()
