"""在 CMU 走跑数据的基础上加入 100STYLE 的一部分风格，生成合并训练集。

用法: python data/build_combined.py [100STYLE 目录] [--all]
默认只取"向前走(FW)"和"向前跑(FR)"，写 dataset/locomotion2.npz；100STYLE 的跑是小场地慢跑（约 1.3–2.6 米/秒）。
加 --all 再取后退走/跑(BW/BR)、侧走/侧跑(SW/SR)、原地站立(ID)，写 dataset/locomotion3.npz。
每个片段记一个 kind：0 向前，1 后退，2 侧向，3 原地。前面 n_base 个片段与 locomotion2 完全相同。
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
    full = "--all" in sys.argv; args = [x for x in sys.argv[1:] if x != "--all"]
    root = args[0] if args else "data/raw/100style/100STYLE"
    d = np.load("dataset/locomotion.npz")
    parents, mir = d["parents"], d["mirror"]
    canon = F.canon_lengths(d["pos"], parents, mir)
    st = d["starts"]
    clips = [d["pos"][st[i]:st[i + 1]] for i in range(len(st) - 1)]
    names, descs, gaits = list(d["names"]), list(d["descs"]), list(d["gaits"])
    weight = [8.0 if g else 1.0 for g in gaits]; source = [0] * len(clips); kind = [0] * len(clips)
    cuts = S.cuts(root); t0 = time.time(); mins = {}
    MOVES = [("FW", 0, 0, 1.0), ("FR", 1, 0, 2.0)]
    EXTRA = [("BW", 0, 1, 1.0), ("BR", 1, 1, 2.0), ("SW", 0, 2, 1.0), ("SR", 1, 2, 2.0), ("ID", 0, 3, 4.0)]      # (文件, 步态, kind, 抽样权重)
    n_base = None
    for moves in ([MOVES, EXTRA] if full else [MOVES]):
        for sty in STYLES:
            for mv, g, kd, wt in moves:
                if (sty, mv) not in cuts: print("缺", sty, mv); continue
                P = S.convert(os.path.join(root, sty, f"{sty}_{mv}.bvh"), cuts[(sty, mv)])
                P = F.project(P, parents, canon)                 # 直接换成与 CMU 相同的标准骨长
                P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2)
                sp = np.linalg.norm(np.diff(P[:, 0, [0, 2]], axis=0), axis=1) * 30
                assert np.isfinite(P).all() and sp.max() < 9, (sty, mv, sp.max())
                clips.append(P.astype(np.float32)); names.append(f"100s_{sty}_{mv}"); descs.append(f"100STYLE {sty} {mv}")
                gaits.append(g); weight.append(wt); source.append(1); kind.append(kd); mins[mv] = mins.get(mv, 0.0) + len(P) / 1800
        if n_base is None: n_base = len(clips)
    starts = np.cumsum([0] + [len(c) for c in clips])
    np.savez_compressed("dataset/locomotion3.npz" if full else "dataset/locomotion2.npz", kind=np.array(kind), n_base=n_base, pos=np.concatenate(clips, 0), starts=starts, names=np.array(names), descs=np.array(descs),
                        gaits=np.array(gaits), weight=np.array(weight, np.float32), source=np.array(source),
                        parents=parents, joint_names=d["joint_names"], mirror=mir, fps=d["fps"])
    print("100STYLE 新增（分钟）：" + "，".join(f"{k} {v:.1f}" for k, v in mins.items()) + f"；{len(STYLES)} 种风格；合计 {len(clips)} 片段 {starts[-1]} 帧（{starts[-1]/108000:.1f} 小时）；用时 {time.time()-t0:.0f} 秒")


if __name__ == "__main__":
    main()
