"""实验 029：跑着跳过障碍的数据，写 dataset/locomotion8.npz 和 dataset/jump_events8.json。

用法（在 motion/ 下）: python -I data/build_runjump.py <cmu目录>      # 先要有 dataset/locomotion7.npz（data/build_select.py）

- 走跑片段：locomotion7 的前 n3 个（= locomotion3），逐位相同。
- 站着起跳（kind 4）：locomotion7 里起跳前速度 < 0.4 米/秒的跳，窗口和三个时刻原样。
- 跑动中单脚起跳（kind 5）：data/jump_selection.json「跨越障碍」里的“跑动中单脚起跳”8 次和“跳得低”2 次，整段使用。
  ACCAD 的 3 段原样拿 locomotion7 的；CMU 127_21/22/25–28、75_01 新读（帧率判断同 build_jumps），投到标准骨长、地面对齐。
  三个时刻：离地 a、落地 b 按“双脚离地 5–24 帧、骨盆升得最高的那段”；预备开始 o = a − RUN_PREP（固定，运行时代码按步伐周期安排起跳，提前这么多帧给模型）。
- locomotion7 里其余起跳前就在走或跑的跳（换脚落地的跨跳、走中双脚起跳等）不用：它们不是这次要的那种，按站着起跳处理也不对。
"""
from __future__ import annotations
import sys, os, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "model"))
import build_jumps as BJ, features as F
from cmu import Skeleton, load_amc

RUN_PREP = F.RUN_PREP  # 帧：预备开始到离地（0.4 秒，约跑步半个周期）
G = 9.81


def cmu_trial(base, subj, trial):
    sk = Skeleton(os.path.join(base, subj, f"{subj}.asf")); meta = json.load(open(os.path.join(base, subj, "meta.json"), encoding="utf-8"))
    acc = []
    for t in meta["trials"]:      # 帧率：先按 120 帧/秒读，腾空时下落加速度约 4 倍重力的按 60 帧/秒（同 build_jumps）
        amc = os.path.join(base, subj, f"{subj}_{t}.amc")
        if not os.path.exists(amc): continue
        P = sk.fk(load_amc(amc, 4)); P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2)
        acc += [-2 * np.polyfit(np.arange(a, b) / 30, P[a:b, 0, 1], 2)[0] for a, b in BJ.runs((BJ.clearance(P) > 0.05).all(1), 6)]
    step = 2 if acc and np.median(acc) > 2.2 * G else 4
    return sk.fk(load_amc(os.path.join(base, subj, f"{subj}_{trial}.amc"), step)), meta["trials"][trial], step


def flight(P):
    lo = BJ.clearance(P); y = P[:, 0, 1]
    fl = [(a, b) for a, b in BJ.runs((lo > 0.05).all(1), 3) if 5 <= b - a <= 24 and a >= 5 and b < len(P) - 1]
    return max(fl, key=lambda r: y[r[0]:r[1]].max() - np.median(y))


def main():
    sys.stdout.reconfigure(encoding="utf-8"); base = sys.argv[1]
    d7 = np.load("dataset/locomotion7.npz"); st7 = d7["starts"]; n3 = int(d7["n3"]); n7 = list(d7["names"])
    d3 = np.load("dataset/locomotion3.npz"); assert np.array_equal(d7["pos"][:st7[n3]], d3["pos"][:d3["starts"][n3]])
    canon = F.canon_lengths(d3["pos"], d3["parents"], d3["mirror"])
    sel = json.load(open(os.path.join(HERE, "jump_selection.json"), encoding="utf-8"))["跨越障碍"]
    want = sel["跑动中单脚起跳"] + sel["跑动中单脚起跳_跳得低"]
    acc_names = {"accad_" + s["clip"] for s in want if s["source"] == "ACCAD"}
    keep = list(range(n3)); rows = []
    for i in range(n3, len(st7) - 1):      # 站着起跳：起跳前速度 < 0.4 米/秒
        W = d7["pos"][st7[i]:st7[i + 1]].astype(np.float64); o, a, b = (int(v) for v in d7["jump_ev"][i])
        sp = np.r_[0, np.linalg.norm(np.diff(W[:, 0, [0, 2]], axis=0), axis=1) * 30]; pre_v = float(np.median(sp[max(a - 30, 0):max(a - 10, 1)]))
        if n7[i] in acc_names: continue
        if pre_v < 0.4: keep.append(i)
        else: rows.append(dict(name=n7[i], 不用="起跳前在走或跑，但不是跑动中单脚起跳", pre_v=round(pre_v, 2)))
    clips = [d7["pos"][st7[i]:st7[i + 1]] for i in keep]
    names, descs, gaits = [str(d7["names"][i]) for i in keep], [str(d7["descs"][i]) for i in keep], [int(d7["gaits"][i]) for i in keep]
    weight, source, kind = [float(d7["weight"][i]) for i in keep], [int(d7["source"][i]) for i in keep], [int(d7["kind"][i]) for i in keep]
    ev = [[int(v) for v in d7["jump_ev"][i]] for i in keep]
    n_stand = len(keep) - n3
    for s in want:
        if s["source"] == "ACCAD":
            i = n7.index("accad_" + s["clip"]); P = d7["pos"][st7[i]:st7[i + 1]].astype(np.float64); nm, desc, src = n7[i], str(d7["descs"][i]), 3
        else:
            subj, t = s["clip"].split("_"); P, desc, step = cmu_trial(base, subj, t)
            P = F.project(P.astype(np.float64), d3["parents"], canon); P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2); nm, desc, src = f"runjump_{subj}_{t}", f"CMU {subj}_{t} {desc}", 2
        a, b = flight(P); o = a - RUN_PREP; assert o >= 1 and b + F.JUMP_REC < len(P), (nm, o, a, b, len(P))
        lo = BJ.clearance(P) <= 0.05; last = [max([u for u in range(a) if lo[u, k]]) for k in (0, 1)]
        root, yaw = F.root_traj(P); ph, n_ev = F.gait_phase(P, yaw); assert n_ev >= 2, nm
        xz = P[:, 0, [0, 2]]; sp = np.r_[0, np.linalg.norm(np.diff(xz, axis=0), axis=1) * 30]
        foot = np.minimum(P[:, [3, 7], 1] - 0.06, P[:, [4, 8], 1])
        clips.append(P.astype(np.float32)); names.append(nm); descs.append(desc); gaits.append(1); weight.append(WEIGHT); source.append(src); kind.append(5); ev.append([o, a, b])
        rows.append(dict(name=nm, desc=desc, source=src, n=len(P), o=o, a=a, b=b, 蹬地脚="左右"[int(np.argmax(last))], 起跳周期度=round(math.degrees(ph[a] % (2 * math.pi)), 1),
                         fl=(b - a) / 30, pre_v=round(float(np.median(sp[max(a - 12, 0):a - 2])), 2), 脚越过高度=round(float(foot[a:b].min(1).max() - foot[max(a - 12, 0):a].min()), 3),
                         dist=round(float(np.linalg.norm(xz[b] - xz[a])), 3), 跳得低=s in sel["跑动中单脚起跳_跳得低"]))
    starts = np.cumsum([0] + [len(c) for c in clips])
    np.savez_compressed("dataset/locomotion8.npz", kind=np.array(kind), n_base=d7["n_base"], n3=n3, jump_ev=np.array(ev), pos=np.concatenate(clips, 0), starts=starts, names=np.array(names), descs=np.array(descs),
                        gaits=np.array(gaits), weight=np.array(weight, np.float32), source=np.array(source), parents=d7["parents"], joint_names=d7["joint_names"], mirror=d7["mirror"], fps=d7["fps"])
    json.dump(rows, open("dataset/jump_events8.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in rows: print(r)
    rj = [r for r in rows if "o" in r]; phm = [r["起跳周期度"] % 180 for r in rj]
    print(f"走跑 {n3} 段；站着起跳 {n_stand} 次；跑动中单脚起跳 {len(rj)} 次；不用 {len(rows) - len(rj)} 次")
    print(f"起跳那一帧的步伐周期（模 180°）中位 {np.median(phm):.1f}°（{min(phm):.0f}–{max(phm):.0f}）；腾空中位 {np.median([r['fl'] for r in rj]):.2f} 秒")


WEIGHT = 24.0          # 跑动中单脚起跳片段的抽样权重（站着起跳 2.0）：10 段很短，取 24 时 30 帧窗口里约占 3%（8 时约 1%）

if __name__ == "__main__":
    main()
