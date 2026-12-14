"""把“引擎全包”用的真人片段导出给本地预览：每个条件（原地、向前）一段，和 model/eval020.py 挑的是同一段。
片段已换成标准骨架；水平坐标以第一帧骨盆为原点、转到片段自己的朝向（局部 +z 为前）。只供本地预览，不入库、不上线。

用法（在 motion/ 下）: python model/export_jumps.py runs/e021n_s0 viewer/e021/jumps.json
"""
from __future__ import annotations
import sys, os, json, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F, eval001 as E, eval020 as V

def pick(S):
    """每个条件挑一段：{名字: (片段名, 片段, (o, a, b), 量得的总位移)}。与 eval020.evaluate 里 canned 的挑法相同（腾空时长取数据中位数）。"""
    js = S["jstats"]; clips = V.real_clips(S["canon"]); meas = [dict(V.measure(c, ev[0]), i=i) for i, (n, c, ev) in enumerate(clips)]; out = {}
    for name, d in (("原地", 0.0), ("向前", 1.0)):
        cand = [m for m in meas if m.get("ok") and ((m["total"] < 0.3) if d < 0.3 else (0.7 <= m["total"] <= 1.3))]
        best = min(cand, key=lambda m: abs(m["fl"] - js["tf"]) + 0.3 * abs(m["total"] - d)); out[name] = (*clips[best["i"]], best["total"])
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    S = E.load(sys.argv[1]); out = {}
    for name, (nm, clip, (co, ca, cb), total) in pick(S).items():
        ce = min(cb + F.JUMP_REC + 15, len(clip) - 1); seg = clip[co:ce + 1].copy()
        fc = F.facing(clip)[co]; yc = math.atan2(fc[0], fc[1]); loc = F.to_local(seg[:, :, [0, 2]] - seg[0, 0, [0, 2]], yc)
        fr = np.stack([loc[..., 0], seg[:, :, 1], loc[..., 1]], -1)
        out[name] = dict(clip=nm, prep=(ca - co) / F.FPS, flight=(cb - ca) / F.FPS, total=round(total, 3), frames=np.round(fr, 4).reshape(len(fr), -1).tolist())
        print(name, nm, f"{len(fr)} 帧，预备 {(ca - co) / F.FPS:.2f} 秒，腾空 {(cb - ca) / F.FPS:.2f} 秒，总位移 {total:.2f} 米")
    os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
