import sys, numpy as np
sys.path.insert(0, "model")
import features as F
from eval010 import speeds
from eval011 import start_at, onsets
d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st, gaits, kind, mir = d["pos"], d["starts"], d["gaits"], d["kind"], d["mirror"]
rows = []
for c in range(len(st) - 1):
    A0 = P[st[c]:st[c + 1]]
    if len(A0) < 90 or kind[c] != 0: continue
    for m, A in ((0, A0), (1, F.mirror(A0, mir))):
        pv, fv = speeds(A); x = None
        for e in onsets(pv):
            r = start_at(A, pv, fv, e)
            if not r: continue
            if x is None: x, _ = F.extract(A, gait=int(gaits[c]))
            ph = lambda t: float(np.degrees(np.arctan2(x[t, -2], x[t, -1])) % 360)
            rows.append((int(gaits[c]), r["cruise"], r["swing"], ph(max(r["tf"] - 30, 0)), ph(r["tf"]), m, c))
for nm, sel in (("走的片段 巡航<1.8", lambda r: r[0] == 0 and r[1] < 1.8), ("巡航≥1.8 或标为跑", lambda r: r[0] == 1 or r[1] >= 1.8)):
    for sw in (0, 1):
        R = [r for r in rows if sel(r) and r[2] == sw]
        if not R: continue
        a = np.radians([r[4] for r in R]); mean = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360; conc = np.hypot(np.sin(a).mean(), np.cos(a).mean())
        print(nm, "先迈", "左" if sw == 0 else "右", "n", len(R), "抬脚时周期 平均角", round(float(mean)), "集中度", round(float(conc), 2), "各次:", sorted(round(r[4]) for r in R)[:40] if len(R) <= 24 else "")
print("跑的起步逐条(步态,巡航,先迈,抬脚前1秒周期,抬脚时周期,镜像,片段):"); [print("  ", r[0], round(r[1], 2), r[2], round(r[3]), round(r[4]), r[5], str(d["names"][r[6]])) for r in rows if (r[0] == 1 or r[1] >= 1.8) and r[5] == 0]
