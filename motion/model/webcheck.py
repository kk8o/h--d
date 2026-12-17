"""核对浏览器运行脚本（viewer/runtime.js）与 Python（eval001.rollout）逐帧一致：这里把 Python 的结果写成 json，model/webcheck.js 用同样的指令重跑并比较。

用法: python model/webcheck.py runs/e015_s2 out.json   然后   node model/webcheck.js <导出目录> out.json
"""
from __future__ import annotations
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, lead as LDM
from plan import NEW

# (名字, 秒, sched [(时刻, 速度, 步态)], 路线规则 新/旧, 两条规则开关)
CASES = [
    ("站 1 秒后走 1.3", 6, [(1, 1.3, 0)], 1, 1),
    ("站 1 秒后慢走 0.6", 6, [(1, 0.6, 0)], 1, 1),
    ("站 1 秒后跑 3.5", 7, [(1, 3.5, 1)], 1, 1),
    ("走、停、站 4 秒、再走", 14, [(1, 1.3, 0), (5, 0.0, 0), (10.3, 1.3, 0)], 1, 1),
    ("跑、停、再跑", 16, [(1, 3.5, 1), (6, 0.0, 1), (10.7, 3.5, 1)], 1, 1),
    ("站 1 秒后走 1.3（旧路线规则）", 6, [(1, 1.3, 0)], 0, 1),
    ("站 1 秒后跑 3.5（规则关）", 7, [(1, 3.5, 1)], 1, 0),
]


# 带"跳"输入的模型另加：(名字, 秒, sched, 按键时刻, 做法, 腾空秒, 预备秒, 水平总位移)；None = 数据的中位数
JUMPS = [
    ("站 1 秒后向前跳（模型全包）", 5, None, 1.0, "model", None, None, 1.0),
    ("站 1 秒后向前跳（腾空时骨盆按抛物线）", 5, None, 1.0, "engine", None, None, 1.0),
    ("站 1 秒后原地跳（模型全包）", 5, None, 1.0, "model", None, None, 0.0),
    ("向前跳高一点、预备快一点（抛物线）", 5, None, 1.0, "engine", 0.5, 0.45, 1.0),
    ("走、停、站 2.5 秒后向前跳（模型全包）", 10, [(0.5, 1.3, 0), (2.7, 0.0, 0)], 5.2, "model", None, None, 1.0),
    ("站 1 秒后向前跳（播真人片段）", 5, None, 1.0, "canned", None, None, 1.0),
    ("走、停、站 2.5 秒后原地跳（播真人片段）", 10, [(0.5, 1.3, 0), (2.7, 0.0, 0)], 5.2, "canned", None, None, 0.0),
]
# 带跑动中起跳的模型（实验 029）另加：(名字, 秒, sched, 按键时刻)
RUNJUMPS = [("跑 3.0 时按键跑着跳", 8, [(0.5, 3.0, 1)], 4.0), ("跑 3.0 时按键跑着跳（换一个时刻）", 8, [(0.5, 3.0, 1)], 4.45)]


def main():
    S = E.load(sys.argv[1]); out = []
    if S["jump"]:
        import eval020 as V, export_jumps as XJ
        LDM.RULES = True; picked = XJ.pick(S)
        if S["prog"]: E.PROG_MODE, E.GLIDE_N = "glide", 5      # 实验 024：位置由程序定的带跳模型，按评测的做法用滑过去 5 帧
        for name, sec, sched, t, air, tf, tp, d in JUMPS:
            sc = [(t_, v, (0, 1), g, 0) for t_, v, g in sched] if sched else None
            if air == "canned":
                A, cons, roots, _ = E.rollout(S, sec, sched=sc, plan=NEW); nm, clip, ev, _ = picked["原地" if d < 0.3 else "向前"]; A = V.canned(A, roots, int(round(t * 30)), clip, ev)
            else: A, cons, roots, _ = E.rollout(S, sec, sched=sc, plan=NEW, jump=dict(t=t, tf=tf, tp=tp, d=d, air=air))
            out.append(dict(name=name, sec=sec, sched=sched or [], plan=1, rules=1, glide=5 if S["prog"] else None, jump=dict(t=t, air=air, tf=tf, tp=tp, d=d, clip="原地" if d < 0.3 else "向前"), frames=np.round(A, 6).reshape(len(A), -1).tolist(), yaw=roots[:, 2].tolist()))
        for name, sec, sched, t in (RUNJUMPS if "run" in (S["jstats"] or {}) else []):
            A, cons, roots, _ = E.rollout(S, sec, sched=[(t_, v, (0, 1), g, 0) for t_, v, g in sched], plan=NEW, jump=dict(t=t, run=True))
            out.append(dict(name=name, sec=sec, sched=sched, plan=1, rules=1, glide=5 if S["prog"] else None, jump=dict(t=t, air="run"), frames=np.round(A, 6).reshape(len(A), -1).tolist(), yaw=roots[:, 2].tolist()))
        E.PROG_MODE, E.GLIDE_N = "shift", 10
    for name, sec, sched, plan, rules in CASES:
        if S["prog"]: break      # 位置由程序定的模型（实验 022）另跑，见下
        LDM.RULES = bool(rules) and S["lead"]
        A, cons, roots, _ = E.rollout(S, sec, sched=[(t, v, (0, 1), g, 0) for t, v, g in sched], plan=NEW if plan else None)
        out.append(dict(name=name, sec=sec, sched=sched, plan=plan, rules=rules, frames=np.round(A, 6).reshape(len(A), -1).tolist(), yaw=roots[:, 2].tolist()))
    if S["prog"]:      # 只支持新路线规则；两种接法：一次改完（glide=1）和滑过去 5 帧
        for n in (1, 5):
            E.PROG_MODE, E.GLIDE_N = ("shift" if n == 1 else "glide"), n
            for name, sec, sched, plan, rules in CASES:
                if not plan: continue
                LDM.RULES = bool(rules) and S["lead"]
                A, cons, roots, _ = E.rollout(S, sec, sched=[(t, v, (0, 1), g, 0) for t, v, g in sched], plan=NEW)
                out.append(dict(name=f"{name}（滑过去 {n} 帧）", sec=sec, sched=sched, plan=plan, rules=rules, glide=n, frames=np.round(A, 6).reshape(len(A), -1).tolist(), yaw=roots[:, 2].tolist()))
        E.PROG_MODE, E.GLIDE_N = "shift", 10
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
    print("已写入", sys.argv[2])


if __name__ == "__main__":
    main()
