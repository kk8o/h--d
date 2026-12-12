import json,sys
for s in range(3):
    c=json.load(open(f"runs/e002_s{s}/eval013.json",encoding="utf-8")); e=json.load(open(f"runs/e015_s{s}/eval019.json",encoding="utf-8"))
    if s==0: print("keys",list(e.keys()))
    C=c["新规则"]; E=e["新规则"]; fails=[]
    print(f"--- 种子 {s}")
    for r in ("旧规则","新规则"):
        print(r,"侧移 对照/实验:",[(g,c[r]["起步"][g]["lat"],e[r]["起步"][g]["lat"]) for g in ("慢走","走","跑")])
    print("前倾 对照/实验:",[(g,C["起步"][g]["lean_peak"],E["起步"][g]["lean_peak"]) for g in ("慢走","走","跑")])
    print("t_acc/over:",[(g,C["起步"][g]["t_acc"],E["起步"][g]["t_acc"],C["起步"][g]["over"],E["起步"][g]["over"]) for g in ("慢走","走","跑")])
    for g in ("走","跑"):
        a,b=C["匀速"][g],E["匀速"][g]; print("匀速",g,a,b)
        if not 0.95<=b["follow"]<=1.05: fails.append(f"匀速{g}跟随{b['follow']}")
        if b["skate"]>a["skate"]*1.1+1e-9: fails.append(f"匀速{g}脚滑{b['skate']}>{a['skate']}x1.1")
    for g in ("慢走","走","跑"):
        b=E["起步"][g]
        if b["ok"]!=b["n"] or abs(b["end_dev"])>0.15: fails.append(f"起步{g}")
        b=E["停步"][g]; a=C["停步"][g]; print("停步",g,"对照",a["t"],a["dist"],a["t_cmd"],"实验",b["t"],b["dist"],b["t_cmd"])
        if b["ok"]!=b["n"] or b["end_speed"]>=0.10: fails.append(f"停步{g}")
    t=E["停步"]["慢走"]["t"]
    if not (0.17<=t<=0.89): fails.append(f"慢走停步用时{t}")
    t=E["停步"]["走"]["t"]
    if not (0.47<=t<=1.67): fails.append(f"走停步用时{t}")
    d=E["停步"]["走"]["dist"]
    if not (0.30<=d<=0.63): fails.append(f"走停步距离{d}")
    for k,b in E["换方向"].items():
        a=C["换方向"][k]; print("换",k,"脚滑",a["skate"],b["skate"],"到位",a["settle"],b["settle"])
        if not 0.8<=b["follow"]<=1.2: fails.append(k+"跟随")
        if b["yaw_dev"]>=20: fails.append(k+"偏转")
        if b["min_pelvis"]<0.85: fails.append(k+"骨盆")
        if b["settle"] is None: fails.append(k+"未到位")
        if b["skate"]>a["skate"]*1.2+1e-9: fails.append(f"{k}脚滑{b['skate']}>{a['skate']}x1.2")
    for k,b in E["转弯"].items():
        a=C["转弯"][k]; print("转",k,"脚滑",a["skate"],b["skate"],"偏离",a["dev"],b["dev"],"v",b["v"],"骨盆",b["min_pelvis"])
        if abs(b["v"]/b["want"]-1)>0.10: fails.append(k+"末速")
        if b["min_pelvis"]<0.85: fails.append(k+"骨盆")
        if b["skate"]>a["skate"]*1.1+1e-9: fails.append(f"{k}脚滑{b['skate']}>{a['skate']}x1.1")
        if b["dev"]>a["dev"]+0.3+1e-9: fails.append(f"{k}偏离{b['dev']}>{a['dev']}+0.3")
    print("A2 不满足:",fails or "无")
