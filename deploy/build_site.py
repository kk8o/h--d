"""把网站需要的文件凑齐到 site/（0.3.0）：运行时脚本、模型权重、3D 角色、各页 HTML。

用法: python deploy/build_site.py        （在 C:/h--d 下运行）
  · deploy/pages/*.html 是各页正文（第一行注释写 标题 | 描述 | 导航键），这里套上统一的页头页脚
  · deploy/play.html 是全屏操控页（自带样式和脚本），这里只填版本号
  · deploy/experiments.json 生成"实验"页的档案列表（替换 experiments.html 里的 <!--EXPERIMENTS-->）
  · 模型来自 motion/viewer/e029/s1（实验 029 种子 1，带标准站姿）
  · 3D 角色：three.js、three-vrm（MIT，带许可文件）和五个 VRM（pixiv 示例、自制大肥鱼的女仆版和小童版、自制克劳德短裙版、自制 GPT 龙娘）
对外的文件里不出现项目名。英文版在 deploy/pages/en/，生成到 site/en/。
"""
import glob, hashlib, html, json, os, re, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(ROOT, "motion", "viewer"), os.path.join(ROOT, "site")
MODEL = os.path.join(SRC, "e029", "s1")
VERSION, VDATE = "0.3.0", "2026-12"
REPO = "https://github.com/kk8o/h--d"
SITE = "https://h--d.com/"
h = lambda b: hashlib.sha256(b).hexdigest()[:10]
read = lambda p: open(p, encoding="utf-8").read()
def write(p, s):
    os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w", encoding="utf-8", newline="\n").write(s)

# ---- 运行时脚本：把源码路径换成读者能懂的说法 ----
js = {}
for f in ("runtime.js", "body.js", "pose2rot.js", "shell3d.js", "sim.js", "stage.js"):
    s = read(os.path.join(SRC, f))
    s = s.replace("model/generate.py", "训练端的生成脚本").replace("model/footlock.py", "离线版").replace("generate.py", "生成脚本")
    s = s.replace("只在本地用。", "").replace("（试验，只在本地）", "")
    js[f] = s; write(os.path.join(DST, f), s)

# ---- 模型：文件名带内容哈希（Cloudflare 会缓存几小时，换了模型不能让人拿到旧的） ----
for old in glob.glob(os.path.join(DST, "model.*.bin")): os.remove(old)
blob = open(os.path.join(MODEL, "model.bin"), "rb").read(); bin_name = f"model.{h(blob)}.bin"
open(os.path.join(DST, bin_name), "wb").write(blob)
meta = json.load(open(os.path.join(MODEL, "model.json"), encoding="utf-8")); meta["bin"] = bin_name; meta["bin_bytes"] = len(blob)
json.dump(meta, open(os.path.join(DST, "model.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

# ---- 3D 角色：程序库和角色文件 ----
LIB = [("lib/three/three.module.js",), ("lib/three/three.core.js",), ("lib/three/LICENSE",), ("lib/three/addons/loaders/GLTFLoader.js",),
       ("lib/three/addons/utils/BufferGeometryUtils.js",), ("lib/three/addons/utils/SkeletonUtils.js",),
       ("lib/three-vrm/three-vrm.module.min.js",), ("lib/three-vrm/LICENSE",),
       ("lib/three-vrm-animation/three-vrm-animation.module.min.js",), ("lib/three-vrm-animation/LICENSE",)]
for (rel,) in LIB:
    s, d = os.path.join(SRC, rel), os.path.join(DST, rel)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(s) or open(d, "rb").read() != open(s, "rb").read(): shutil.copyfile(s, d)
write(os.path.join(DST, "assets", "vrm", "LICENSE.txt"), """sample.<version>.vrm
  VRM1_Constraint_Twist_Sample, (c) 2022 pixiv Inc.
  VRM Public License 1.0 (https://vrm.dev/licenses/1.0/): redistribution and modification allowed, credit unnecessary.

dafeiyu.<version>.vrm
  大肥鱼（鲸鱼娘·女仆）
  Original character design "溟月" (c) 上善无形; maid outfit design (c) ZipZipPipe. Licensed CC BY-NC-SA 4.0.
  This 3D adaptation is also offered under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Attribution required, non-commercial use only, share alike.
  3D model made with Charakuru + Tripo (contains AI-generated content).

dafeiyu-child.<version>.vrm
  大肥鱼（鲸鱼娘·小童）, a chibi child version of the same character.
  Original character design "溟月" (c) 上善无形; maid outfit design (c) ZipZipPipe. Licensed CC BY-NC-SA 4.0.
  This 3D adaptation is also offered under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Attribution required, non-commercial use only, share alike.
  3D model made with Charakuru + Tripo (contains AI-generated content).
claude.<version>.vrm
  克劳德（短裙版）, Claude in a short skirt.
  Original character art by an unknown author. Licensed CC BY-NC-SA 4.0.
  This 3D adaptation is also offered under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Attribution required, non-commercial use only, share alike.
  3D model made with Charakuru + Tripo (contains AI-generated content).
gpt-dragon.<version>.vrm
  GPT 龙娘, GPT dragon girl.
  Original character art by an unknown author. Licensed CC BY-NC-SA 4.0.
  This 3D adaptation is also offered under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Attribution required, non-commercial use only, share alike.
  3D model made with Charakuru + Tripo (contains AI-generated content).

The copies served here have textures reduced to 2048 px and stored as WebP (EXT_texture_webp) to cut download size;
meshes, bones, expressions and spring bones are unchanged.
""")

# 角色文件用瘦身版（贴图 2048、WebP，见 deploy/shrink_vrm.py）；原文件比瘦身版新时重新生成
sys.path.insert(0, os.path.join(ROOT, "deploy")); from shrink_vrm import shrink
# 文件名带内容哈希（服务器给一年的缓存），并放一份预先压好的 .gz（nginx gzip_static 直接发，7.6 MB 的大肥鱼传 3.3 MB）
import gzip
VMB, VFILE = {}, {}
for old in glob.glob(os.path.join(DST, "assets", "vrm", "*.vrm*")): os.remove(old)
for name in ("sample", "dafeiyu", "dafeiyu-child", "claude", "gpt-dragon"):
    s0, s1 = os.path.join(SRC, "assets", "vrm", name + ".vrm"), os.path.join(SRC, "assets", "vrm", "web", name + ".vrm")
    if not os.path.exists(s1) or os.path.getmtime(s1) < os.path.getmtime(s0): shrink(s0, s1)
    data = open(s1, "rb").read(); fn = f"{name}.{h(data)}.vrm"; d = os.path.join(DST, "assets", "vrm", fn)
    open(d, "wb").write(data)
    with open(d + ".gz", "wb") as g: g.write(gzip.compress(data, 9, mtime=0))
    VMB[name], VFILE[name] = f"{len(data) / 1e6:.1f}", "assets/vrm/" + fn
# 套用检查：每个角色被我们的骨架驱动时，身形还是不是它建模时的样子（肩宽、肩高、颈长；见 deploy/check_shell.js）。不过就不出站
import subprocess
_chk = subprocess.run(["node", os.path.join(ROOT, "deploy", "check_shell.js")] + [os.path.join(SRC, "assets", "vrm", "web", n + ".vrm") for n in VFILE],
                      capture_output=True, text=True, encoding="utf-8")
assert _chk.returncode == 0, "\n" + _chk.stdout + _chk.stderr

# ---- 角色页「舞台」：舞蹈动作（.vrma）和音乐（.m4a），文件名带内容哈希；.vrma 另放一份 .gz ----
DANCE = {}
ddst = os.path.join(DST, "assets", "dance"); os.makedirs(ddst, exist_ok=True)
for old in glob.glob(os.path.join(ddst, "*")): os.remove(old)
for f in sorted(glob.glob(os.path.join(SRC, "assets", "dance", "*.*"))):
    data = open(f, "rb").read(); stem, ext = os.path.splitext(os.path.basename(f)); fn = f"{stem}.{h(data)}{ext}"
    open(os.path.join(ddst, fn), "wb").write(data)
    if ext == ".vrma":
        with open(os.path.join(ddst, fn + ".gz"), "wb") as g: g.write(gzip.compress(data, 9, mtime=0))
    DANCE[f"__DANCE_{stem}_{ext[1:]}__"] = "assets/dance/" + fn

# ---- 页面里的图（角色页的制作过程、应用页的截图） ----
os.makedirs(os.path.join(DST, "img"), exist_ok=True)
for f in glob.glob(os.path.join(ROOT, "deploy", "img", "*.webp")): shutil.copyfile(f, os.path.join(DST, "img", os.path.basename(f)))

# ---- 全屏操控页：填版本号 ----
ver = lambda s: h(s.encode())
play = read(os.path.join(ROOT, "deploy", "play.html"))
play = play.replace("__VERSION__", VERSION)
for name, mb in VMB.items(): play = play.replace(f"__MB_{name}__", mb).replace(f"__VRM_{name}__", VFILE[name])
for k, f in (("__V_RUNTIME__", "runtime.js"), ("__V_BODY__", "body.js"), ("__V_POSE2ROT__", "pose2rot.js"), ("__V_SHELL__", "shell3d.js"), ("__V_SIM__", "sim.js")): play = play.replace(k, ver(js[f]))
write(os.path.join(DST, "play.html"), play)

# ---- 实验档案（中文 experiments.json，英文 experiments.en.json，结构相同） ----
MD = {os.path.basename(p)[:3]: os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "motion", "experiments", "*.md"))}
CLS = {"成立": "ok", "不成立": "no", "部分成立": "part", "可行性通过": "part", "只报告": "", "未完成": "wait"}
RES_EN = {"成立": "Held", "不成立": "Did not hold", "部分成立": "Partly held", "可行性通过": "Feasible", "只报告": "Report only", "未完成": "Unfinished"}
def exp_list(lang):
    EXP = json.load(open(os.path.join(ROOT, "deploy", "experiments.json" if lang == "zh" else "experiments.en.json"), encoding="utf-8"))
    zh = lang == "zh"
    T = (dict(all="全部", grp="按主题筛选", q="问题", c="改了什么", f="结果", o="用在哪", rec="完整记录 ↗", sep="、")
         if zh else dict(all="All", grp="Filter by topic", q="Question", c="What changed", f="Result", o="Where it is used", rec="Full record (Chinese) ↗", sep=", "))
    tags = []
    for e in EXP:
        for t in e["tags"]:
            if t not in tags: tags.append(t)
    out = [f'<div class="filters" role="group" aria-label="{T["grp"]}"><button aria-pressed="true" data-tag="">{T["all"]}</button>'
           + "".join(f'<button aria-pressed="false" data-tag="{html.escape(t)}">{html.escape(t)}</button>' for t in tags) + "</div>", '<ol class="archive">']
    for e in reversed(EXP):
        no, md = e["no"], MD.get(e["no"])
        link = f' <a href="{REPO}/blob/main/motion/experiments/{md}">{T["rec"]}</a>' if md else ""
        rows = "".join(f"<dt>{k}</dt><dd>{html.escape(v)}</dd>" for k, v in ((T["q"], e["question"]), (T["c"], e["change"]), (T["f"], e["finding"]), (T["o"], e["online"])) if v)
        res = e["result"] if zh else RES_EN.get(e["result"], e["result"])
        out.append(f'<li data-tags="{html.escape("|".join(e["tags"]))}"><details><summary><span class="no">{no}</span><span class="t">{html.escape(e["title"])}</span>'
                   f'<span class="tag {CLS.get(e["result"], "")}">{html.escape(res)}</span><span class="d">{e["date"][5:]}</span></summary>'
                   f'<dl>{rows}</dl><p class="small">{T["sep"].join(e["tags"])}{link}</p></details></li>')
    out.append("</ol>")
    n = {k: sum(1 for e in EXP if e["result"] == k) for k in CLS}
    summary = (f'<p class="small dim">共 {len(EXP)} 条：成立 {n["成立"]}、部分成立 {n["部分成立"]}、不成立 {n["不成立"]}、未完成 {n["未完成"]}。003–009 是一条偏离主线的探索（被推一把的反应），不在这里。</p>' if zh else
               f'<p class="small dim">{len(EXP)} entries: {n["成立"]} held, {n["部分成立"]} partly held, {n["不成立"]} did not hold, {n["未完成"]} unfinished. 003–009 were a side exploration (reacting to a push) and are not listed.</p>')
    return summary + "\n" + "\n".join(out)

# ---- 各页：套页头页脚。deploy/pages/*.html → site/，deploy/pages/en/*.html → site/en/（样式、脚本、模型共用） ----
ICON = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%230c0c0c'/%3E%3Crect x='6' y='14' width='8' height='3' fill='%23f4f4f4'/%3E%3Crect x='18' y='14' width='8' height='3' fill='%23f4f4f4'/%3E%3C/svg%3E"
fv = lambda f: h(open(os.path.join(DST, f), "rb").read())
LANGS = {
    "zh": dict(html="zh-CN", sub="", up="", nav=["首页", "试一试", "实验", "原理", "角色", "应用", "数据", "复现", "关于"], play="play.html", navlabel="主导航",
               other="EN", other_lang="en", skip="跳到正文", home="h--d 首页",
               foot=f'一个公开的学习项目 · v{VERSION}（{VDATE}） · <a href="about.html#licenses">数据与许可</a> · <a href="{REPO}">源码</a> · <a href="{REPO}/issues">讨论</a> · <a href="llms.txt">llms.txt</a>'),
    "en": dict(html="en", sub="en", up="../", nav=["Home", "Try it", "Experiments", "How it works", "Character", "App", "Data", "Reproduce", "About"], play="../play.html?lang=en", navlabel="Main",
               other="中文", other_lang="zh-CN", skip="Skip to content", home="h--d home",
               foot=f'An open learning project · v{VERSION} ({VDATE}) · <a href="about.html#licenses">Data and licenses</a> · <a href="{REPO}">Source</a> · <a href="{REPO}/issues">Discuss</a> · <a href="llms.txt">llms.txt</a>'),
}
KEYS = [("index", "./"), ("play", None), ("experiments", "experiments.html"), ("how", "how.html"), ("character", "character.html"), ("app", "app.html"), ("data", "data.html"), ("reproduce", "reproduce.html"), ("about", "about.html")]
PAGES = os.path.join(ROOT, "deploy", "pages")
for lang, L in LANGS.items():
    src_dir, out_dir, up = os.path.join(PAGES, L["sub"]), os.path.join(DST, L["sub"]), L["up"]
    for f in sorted(os.listdir(src_dir)):
        if f.endswith((".txt", ".md")): shutil.copyfile(os.path.join(src_dir, f), os.path.join(out_dir, f))
        if not f.endswith(".html"): continue
        src = read(os.path.join(src_dir, f))
        head, body = src.split("-->", 1); title, desc, key = [x.strip() for x in head.replace("<!--", "").split("|")]
        body = body.replace("<!--EXPERIMENTS-->", exp_list(lang) if f == "experiments.html" else "").replace("__VERSION__", VERSION).replace("__PLAY__", L["play"]).replace("__UP__", up)
        for k, v in DANCE.items(): body = body.replace(k, up + v)
        for name in VFILE: body = body.replace(f"__VRM_{name}__", up + VFILE[name])
        body = body.replace("__V_STAGE__", ver(js["stage.js"]))
        cur = ' aria-current="page"'
        nav = "".join(f'<li><a href="{u if u else L["play"]}"{cur if k == key else ""}>{t}</a></li>' for (k, u), t in zip(KEYS, L["nav"]))
        page = "" if f == "index.html" else f
        url = {"zh": SITE + page, "en": SITE + "en/" + page}
        other = ("en/" if lang == "zh" else "../") + page
        full_title = title if f == "index.html" else f"{title} · h--d"
        out = f"""<!doctype html>
<html lang="{L['html']}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{full_title}</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="{url[lang]}">
<link rel="alternate" hreflang="zh-CN" href="{url['zh']}">
<link rel="alternate" hreflang="en" href="{url['en']}">
<link rel="icon" href="{ICON}">
<link rel="stylesheet" href="{up}site.css?v={fv('site.css')}">
</head>
<body>
<a class="skip" href="#main">{L['skip']}</a>
<header class="site-header"><div class="in">
  <a class="brand" href="./" aria-label="{L['home']}">h--d</a><span class="ver">v{VERSION}</span>
  <nav aria-label="{L['navlabel']}"><ul>{nav}<li><a href="{REPO}" rel="noopener">GitHub ↗</a></li><li><a class="lang" href="{other}" lang="{L['other_lang']}" hreflang="{L['other_lang']}">{L['other']}</a></li></ul></nav>
</div></header>
<main id="main" class="page-{key}">{body.strip()}
</main>
<footer><div class="in">
  <div><span class="brand">h--d</span> © 2026 / Always unfinished_</div>
  <div>{L['foot']}</div>
</div></footer>
<script src="{up}charts.js?v={fv('charts.js')}" defer></script>
<script src="{up}site.js?v={fv('site.js')}" defer></script>
</body>
</html>
"""
        write(os.path.join(out_dir, f), out)

# ---- 检查：自己写的文本里不出现项目名。lib/ 和 assets/ 是第三方库和角色文件（VRM 规范里"人形骨架"的英文词与之相同），不查；
# shell3d.js、stage.js 里这个词只允许作为 three-vrm 的接口名出现 ----
bad = []
for d, _, fs in os.walk(DST):
    for f in fs:
        p = os.path.join(d, f); rel = os.path.relpath(p, DST).replace("\\", "/")
        if rel.startswith(("lib/", "assets/")) or not f.endswith((".html", ".js", ".json", ".md", ".txt", ".css")): continue
        s = read(p)
        if rel in ("shell3d.js", "stage.js"): s = s.replace("vrm.h" + "umanoid", "")
        if "umanoid" in s: bad.append(rel)
assert not bad, bad
# 检查：生成的页面里没有漏填的占位符（__VRM_x__、__DANCE_x__ 这类写错名字就会原样上线）
left = {}
for d, _, fs in os.walk(DST):
    for f in fs:
        p = os.path.join(d, f); rel = os.path.relpath(p, DST).replace("\\", "/")
        if rel.startswith(("lib/", "assets/")) or not f.endswith(".html"): continue
        m = sorted(set(re.findall(r"__[A-Z][A-Za-z0-9_-]*?__", read(p))))
        if m: left[rel] = m
assert not left, left
for d, _, fs in os.walk(DST):
    for f in sorted(fs):
        p = os.path.join(d, f)
        if os.path.getsize(p) > 200_000: print(f"{os.path.relpath(p, DST):40s} {os.path.getsize(p) / 1e6:7.2f} MB")
print("ok", VERSION)
