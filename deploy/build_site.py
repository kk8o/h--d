"""把演示站点需要的文件凑齐到 site/：运行时脚本、模型权重、预生成片段。

用法: python deploy/build_site.py        （在 C:/h--d 下运行）
网页本身（site/index.html、site/clips.html）是手写的，不由这里生成。
对外的文件里不出现项目名。
"""
import json, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(ROOT, "motion", "viewer"), os.path.join(ROOT, "site")
SECONDS = 20      # 每个片段保留的秒数

# 运行时：把源码路径换成读者能懂的说法
js = open(os.path.join(SRC, "runtime.js"), encoding="utf-8").read()
js = js.replace("model/generate.py", "训练端的生成脚本").replace("model/footlock.py", "离线版")
js = js.replace("generate.py", "生成脚本")
assert "umanoid" not in js
open(os.path.join(DST, "runtime.js"), "w", encoding="utf-8", newline="\n").write(js)

# 模型权重和运行时的文件名/地址带内容哈希：Cloudflare 会让浏览器把静态文件缓存几小时，换了模型不能让人拿到旧的
import hashlib, re, glob
h = lambda b: hashlib.sha256(b).hexdigest()[:10]
for old in glob.glob(os.path.join(DST, "model.*.bin")) + [os.path.join(DST, "model.bin")]:
    if os.path.exists(old): os.remove(old)
blob = open(os.path.join(SRC, "model.bin"), "rb").read(); bin_name = f"model.{h(blob)}.bin"
open(os.path.join(DST, bin_name), "wb").write(blob)
meta = json.load(open(os.path.join(SRC, "model.json"), encoding="utf-8")); meta["bin"] = bin_name; meta["bin_bytes"] = len(blob)
json.dump(meta, open(os.path.join(DST, "model.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
# 网页：deploy/pages/*.html 是各页正文（第一行注释写 标题 | 描述 | 导航键），这里套上统一的页头页脚。
# deploy/pages/en/ 是英文版，生成到 site/en/，样式、图表脚本、数据和模型与中文版共用。
REPO = "https://github.com/kk8o/h--d"
LANGS = {
    "zh": dict(html="zh-CN", sub="", up="", navlabel="主导航", play="play.html", other="en", other_label="EN", other_lang="en",
               nav=[("index", "首页", "./"), ("play", "试一试", None), ("how", "原理", "how.html"), ("training", "训练过程", "training.html"),
                    ("eval", "评测", "eval.html"), ("data", "数据", "data.html"), ("reproduce", "复现 / 给 AI", "reproduce.html")],
               foot=f'一个公开的学习项目。数据来自 <a href="data.html">CMU 动捕库与 100STYLE</a>。<a href="{REPO}">源码</a> · <a href="{REPO}/issues">讨论</a> · <a href="llms.txt">llms.txt</a>'),
    "en": dict(html="en", sub="en", up="../", navlabel="Main", play="../play.html?lang=en", other="zh", other_label="中文", other_lang="zh-CN",
               nav=[("index", "Home", "./"), ("play", "Try it", None), ("how", "How it works", "how.html"), ("training", "Training log", "training.html"),
                    ("eval", "Evaluation", "eval.html"), ("data", "Data", "data.html"), ("reproduce", "Reproduce / for AI", "reproduce.html")],
               foot=f'An open learning project. Data from the <a href="data.html">CMU mocap database and 100STYLE</a>. <a href="{REPO}">Source</a> · <a href="{REPO}/issues">Discuss</a> · <a href="llms.txt">llms.txt</a>'),
}
ICON = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%230c0c0c'/%3E%3Crect x='6' y='14' width='8' height='3' fill='%23f4f4f4'/%3E%3Crect x='18' y='14' width='8' height='3' fill='%23f4f4f4'/%3E%3C/svg%3E"
ver = lambda f: h(open(os.path.join(DST, f), "rb").read())
SITE = "https://h--d.com/"
for lang, L in LANGS.items():
    PAGES = os.path.join(ROOT, "deploy", "pages", L["sub"]); OUT = os.path.join(DST, L["sub"]); os.makedirs(OUT, exist_ok=True)
    for f in sorted(os.listdir(PAGES)):
        if f.endswith((".txt", ".md")): shutil.copyfile(os.path.join(PAGES, f), os.path.join(OUT, f))
        if not f.endswith(".html"): continue
        src = open(os.path.join(PAGES, f), encoding="utf-8").read()
        head, body = src.split("-->", 1); title, desc, key = [x.strip() for x in head.replace("<!--", "").split("|")]
        cur = ' aria-current="page"'
        nav = "".join(f'<li><a href="{u or L["play"]}"{cur if k == key else ""}>{t}</a></li>' for k, t, u in L["nav"])
        page = "" if f == "index.html" else f
        other = (("en/" if lang == "zh" else "../") + page)          # 同一页的另一种语言
        url = {"zh": SITE + page, "en": SITE + "en/" + page}
        html = f"""<!doctype html>
<html lang="{L['html']}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<link rel="alternate" hreflang="zh-CN" href="{url['zh']}">
<link rel="alternate" hreflang="en" href="{url['en']}">
<link rel="icon" href="{ICON}">
<link rel="stylesheet" href="{L['up']}site.css?v={ver('site.css')}">
</head>
<body>
<header class="site-header"><div class="in">
  <a class="brand" href="./">h--d</a>
  <nav aria-label="{L['navlabel']}"><ul>{nav}<li><a href="{REPO}" rel="noopener">GitHub ↗</a></li><li><a class="lang" href="{other}" lang="{L['other_lang']}" hreflang="{L['other_lang']}">{L['other_label']}</a></li></ul></nav>
</div></header>
<main>{body.strip()}
</main>
<footer><div class="in">
  <span>h--d © 2026 / Always unfinished_</span>
  <span>{L['foot']}</span>
</div></footer>
<script src="{L['up']}charts.js?v={ver('charts.js')}" defer></script>
</body>
</html>
"""
        open(os.path.join(OUT, f), "w", encoding="utf-8", newline=chr(10)).write(html)
for f in ("play.html",):
    page = open(os.path.join(DST, f), encoding="utf-8").read()
    page = re.sub(r'runtime\.js(\?v=\w+)?"', f'runtime.js?v={h(js.encode())}"', page)
    open(os.path.join(DST, f), "w", encoding="utf-8", newline=chr(10)).write(page)

# 片段：只留模型生成的，截到 SECONDS 秒，坐标保留到毫米
txt = open(os.path.join(SRC, "rollouts.js"), encoding="utf-8").read()
clips = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])["clips"]
out = []
for c in clips:
    n = SECONDS * 30
    out.append({"label": c["label"].split("：", 1)[1], "frames": [[round(v, 3) for v in fr] for fr in c["frames"][:n]],
                "path": [[round(v, 2) for v in p] for p in c["path"][:n:3]]})
json.dump({"clips": out}, open(os.path.join(DST, "clips.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

for d, _, fs in os.walk(DST):
    for f in sorted(fs):
        print(f"{os.path.relpath(os.path.join(d, f), DST):22s} {os.path.getsize(os.path.join(d, f)) / 1e6:7.2f} MB")
bad = [f for d, _, fs in os.walk(DST) for f in fs if f.endswith((".html", ".js", ".json", ".md", ".txt", ".css")) and "umanoid" in open(os.path.join(d, f), encoding="utf-8").read()]
assert not bad, bad
