"""网站用的 VRM 瘦身：贴图最长边缩到 2048、改成 WebP（glTF 扩展 EXT_texture_webp），网格、骨骼、表情、弹簧骨原样不动；制作工具写进去的附加字段（extras）去掉。

用法: python deploy/shrink_vrm.py <输入.vrm> <输出.vrm> [最长边=2048] [WebP 质量=82]
需要 ImageMagick 的 magick 命令。只给网站那份用：three.js 能读 WebP 贴图，但有些 VRM 软件不能，原始文件保留原样。
"""
import json, os, struct, subprocess, sys, tempfile


def strip_extras(o, keep=("targetNames",)):
    """去掉 glTF 里所有 extras（制作工具留下的本机路径、工程标记等），只留网格的表情名 targetNames。返回去掉的键名。"""
    gone = []
    if isinstance(o, dict):
        if isinstance(o.get("extras"), dict):
            gone += [k for k in o["extras"] if k not in keep]
            o["extras"] = {k: v for k, v in o["extras"].items() if k in keep}
            if not o["extras"]: del o["extras"]
        elif "extras" in o: gone.append("extras"); del o["extras"]
        for v in o.values(): gone += strip_extras(v, keep)
    elif isinstance(o, list):
        for v in o: gone += strip_extras(v, keep)
    return gone


def shrink(src, dst, size=2048, quality=82):
    b = open(src, "rb").read()
    magic, ver, _ = struct.unpack_from("<4sII", b, 0); assert magic == b"glTF"
    jl, jt = struct.unpack_from("<I4s", b, 12); assert jt == b"JSON"
    j = json.loads(b[20:20 + jl])
    bl, bt = struct.unpack_from("<I4s", b, 20 + jl); assert bt == b"BIN\x00"
    binc = b[28 + jl:28 + jl + bl]
    strip_extras(j)                                                      # 制作工具留下的附加字段不带上线
    views = j["bufferViews"]
    new = {}                                                             # bufferView 下标 -> 新内容（只换图片的）
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(j.get("images", [])):
            v = views[im["bufferView"]]; o = v.get("byteOffset", 0)
            fi, fo = os.path.join(tmp, f"{i}.img"), os.path.join(tmp, f"{i}.webp")
            open(fi, "wb").write(binc[o:o + v["byteLength"]])
            subprocess.run(["magick", fi, "-resize", f"{size}x{size}>", "-quality", str(quality), fo], check=True)
            new[im["bufferView"]] = open(fo, "rb").read(); im["mimeType"] = "image/webp"
    out = bytearray()                                                    # 按原顺序重排二进制块，每段 4 字节对齐
    for k, v in enumerate(views):
        data = new.get(k)
        if data is None: o = v.get("byteOffset", 0); data = binc[o:o + v["byteLength"]]
        out += b"\x00" * (-len(out) % 4); v["byteOffset"] = len(out); v["byteLength"] = len(data); out += data
    out += b"\x00" * (-len(out) % 4)
    j["buffers"][0]["byteLength"] = len(out)
    for t in j.get("textures", []):                                      # 贴图都改为通过 EXT_texture_webp 引用
        if "source" in t: t.setdefault("extensions", {})["EXT_texture_webp"] = {"source": t["source"]}
    for key in ("extensionsUsed", "extensionsRequired"):
        j[key] = sorted(set(j.get(key, [])) | {"EXT_texture_webp"})
    js = json.dumps(j, ensure_ascii=False, separators=(",", ":")).encode("utf-8"); js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", ver, total)); f.write(struct.pack("<I4s", len(js), b"JSON")); f.write(js)
        f.write(struct.pack("<I4s", len(out), b"BIN\x00")); f.write(out)
    return len(b), total


if __name__ == "__main__":
    a = sys.argv[1:]
    n0, n1 = shrink(a[0], a[1], *(int(x) for x in a[2:4]))
    print(f"{os.path.basename(a[0])}: {n0 / 1e6:.2f} MB -> {n1 / 1e6:.2f} MB")
