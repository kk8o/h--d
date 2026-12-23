"""去掉 VRM 里制作工具留下的附加字段（glTF 的 extras：本机路径、工程标记等），只留网格的表情名。原地改写，只动 JSON 块，二进制块逐字节不变。

用法: python deploy/clean_vrm.py <文件.vrm> [更多文件...]
放进 characters/ 之前跑一遍；网站用的瘦身版在 shrink_vrm.py 里也会去掉。
"""
import json, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from shrink_vrm import strip_extras


def clean(path):
    b = open(path, "rb").read()
    magic, ver, _ = struct.unpack_from("<4sII", b, 0); assert magic == b"glTF"
    jl, jt = struct.unpack_from("<I4s", b, 12); assert jt == b"JSON"
    j = json.loads(b[20:20 + jl]); rest = b[20 + jl:]
    gone = strip_extras(j)
    if not gone: return []
    js = json.dumps(j, ensure_ascii=False, separators=(",", ":")).encode("utf-8"); js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", ver, 12 + 8 + len(js) + len(rest))); f.write(struct.pack("<I4s", len(js), b"JSON")); f.write(js); f.write(rest)
    return gone


if __name__ == "__main__":
    for p in sys.argv[1:]:
        g = clean(p); print(f"{os.path.basename(p)}: " + (f"去掉 {len(g)} 项（{', '.join(sorted(set(g)))}）" if g else "没有要去掉的"))
