"""把 matvec.wat（模型矩阵乘法的 WASM SIMD 版）编成二进制，base64 写进 runtime.js 的 MATVEC_WASM 那一行。

用法: python motion/viewer/wasm_embed.py        （改了 matvec.wat 才需要跑；要 node，用 npx 取 wabt 的 wat2wasm（SIMD 默认开），Apache-2.0，只在这里用）
"""
import base64, os, re, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "matvec.wasm")
    subprocess.run("npx --yes -p wabt@1.0.37 wat2wasm matvec.wat -o " + out, cwd=HERE, check=True, shell=True)
    b64 = base64.b64encode(open(out, "rb").read()).decode()
p = os.path.join(HERE, "runtime.js"); s = open(p, encoding="utf-8").read()
s, n = re.subn(r"const MATVEC_WASM = '[^']*';", f"const MATVEC_WASM = '{b64}';", s)
assert n == 1, "runtime.js 里找不到 MATVEC_WASM 那一行"
open(p, "w", encoding="utf-8", newline="\n").write(s)
print(f"runtime.js：MATVEC_WASM 已更新（{len(b64) * 3 // 4} 字节）")
