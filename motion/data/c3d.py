"""最小的 C3D 读取器：只读标记点的三维位置和名字（Intel 字节序，浮点或整数存储）。"""
import struct
import numpy as np


def read_c3d(path):
    """返回 (labels, xyz[T, N, 3]（文件里的单位，缺失的点为 nan）, 帧率, 单位字符串)。"""
    b = open(path, "rb").read()
    pblock, key = b[0], b[1]
    if key != 0x50: raise ValueError("不是 C3D 文件")
    p0 = (pblock - 1) * 512
    if b[p0 + 3] != 84: raise ValueError("只支持 Intel 字节序")
    n_pts, n_analog, f_first, f_last = struct.unpack_from("<HHHH", b, 2); scale = struct.unpack_from("<f", b, 12)[0]
    d_block, a_per = struct.unpack_from("<HH", b, 16); rate = struct.unpack_from("<f", b, 20)[0]
    groups = {}; params = {}; i = p0 + 4
    while i < len(b):
        nlen = struct.unpack_from("<b", b, i)[0]; gid = struct.unpack_from("<b", b, i + 1)[0]
        if nlen == 0: break
        nlen = abs(nlen); name = b[i + 2:i + 2 + nlen].decode("latin1").upper(); j = i + 2 + nlen; off = struct.unpack_from("<h", b, j)[0]
        if gid < 0: groups[-gid] = name
        else:
            k = j + 2; dtype = struct.unpack_from("<b", b, k)[0]; nd = b[k + 1]; dims = list(b[k + 2:k + 2 + nd]); k += 2 + nd
            cnt = int(np.prod(dims)) if dims else 1; size = abs(dtype); raw = b[k:k + cnt * size]
            if dtype == -1: val = np.frombuffer(raw, "S1").reshape(dims[::-1]) if dims else raw
            elif dtype == 1: val = np.frombuffer(raw, "<i1")
            elif dtype == 2: val = np.frombuffer(raw, "<i2")
            else: val = np.frombuffer(raw, "<f4")
            params[(gid, name)] = val
        if off == 0: break
        i = j + off
    P = {groups.get(g, str(g)) + ":" + n: v for (g, n), v in params.items()}
    labels = []
    for key in ["POINT:LABELS"] + [f"POINT:LABELS{k}" for k in range(2, 10)]:
        if key in P and getattr(P[key], "ndim", 0) == 2: labels += [b"".join(r).decode("latin1").strip() for r in P[key]]
    units = b"".join(P["POINT:UNITS"].ravel()).decode("latin1").strip() if "POINT:UNITS" in P else ""
    if "POINT:FRAMES" in P and "TRIAL:ACTUAL_END_FIELD" not in P: pass
    T = f_last - f_first + 1
    if "POINT:FRAMES" in P: T = int(np.frombuffer(P["POINT:FRAMES"].tobytes(), "<u2")[0]) if T <= 0 else T
    start = (d_block - 1) * 512; per = n_pts * 4 + n_analog
    if scale < 0:
        T = min(T, (len(b) - start) // (per * 4)); a = np.frombuffer(b, "<f4", T * per, start).reshape(T, per)[:, :n_pts * 4].reshape(T, n_pts, 4)
        xyz = a[:, :, :3].astype(np.float64); xyz[a[:, :, 3] < 0] = np.nan
    else:
        T = min(T, (len(b) - start) // (per * 2)); a = np.frombuffer(b, "<i2", T * per, start).reshape(T, per)[:, :n_pts * 4].reshape(T, n_pts, 4)
        xyz = a[:, :, :3].astype(np.float64) * scale; xyz[a[:, :, 3] < 0] = np.nan
    return labels[:n_pts], xyz, float(rate), units
