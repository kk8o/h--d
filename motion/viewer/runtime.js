// 浏览器端运行时：加载权重，按"方向 + 速度 + 体态 + 步频"指令逐帧生成姿态。
// 与 model/generate.py 的逻辑一一对应；浏览器和 node 都能用（node 用于和 Python 结果核对）。
(function (root) {
  'use strict';

  function matvec(W, rows, cols, x, out) {          // out = W x，W 按行存
    for (let i = 0, k = 0; i < rows; i++) {
      let s = 0;
      for (let j = 0; j < cols; j++, k++) s += W[k] * x[j];
      out[i] = s;
    }
    return out;
  }
  const sigmoid = v => 1 / (1 + Math.exp(-v));
  const elu = v => (v > 0 ? v : Math.exp(v) - 1);
  const toLocal = (x, z, yaw) => { const c = Math.cos(yaw), s = Math.sin(yaw); return [x * c - z * s, x * s + z * c]; };
  const toWorld = (x, z, yaw) => { const c = Math.cos(yaw), s = Math.sin(yaw); return [x * c + z * s, -x * s + z * c]; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  function interp(x, pts) {
    if (x <= pts[0][0]) return pts[0][1];
    for (let i = 1; i < pts.length; i++) if (x <= pts[i][0]) {
      const a = pts[i - 1], b = pts[i]; return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]);
    }
    return pts[pts.length - 1][1];
  }

  // ---- 矩阵乘法的 WASM SIMD 版：权重保持 8 位整数，输入量化成 16 位，整数累加（i32x4.dot_i16x8_s）----
  // 电脑上网络一步从约 9 毫秒降到约 0.5 毫秒。源码 viewer/matvec.wat，改了用 viewer/wasm_embed.py 重新生成下面这行。
  // 和纯 JS 版每步输出差约千分之三（标准化后），闭环 900 帧关节最多差约 1 厘米。
  // 不支持 SIMD、出错或模型不是 8 位权重时用纯 JS；MotionRT.WASM = false 强制纯 JS（和 Python 逐帧核对时用）。
  const MATVEC_WASM = 'AGFzbQEAAAABEAJgAXsBf2AHf39/f39/fQADAwIAAQUDAQABBw0CA21lbQIAA212cQABCrkDAhkAIAD9GwAgAP0bAWogAP0bAiAA/RsDamoLnAMCBH8FewJAA0AgB0ECaiABSw0B/QwAAAAAAAAAAAAAAAAAAAAAIQv9DAAAAAAAAAAAAAAAAAAAAAAhDEEAIQggAyEJIAAgAmohCgNAIAn9AAQAIQ0gCf0ABBAhDiAA/QAEACEPIAsgD/2HASAN/boB/a4BIQsgCyAP/YgBIA79ugH9rgEhCyAK/QAEACEPIAwgD/2HASAN/boB/a4BIQwgDCAP/YgBIA79ugH9rgEhDCAAQRBqIQAgCkEQaiEKIAlBIGohCSAIQRBqIgggAkkNAAsgBCALEACyIAUqAgCUIAaUOAIAIAQgDBAAsiAFKgIElCAGlDgCBCAKIQAgBEEIaiEEIAVBCGohBSAHQQJqIQcMAAsLIAcgAUkEQP0MAAAAAAAAAAAAAAAAAAAAACELQQAhCCADIQkDQCAA/QAEACEPIAsgD/2HASAJ/QAEAP26Af2uASELIAsgD/2IASAJ/QAEEP26Af2uASELIABBEGohACAJQSBqIQkgCEEQaiIIIAJJDQALIAQgCxAAsiAFKgIAlCAGlDgCAAsL';
  const XQ = 16383;                     // 输入量化到 ±16383：127 × 16383 × 528 列 < 2^31，累加不会溢出
  const b64bytes = s => typeof atob === 'function' ? Uint8Array.from(atob(s), c => c.charCodeAt(0)) : Uint8Array.from(Buffer.from(s, 'base64'));

  class Net {
    constructor(meta, buf) {
      this.H = meta.hidden; this.din = meta.d_in; this.dout = meta.d_out;
      const T = meta.tensors, size = k => T[k].shape.reduce((a, b) => a * b, 1), H = this.H;
      const f32 = (off, n) => new Float32Array(buf.slice(off, off + n * 4));
      const MATS = { encW: 'enc.0.weight', d0W: 'dec.0.weight', d2W: 'dec.2.weight' };
      [0, 1].forEach(l => { MATS['wi' + l] = `gru.weight_ih_l${l}`; MATS['wh' + l] = `gru.weight_hh_l${l}`; });
      let get, M = null;
      if (meta.bits === 8) {            // 8 位权重：int8 × 每行比例；offset 以字节计
        get = k => {
          const t = T[k], n = size(k); if (!t.q) return f32(t.offset, n);
          const q = new Int8Array(buf, t.offset, n), rows = t.shape[0], cols = t.shape[1], sc = f32(t.scale, rows), w = new Float32Array(n);
          for (let r = 0; r < rows; r++) for (let c = 0, o = r * cols; c < cols; c++) w[o + c] = q[o + c] * sc[r];      // 纯 JS 版：加载时还原成 float32
          return w;
        };
        if (api.WASM !== false && MATVEC_WASM && typeof WebAssembly === 'object') try { M = this.wasm(meta, buf, MATS); } catch (e) { M = null; }
      } else { const all = new Float32Array(buf); get = k => all.subarray(T[k].offset, T[k].offset + size(k)); }
      this.kind = M ? 'wasm' : 'js';
      if (M) this.mats = M;
      else {
        this.mats = {}; for (const [n, k] of Object.entries(MATS)) this.mats[n] = { W: get(k), rows: T[k].shape[0], cols: T[k].shape[1] };
        this.e = new Float32Array(H); this.gi = new Float32Array(3 * H); this.gh = new Float32Array(3 * H);
        this.d1 = new Float32Array(H); this.y = new Float32Array(this.dout);
      }
      this.encB = get('enc.0.bias'); this.d0B = get('dec.0.bias'); this.d2B = get('dec.2.bias');
      this.gru = [0, 1].map(l => ({ wi: this.mats['wi' + l], wh: this.mats['wh' + l], bi: get(`gru.bias_ih_l${l}`), bh: get(`gru.bias_hh_l${l}`) }));
      this.h = [new Float32Array(H), new Float32Array(H)];
      this.dx = new Float32Array(H + 2);
    }
    // WASM 版的内存：每个矩阵 int8[rows·cp]（每行补零到 16 的倍数）+ 行比例 float32[rows]，然后输入缓冲 int16、各层输出 float32
    wasm(meta, buf, MATS) {
      const T = meta.tensors, H = this.H;
      let p = 16; const A = n => { const o = p; p += (n + 15) & ~15; return o; };
      const M = {};
      for (const [n, k] of Object.entries(MATS)) {
        if (!T[k].q) throw new Error('不是 8 位权重');
        const [rows, cols] = T[k].shape, cp = (cols + 15) & ~15; M[n] = { k, rows, cols, cp, w: A(rows * cp), sc: A(rows * 4) };
      }
      const maxCp = Math.max(...Object.values(M).map(m => m.cp));
      const xo = A(maxCp * 2), eo = A(H * 4), gio = A(3 * H * 4), gho = A(3 * H * 4), d1o = A(H * 4), yo = A(this.dout * 4);
      const inst = new WebAssembly.Instance(new WebAssembly.Module(b64bytes(MATVEC_WASM)), {});
      const mem = inst.exports.mem, need = Math.ceil(p / 65536) - mem.buffer.byteLength / 65536;
      if (need > 0) mem.grow(need);
      const MB = mem.buffer, I8 = new Int8Array(MB), F32 = new Float32Array(MB);
      for (const m of Object.values(M)) {
        const t = T[m.k], q = new Int8Array(buf, t.offset, m.rows * m.cols);
        for (let r = 0; r < m.rows; r++) I8.set(q.subarray(r * m.cols, (r + 1) * m.cols), m.w + r * m.cp);
        F32.set(new Float32Array(buf.slice(t.scale, t.scale + m.rows * 4)), m.sc / 4);
      }
      this.mvq = inst.exports.mvq; this.xo = xo; this.x16 = new Int16Array(MB, xo, maxCp);
      this.e = new Float32Array(MB, eo, H); this.gi = new Float32Array(MB, gio, 3 * H); this.gh = new Float32Array(MB, gho, 3 * H);      // 各层输出直接是 WASM 内存
      this.d1 = new Float32Array(MB, d1o, H); this.y = new Float32Array(MB, yo, this.dout);
      return M;
    }
    mv(m, x, out) {                     // out = m · x
      if (this.kind === 'js') return matvec(m.W, m.rows, m.cols, x, out);
      let a = 0; for (let i = 0; i < m.cols; i++) { const v = Math.abs(x[i]); if (v > a) a = v; }
      const xs = a > 0 ? a / XQ : 1, k = 1 / xs, x16 = this.x16;
      for (let i = 0; i < m.cols; i++) x16[i] = Math.round(x[i] * k);
      x16.fill(0, m.cols, m.cp);
      this.mvq(m.w, m.rows, m.cp, this.xo, out.byteOffset, m.sc, xs);
      return out;
    }
    reset() { this.h.forEach(h => h.fill(0)); }
    step(x) {
      const H = this.H, M = this.mats;
      this.mv(M.encW, x, this.e);
      for (let i = 0; i < H; i++) this.e[i] = elu(this.e[i] + this.encB[i]);
      let inp = this.e;
      for (let l = 0; l < 2; l++) {
        const g = this.gru[l], h = this.h[l];
        this.mv(g.wi, inp, this.gi); this.mv(g.wh, h, this.gh);
        for (let i = 0; i < H; i++) {
          const r = sigmoid(this.gi[i] + g.bi[i] + this.gh[i] + g.bh[i]);
          const z = sigmoid(this.gi[H + i] + g.bi[H + i] + this.gh[H + i] + g.bh[H + i]);
          const n = Math.tanh(this.gi[2 * H + i] + g.bi[2 * H + i] + r * (this.gh[2 * H + i] + g.bh[2 * H + i]));
          h[i] = (1 - z) * n + z * h[i];
        }
        inp = h;
      }
      this.dx.set(inp); this.dx[H] = x[this.din - 2]; this.dx[H + 1] = x[this.din - 1];   // 步伐周期在输出层再接入一次
      this.mv(M.d0W, this.dx, this.d1);
      for (let i = 0; i < H; i++) this.d1[i] = elu(this.d1[i] + this.d0B[i]);
      this.mv(M.d2W, this.d1, this.y);
      for (let i = 0; i < this.dout; i++) this.y[i] += this.d2B[i];
      return this.y;
    }
  }

  // 钉脚（实时版）：模型说脚着地时把脚钉住，脚够不到地面时把身体放低一点，再重新摆腿。与 model/footlock.py 同一思路，但只用过去的信息。
  const LEGS = [[1, 2, 3, 4, 0, 1], [5, 6, 7, 8, 2, 3]];
  const ANK_H = 0.061, TOE_H = 0.0175, STAND_KNEE = 10, STAND_RISE = 0.07, STAND_TILT = 0.025;
  class FootLock {
    constructor() { this.reset(); }
    reset() { this.kneeSteady = this.kneeSteady == null ? 0 : this.kneeSteady; this.legs = LEGS.map(() => ({ off: [0, 0, 0], pin: null, mode: 0, cnt: [0, 0], flat: 0, lift: 0 })); this.drop = 0; this.rise = 0; this.fw = null; this.fwBad = 0; }
    apply(W, con) {              // W: Float64Array(66) 世界坐标，原地修改
      const P = j => [W[j * 3], W[j * 3 + 1], W[j * 3 + 2]];
      const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
      const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = a => Math.hypot(a[0], a[1], a[2]);
      const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const norm = a => mul(a, 1 / (len(a) + 1e-9));
      const side = sub(P(5), P(1)); let fw = norm([-side[2], 0, side[0]]);
      // 身体朝前：髋连线的垂线，正负号原来只看「脚尖在脚踝前面」。跑着跳收腿时脚尖可能翻到脚踝后面，朝前就翻到身后一帧，
      // 膝盖跟着往后折（大腿平着朝后，一步甩出约 0.7 米）。骨盆一帧转不了 180 度：有上一帧就跟上一帧同向，
      // 脚尖连续 5 帧明确（≥ 3 厘米）反着才认（防止起点认错后一直错）
      const tq = sub(mul(add(P(4), P(8)), 0.5), mul(add(P(3), P(7)), 0.5)), tf = dot(tq, fw);
      if (!this.fw) { if (tf < 0) fw = mul(fw, -1); }
      else {
        if (dot(fw, this.fw) < 0) fw = mul(fw, -1);
        this.fwBad = dot(tq, fw) < -0.03 ? this.fwBad + 1 : 0;
        if (this.fwBad >= 5) { fw = mul(fw, -1); this.fwBad = 0; }
      }
      this.fw = fw;
      const targets = []; let need = 0;
      LEGS.forEach(([hip, knee, ank, toe, ca, ct], li) => {
        const S = this.legs[li];
        S.cnt[0] = con[ca] > 0.5 ? S.cnt[0] + 1 : 0; S.cnt[1] = con[ct] > 0.5 ? S.cnt[1] + 1 : 0;
        let want = S.cnt[1] >= 2 ? 1 : (S.cnt[0] >= 2 ? 2 : 0);          // 连续两帧才算着地，滤掉抖动
        // 站着不动（this.still）且脚跟、脚尖都着地：钉脚踝而不钉脚尖。模型站着时脚尖略低于地面（约 -3 厘米），
        // 钉脚尖会把脚尖抬到地面高度，整只脚连脚踝一起抬高约 5 厘米，髋不动，膝盖就弯下去了
        if (this.still && want === 1 && S.cnt[0] >= 2) want = 2;
        const j = want === 1 ? toe : ank;
        if (want === 0) { S.off = mul(S.off, 0.75); S.pin = null; }
        else {
          if (want !== S.mode || !S.pin) S.pin = add(P(j), S.off);
          else S.pin[1] += ((want === 1 ? TOE_H : ANK_H) - S.pin[1]) * 0.3;
          S.off = sub(S.pin, P(j));
          const L = len(sub(P(knee), P(hip))) + len(sub(P(ank), P(knee))), R = L * 0.985;
          const d = sub(P(hip), add(P(ank), S.off)), r2 = d[0] * d[0] + d[2] * d[2];
          if (r2 < R * R) need = Math.max(need, d[1] - Math.sqrt(R * R - r2));
        }
        S.mode = want; targets.push({ t: add(P(ank), S.off), stance: want !== 0 });
      });
      need = clamp(need, 0, 0.03);
      this.drop += (need - this.drop) * (need > this.drop ? 0.25 : 0.06);     // 放低得快，回升得慢
      // 站定（this.still）且两脚都钉着：身体整体抬高一点，让膝盖伸到约 STAND_KNEE 度（最多 STAND_RISE 米，哪只腿先伸到就停），
      // 模型站着本来就半蹲，钉脚按住脚以后更明显
      let up = 0;
      if (this.still && targets.every(t => t.stance)) {
        up = STAND_RISE;
        LEGS.forEach(([hip, knee, ank], li) => {
          const l1 = len(sub(P(knee), P(hip))), l2 = len(sub(P(ank), P(knee))), reach = Math.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * Math.cos(STAND_KNEE * Math.PI / 180));
          const d = sub(P(hip), targets[li].t), r2 = d[0] * d[0] + d[2] * d[2];
          up = Math.min(up, Math.sqrt(Math.max(reach * reach - r2, 0)) - d[1]);
        });
        up = Math.max(up, 0);
      }
      this.rise += (up - this.rise) * 0.04;
      for (let j = 0; j < 22; j++) W[j * 3 + 1] -= this.drop - this.rise;
      // 整体抬高到先伸直的那条腿就停了，另一只脚若在髋的正下方，那条腿还弯着（停下后常见 20–35 度）：
      // 站定时只把这一侧的髋点再抬一点（最多 STAND_TILT，骨盆略微侧倾），让它也伸到约 STAND_KNEE 度
      LEGS.forEach(([hip, knee, ank], li) => {
        const S = this.legs[li]; let want = 0;
        if (this.still && targets.every(t => t.stance)) {
          const l1 = len(sub(P(knee), P(hip))), l2 = len(sub(P(ank), P(knee))), reach = Math.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * Math.cos(STAND_KNEE * Math.PI / 180));
          const d = sub(P(hip), targets[li].t), r2 = d[0] * d[0] + d[2] * d[2];
          want = clamp(Math.sqrt(Math.max(reach * reach - r2, 0)) - d[1], 0, STAND_TILT);
        }
        S.lift += (want - S.lift) * 0.04;                                    // 在下面摆腿时加到髋点上（腿长按抬之前的算，不拉长大腿）
      });
      LEGS.forEach(([hip, knee, ank, toe], li) => {
        const tg = targets[li].t.slice(); if (!targets[li].stance) tg[1] -= this.drop - this.rise;
        const h0 = P(hip), k0 = P(knee), a0 = P(ank); let foot = sub(P(toe), a0);
        // 站定且这只脚钉着：脚慢慢放平（脚尖比脚踝低 ANK_H − TOE_H，脚尖落在地面上）。模型站着时两只脚的俯仰不一样（种子 1 左脚尖朝下约 38 度、右脚约 19 度），
        // 套上 3D 外壳后一只脚尖扎进地里、另一只翘起来
        const S = this.legs[li]; S.flat += ((this.still && targets[li].stance ? 1 : 0) - S.flat) * 0.06;
        if (S.flat > 1e-3) { const fl = len(foot), dr = Math.min(ANK_H - TOE_H, fl * 0.9), hd = norm([foot[0], 0, foot[2]]);
          const flat = [hd[0] * Math.sqrt(fl * fl - dr * dr), -dr, hd[2] * Math.sqrt(fl * fl - dr * dr)]; foot = mul(norm(add(mul(foot, 1 - S.flat), mul(flat, S.flat))), fl); }
        const l1 = len(sub(k0, h0)), l2 = len(sub(a0, k0)), L = l1 + l2, h = add(h0, [0, this.legs[li].lift, 0]);
        let d = sub(tg, h), dist = len(d), target = tg;
        // 软限制：腿伸到 c0·L 以上就慢慢收住（最多约 0.998 L），免得伸直时膝盖来回弹。站定且脚钉着时 c0 从 0.95 渐变到 0.985，
        // 不然 0.95 起的软限制会把站姿的膝盖卡在约 20 度（STAND_KNEE 到不了）
        const c0 = 0.95 + 0.035 * S.flat, cw = 0.998 - c0;
        if (dist > c0 * L) { const nd = L * (c0 + cw * Math.tanh((dist / L - c0) / cw)); target = add(h, mul(d, nd / dist)); d = sub(target, h); dist = nd; }
        dist = Math.max(dist, Math.abs(l1 - l2) + 1e-4); const dh = norm(d);
        const a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), hh = Math.sqrt(Math.max(l1 * l1 - a * a, 0));
        const d0 = norm(sub(a0, h)); let b = add(sub(k0, h), mul(fw, 0.04)); b = norm(sub(b, mul(d0, dot(b, d0))));
        if (this.kneeSteady > 0) {                                                // 膝盖朝身体正前方弯（软约束，压住膝盖左右晃）：弯曲方向向"身体前方在垂直于腿的平面上的投影"靠
          const fp = sub(fw, mul(d0, dot(fw, d0)));
          if (len(fp) > 0.3) b = norm(add(mul(b, 1 - this.kneeSteady), mul(norm(fp), this.kneeSteady)));
        }
        let ax = cross(d0, dh); const sn = len(ax), cs = dot(d0, dh);
        if (sn > 1e-6) { ax = mul(ax, 1 / sn); b = add(add(mul(b, cs), mul(cross(ax, b), sn)), mul(ax, dot(ax, b) * (1 - cs))); }
        b = norm(sub(b, mul(dh, dot(b, dh))));
        const kn = add(add(h, mul(dh, a)), mul(b, hh)), tn = add(target, foot); if (tn[1] < 0) tn[1] = 0;
        W.set(h, hip * 3); W.set(kn, knee * 3); W.set(target, ank * 3); W.set(tn, toe * 3);
      });
    }
  }

  // 路线规则（与 model/plan.py 的 Planner 一一对应）：目标一变就定一段计划，速度从当前值线性变到目标值；
  // 未来路线 = 已下达过的计划（过去）和计划里将要有的速度（未来）接成的路，做和训练时相同的平滑，再取从现在起的位移。
  const PLAN_NEW = { up_T: 1.1, up_rate: 1.5, dn_rate: 0.85, dn_T: 1.5 }, PLAN_R = 45, PLAN_EPS = 0.05;
  const PLAN_K = (() => { const k = []; let s = 0; for (let i = -PLAN_R; i <= PLAN_R; i++) { const v = Math.exp(-0.5 * (i / 15) * (i / 15)); k.push(v); s += v; } return k.map(v => v / s); })();
  class Planner {
    constructor(rule, future, fps, v0 = [0, 0]) {
      this.rule = rule; this.future = future; this.fps = fps; this.v = v0.slice(); this.i = 0; this.mode = 'v';
      this.seg = { t0: 0, a: v0.slice(), b: v0.slice(), n: 1 };
      this.past = []; for (let k = 0; k < PLAN_R; k++) this.past.push([v0[0] / fps, v0[1] / fps]);
      const n0 = Math.hypot(v0[0], v0[1]); this.dir = n0 > 1e-9 ? [v0[0] / n0, v0[1] / n0] : [0, 1];
      this.N = future[future.length - 1] + PLAN_R; this.pos = new Float64Array((PLAN_R + this.N + 1) * 2);
      this.prog = false; this.q = [0, 0];                                         // 实验 022：位置由程序定的模型才用（prog = true），与 plan.py 的 _prog 对应
    }
    // 程序位置 = 过去下达过的每帧位移（PLAN_R + 15 帧）+ 这一帧的 + 计划里以后的，接成一条路平滑后“现在”那一点。
    // org：程序位置（世界，相对起点）；adv：到下一帧程序位置走多少；pp / fp：过去、未来各点相对程序位置的位移（世界）
    progCalc(vel, i) {
      const R = PLAN_R, n0 = R + 15, fps = this.fps, L = n0 + 1 + this.N + 1, P = new Float64Array(L * 2);
      let x = 0, z = 0;
      for (let k = 0; k < n0; k++) { x += this.pastP[k][0]; z += this.pastP[k][1]; P[(k + 1) * 2] = x; P[(k + 1) * 2 + 1] = z; }
      x += this.v[0] / fps; z += this.v[1] / fps; P[(n0 + 1) * 2] = x; P[(n0 + 1) * 2 + 1] = z;
      for (let k = 1; k <= this.N; k++) { const v = vel(i + k); x += v[0] / fps; z += v[1] / fps; P[(n0 + 1 + k) * 2] = x; P[(n0 + 1 + k) * 2 + 1] = z; }
      const ox = P[n0 * 2], oz = P[n0 * 2 + 1];
      const sm = j => { let a = 0, b = 0; for (let k = -R; k <= R; k++) { a += PLAN_K[k + R] * (P[(j + k) * 2] - ox); b += PLAN_K[k + R] * (P[(j + k) * 2 + 1] - oz); } return [a, b]; };
      const c0 = sm(n0), d = j => { const c = sm(j); return [c[0] - c0[0], c[1] - c0[1]]; };
      this.org = [this.q[0] + c0[0], this.q[1] + c0[1]]; this.adv = d(n0 + 1);
      this.pp = [-15, -10, -5].map(o => d(n0 + o)); this.fp = this.future.map(k => d(n0 + k));
    }
    at(u) { const g = this.seg, f = clamp((u - g.t0) / g.n, 0, 1); return g.a.map((a, k) => a + (g.b[k] - a) * f); }
    dur(d, faster) { const r = this.rule; return Math.max(1, Math.round((faster ? Math.max(r.up_T, d / r.up_rate) : Math.min(d / r.dn_rate, r.dn_T)) * this.fps)); }
    // target: 想要的速度向量（世界）；turn = 朝着面向的方向走（只给速度大小定计划，方向立刻跟目标）。返回未来各点相对现在的位移（世界）
    step(target, turn) {
      const i = ++this.i, fps = this.fps, nt = Math.hypot(target[0], target[1]), g = this.seg, sp = Math.hypot(this.v[0], this.v[1]);
      let vel;
      if (turn) {
        if (nt > 1e-9) this.dir = [target[0] / nt, target[1] / nt];
        if (this.mode !== 's' || Math.abs(nt - g.b[0]) > PLAN_EPS || (nt < 1e-9 && g.b[0] > 1e-9)) { this.seg = { t0: i - 1, a: [sp], b: [nt], n: this.dur(Math.abs(nt - sp), nt > sp) }; this.mode = 's'; }
        const d = this.dir; vel = u => { const s = this.at(u)[0]; return [d[0] * s, d[1] * s]; };
      } else {
        const gb = this.mode === 'v' ? Math.hypot(g.b[0], g.b[1]) : 0;
        if (this.mode !== 'v' || Math.hypot(target[0] - g.b[0], target[1] - g.b[1]) > PLAN_EPS || (nt < 1e-9 && gb > 1e-9)) { this.seg = { t0: i - 1, a: this.v.slice(), b: target.slice(), n: this.dur(Math.hypot(target[0] - this.v[0], target[1] - this.v[1]), nt > sp) }; this.mode = 'v'; }
        vel = u => this.at(u);
      }
      this.v = vel(i);
      if (this.prog) {
        if (!this.pastP) { this.pastP = []; for (let k = 0; k < PLAN_R + 15; k++) this.pastP.push(this.past[0].slice()); }
        this.progCalc(vel, i); this.pastP.push([this.v[0] / fps, this.v[1] / fps]); this.pastP.shift();
        this.q = [this.q[0] + this.v[0] / fps, this.q[1] + this.v[1] / fps];
      }
      const R = PLAN_R, P = this.pos; let x = 0, z = 0; P[0] = 0; P[1] = 0;
      for (let k = 0; k < R; k++) { x += this.past[k][0]; z += this.past[k][1]; P[(k + 1) * 2] = x; P[(k + 1) * 2 + 1] = z; }
      for (let k = 1; k <= this.N; k++) { const v = vel(i + k); x += v[0] / fps; z += v[1] / fps; P[(R + k) * 2] = x; P[(R + k) * 2 + 1] = z; }
      const sm = j => { let a = 0, b = 0; for (let k = -R; k <= R; k++) { a += PLAN_K[k + R] * P[(j + k) * 2]; b += PLAN_K[k + R] * P[(j + k) * 2 + 1]; } return [a, b]; };
      const c0 = sm(R), out = this.future.map(k => { const c = sm(R + k); return [c[0] - c0[0], c[1] - c0[1]]; });
      this.past.push([this.v[0] / fps, this.v[1] / fps]); this.past.shift();
      return out;
    }
  }

  // 实验 015 的模型多一个输入"起步先迈哪只脚"，配两条运行时规则（与 model/lead.py、model/eval001.py 的 rollout 一一对应）：
  //   1. 站着等指令时按步伐周期给脚（周期在 130 到 280 度之间给右脚 −1，其余给左脚 +1）；收到指令后不改，规划速度到目标的 70% 归零
  //   2. 从站定收到跑的指令：先当成走 1.3 米/秒起步，规划速度到 0.91 米/秒再改回跑
  const LEAD_LO = 130, LEAD_HI = 280, WALK_FIRST = 1.3, V_STOP = 0.15;

  // 实验 020 的模型多四个输入"跳"（预备进度、腾空进度、落地恢复进度、腾空时长），与 model/features.py 的 jump_cols / jump_path、model/eval001.py 的 rollout 一一对应。
  // 三种做法：'model' 模型全包；'engine' 腾空时骨盆高度按抛物线走；'canned' 直接播一段真人的跳（与 model/eval020.py 的 canned 对应），头尾各 6 帧过渡。
  const JUMP_REC = 15, JUMP_TAIL = 45, GRAV = 9.81, BLEND = 6;
  // 实验 029：跑动中起跳。按键时按步伐周期安排离地帧（与 model/eval001.py 的 rollout 中 RUN 一段对应），离地前 RUN_PREP 帧开始给跳的四列；位置照常由计划定
  const RUN_PREP = 12;
  // 起跳时机由程序优化（jumpTiming = 'cad'，默认）：按键时找最早的离地帧，使步伐周期在那一帧正好走到离地相位，所需步频在当前的 CAD_LO–CAD_HI 倍之内；
  // 之后每帧按"剩下的相位 ÷ 剩下的帧数"调步频（垫步）。'step' = 原做法（不调步频，等到合适的那一步，与 Python 的 rollout 相同）
  const CAD_LO = 0.85, CAD_HI = 1.2;
  // 站立由程序接管（idleTake，默认开；模型带 meta.rest 才生效）：站定 IDLE_WAIT 帧后，喂回模型的姿态每帧向标准站姿靠一点（软限制），
  // 画面上另加呼吸和重心的轻微晃动（只加在画面上，不喂回模型）；一有移动指令或要跳就立即停止
  // 起跳和落地软缓冲（landSoft，默认开）：跳的前后几帧，上身和手臂（脊柱以上）相对骨盆的位置做一次低通（只在画面上），把冲击分散开；腿和脚不动
  const SOFT_K = 0.45, SOFT_J0 = 9, SOFT_PRE = 4, SOFT_POST = 10, SOFT_FADE = 5;
  // 跑速避开模型不会的那一段（speedGap，来自 meta.speed_gap = [低, 高]）：稳定的目标速度落在这一段里时，改成离它最近的一端
  const KNEE_STEADY = 0.6;                                                    // 钉脚时膝盖朝脚尖方向弯的软约束强度（0 = 原做法）
  const IDLE_WAIT = 15, IDLE_RAMP = 45, IDLE_PULL = 0.08;
  const BREATH = [[9, .5], [10, 1], [11, 1], [12, 1], [13, 1], [14, 1], [15, 1], [16, 1], [17, 1], [18, 1], [19, 1], [20, 1], [21, 1]];
  const SWAY = [[0, .6], [1, .5], [5, .5], [2, .25], [6, .25], [9, .8], [10, 1], [11, 1], [12, 1], [13, 1], [14, 1], [15, 1], [16, 1], [17, 1], [18, 1], [19, 1], [20, 1], [21, 1]];
  // 质心（只用来做"质心按抛物线"）：22 个关节连成 16 段，每段质量放在两端点的中点，比例取自 de Leva (1996)
  const SEGS = [[0, 9, .142], [9, 11, .155], [11, 12, .16], [12, 13, .069],
    [1, 2, .1416], [2, 3, .0433], [3, 4, .0137], [14, 15, .0271], [15, 16, .0162], [16, 17, .0061],
    [5, 6, .1416], [6, 7, .0433], [7, 8, .0137], [18, 19, .0271], [19, 20, .0162], [20, 21, .0061]];
  const SEGW = (() => { const t = SEGS.reduce((u, q) => u + q[2], 0); return SEGS.map(q => q[2] / t); })();
  const comY = (P, off = 0) => SEGS.reduce((u, q, k) => u + SEGW[k] * (P[off + q[0] * 3 + 1] + P[off + q[1] * 3 + 1]) / 2, 0);      // off = NJ*3 时算的是质心的竖直速度
  const pyRound = v => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };      // 与 Python 的 round 相同（.5 取偶）

  class Motion {
    constructor(meta, buf) {
      this.m = meta; this.net = new Net(meta, buf); this.lock = new FootLock();
      this.NF = meta.future.length; this.tau = meta.future.map(f => f / meta.fps);
      this.wPos = meta.future.map((_, i) => Math.pow((i + 1) / this.NF, 0.8)); this.wDir = meta.future.map((_, i) => Math.pow((i + 1) / this.NF, 0.5));
      this.x = new Float32Array(meta.d_in); this.W = new Float64Array(meta.n_j * 3); this.con = new Float64Array(4);
      this.reset();
    }
    reset(speed = 0) {
      const I = this.m.init;
      this.net.reset(); this.lock.reset();
      this.pose = Float64Array.from(I.pose); this.phase = I.phase;
      this.hist = I.hist.map(h => h.slice());
      const last = this.hist[this.hist.length - 1];
      this.root = [last[0], last[1]]; this.yaw = last[2]; this.yaw0 = this.yaw;
      this.sp = speed; this.planner = null; this.fut = null; this.gait = 0; this.cad = 0; this.speed = 0; this.vel = [0, 0]; this.dc = 0;
      this.i = 0; this.base = null; this.jpost = null; this.jmp = null; this.jreq = null; this.can = null; this.shift = [0, 0]; this.jstate = '';
      this.lead = { foot: 1, on: speed <= 1e-6, val: 0 }; this.wf = true; this.dph = []; this.idleK = 0; this.idleW = 0; this.idleT = 0; this.soft = null; if (this.body) this.body.reset();        // 只有带"先迈脚"输入的模型（meta.lead）用；this.rules = false 关掉两条规则（固定给左脚、不先走）
    }
    // dc 方向类：0 向前、1 后退、2 侧向。没有这个方向的曲线（旧模型，或数据太少）就退回向前的曲线
    cadOf(v, g, dc = 0) {
      const d = this.m.cad_curve_dir, c = d && d[g][dc].length >= 2 ? d[g][dc] : this.m.cad_curve[g];
      return interp(v, c) * (g && !dc ? 0.9 : 1);                                 // 向前跑的默认步频下调一成，见 generate.py
    }
    // 站着的时候请求跳一次。o: {air 'model'|'engine'|'canned', tf 腾空秒, tp 预备秒, d 水平总位移米, clip 真人片段（canned 用：{frames: [[66 个数]...]}）}。
    // 从下一帧开始；跳完之前（落地后 2 秒内）不接受移动指令，也不能再跳。返回是否接受。
    // 跑动中起跳（实验 029 的模型）：o = {run: true, tf 腾空秒(可选), air 'model'|'com', minSp 最低速度(默认 2.2；更低是试验：训练里几乎没有走着跳)}，按键后要等到合适的那一步才离地
    jump(o) {
      if (o.run) { if (this.jmp || this.can || this.jreq || !(this.m.jump_stats && this.m.jump_stats.run) || this.sp < (o.minSp != null ? o.minSp : 2.2)) return false; this.jreq = o; return true; }      // 训练数据里起跳前都在跑（约 3 米/秒）
      if (this.jmp || this.can || this.jreq || this.sp > 1e-6) return false;
      if (o.air === 'canned') { if (!o.clip) return false; } else if (!this.m.jump) return false;
      this.jreq = o; return true;
    }
    jumpS(u) {                                                                    // 平滑后的路线在第 u 帧走完的比例（0 到 1）
      const J = this.jmp, K = this.jk, R = (K.length - 1) / 2, n = Math.max(J.b - J.a, 1); let f = 0;
      for (let k = -R; k <= R; k++) f += K[k + R] * clamp((u + k - J.a) / n, 0, 1);
      return f;
    }
    jumpPath(u) { const f = this.jumpS(u), J = this.jmp; return [J.D[0] * f, J.D[1] * f]; }      // 平滑后的路线在第 u 帧的位置（世界，相对起跳点）
    // 实验 024（位置由程序定 + 跳）：第 u 帧的程序位置（世界，相对按键那一刻的程序位置），与 model/features.py 的 jump_ref 对应：按键前是 0，之后按比例拉到正好走完 D
    jumpRef(u) { const J = this.jmp; if (u < J.o) return [J.st[0], J.st[1]]; const r = (this.jumpS(u) - J.s0) / (1 - J.s0); return [J.st[0] + J.D[0] * r, J.st[1] + J.D[1] * r]; }
    // cmd: {speed 米/秒, heading 世界朝向(弧度), lean 度, swing 厘米, cadScale 步频倍数, cadence 直接指定步频(可选), footlock,
    //       move 移动方向(世界, 弧度；可选，不给就是朝 heading 走), gait 指定步态 0 走 1 跑(可选，不给就按速度 2.2 米/秒分)}
    step(cmd) {
      const m = this.m, fps = m.fps, DP = m.d_pose, DT = m.d_traj, NJ = m.n_j, NF = this.NF;
      const yaw = this.yaw, x = this.x, fi = this.i++;                            // fi：这一步的帧号（与 Python 的 i 相同）
      if (this.jreq) {
        const o = this.jreq, js = m.jump_stats || {}; this.jreq = null;
        if (o.run) {                                                                // 步伐周期（模 π）走到训练数据离地时的中位值的那一刻，且离现在至少 RUN_PREP 帧；步频用最近 8 帧的平均
          const rs = js.run, d8 = this.dph.slice(-8), rate = Math.max(d8.length ? d8.reduce((u, v) => u + v, 0) / d8.length : 0.1, 1e-3);
          const dl = (((rs.phase - this.phase) % Math.PI) + Math.PI) % Math.PI; let a = null, ph = null;
          if (this.jumpTiming !== 'step') for (let D = RUN_PREP; D <= 45 && a == null; D++) for (let k = 0; k < 4; k++) { const r = (dl + k * Math.PI) / D / rate; if (r >= CAD_LO && r <= CAD_HI) { a = fi + D; ph = this.phase + dl + k * Math.PI; break; } }
          if (a == null) { let fr = dl / rate; while (fr < RUN_PREP) fr += Math.PI / rate; a = fi + pyRound(fr); } this.jmp = { run: true, o: a - RUN_PREP, a, b: a + pyRound((o.tf || rs.tf) * fps), th: cmd.heading, air: o.air || 'model', ya: null, ph, press: fi };
        } else if (o.air === 'canned') this.can = { seg: o.clip.frames, k: 0, th: cmd.heading };
        else {
          const a = fi + Math.round((o.tp || js.tp) * fps), b = a + Math.round((o.tf || js.tf) * fps), d = o.d || 0;
          this.jmp = { o: fi, a, b, D: [Math.sin(cmd.heading) * d, Math.cos(cmd.heading) * d], air: o.air, th: cmd.heading, ya: null };
          if (!this.jk) { const sg = m.ctrl_sigma || 6, R = Math.floor(sg * 3), K = []; let t = 0; for (let k = -R; k <= R; k++) { const v = Math.exp(-0.5 * (k / sg) * (k / sg)); K.push(v); t += v; } this.jk = K.map(v => v / t); }
          this.jmp.s0 = this.jumpS(fi); this.jmp.st = null;
        }
      }
      const J = this.jmp, busy = (J && !J.run ? J : null) || this.can, jin = !!J && fi >= J.o && fi <= J.b + JUMP_REC;
      const th = busy ? busy.th : cmd.heading;
      if (busy) cmd = Object.assign({}, cmd, { speed: 0, heading: th, move: cmd.move == null ? null : th });      // 跳的时候不接受移动指令
      let dv, dc = 0;
      let want = cmd.speed, wfa = false;
      const G = this.speedGap !== false && m.speed_gap;
      if (G && want > G[0] && want < G[1]) want = want - G[0] < G[1] - want ? G[0] : G[1];                                          // want：这一帧实际下达的速度（规则 2 会把"跑"暂时换成走）
      if (m.lead && this.rules !== false) {
        if (want <= 1e-6 && this.sp < V_STOP) this.wf = true;
        if (this.wf && (cmd.gait != null ? cmd.gait === 1 : want > 2.2) && want > WALK_FIRST) {
          if (this.sp >= 0.7 * WALK_FIRST) this.wf = false; else { want = WALK_FIRST; wfa = true; }
        }
      }
      let fw = null;                                                              // 新路线规则给出的未来位移（世界）；没有就按当前速度匀速外推
      if (this.plan) {                                                            // this.plan = MotionRT.PLAN_NEW 打开新路线规则；默认是原来的规则
        if (!this.planner) { this.planner = new Planner(this.plan, m.future, fps, this.vel); this.planner.prog = !!m.prog; }
        const P = this.planner, md = cmd.move == null ? th : cmd.move;
        fw = P.step([Math.sin(md) * want, Math.cos(md) * want], cmd.move == null);
        this.vel = P.v.slice(); this.sp = Math.hypot(P.v[0], P.v[1]);
        if (cmd.move == null) dv = [Math.sin(th), Math.cos(th)];
        else {
          dv = this.sp > 1e-6 ? [P.v[0] / this.sp, P.v[1] / this.sp] : [Math.sin(cmd.move), Math.cos(cmd.move)];
          const fwd = dv[0] * Math.sin(th) + dv[1] * Math.cos(th); dc = fwd > 0.7071 ? 0 : (fwd < -0.7071 ? 1 : 2);
        }
      } else if (cmd.move == null) {
        this.sp += clamp(want - this.sp, -4.0 / fps, 1.5 / fps);             // 速度不能瞬间跳变
        dv = [Math.sin(th), Math.cos(th)]; this.vel = [dv[0] * this.sp, dv[1] * this.sp];
      } else {                                                                    // 移动方向与朝向分开：速度按向量渐变，换方向时先减速再加速
        const tx = Math.sin(cmd.move) * want, tz = Math.cos(cmd.move) * want, v = this.vel;
        const ex = tx - v[0], ez = tz - v[1], e = Math.hypot(ex, ez), lim = (want < this.sp ? 4.0 : 1.5) / fps, s = e > lim ? lim / e : 1;
        v[0] += ex * s; v[1] += ez * s; this.sp = Math.hypot(v[0], v[1]);
        dv = this.sp > 1e-6 ? [v[0] / this.sp, v[1] / this.sp] : [Math.sin(cmd.move), Math.cos(cmd.move)];
        const fwd = dv[0] * Math.sin(th) + dv[1] * Math.cos(th);                  // 移动方向在"指令朝向"上的分量
        dc = fwd > 0.7071 ? 0 : (fwd < -0.7071 ? 1 : 2);
      }
      const sp = this.sp;
      let pg = null;                                                              // 实验 022：位置由程序定。计划一变程序位置会跳：参照点每帧只靠近剩下差距的 1/glideN（1 = 一次改完，实验 022 的原做法），身体在世界里不动、改姿态偏移
      if (m.prog) {
        if (!fw) throw new Error('位置由程序定的模型要用新路线规则');
        const P = this.planner; if (!this.base) this.base = [this.root[0] - P.org[0], this.root[1] - P.org[1]];
        let tg = [this.base[0] + P.org[0], this.base[1] + P.org[1]], ppW = P.pp, fpW = P.fp, adv = P.adv;
        if (J && !J.run) {                                                        // 实验 024：跳的时候程序位置按 jumpRef 走（从按键那一刻的程序位置起），计划在这段时间里不用
          if (!J.st) J.st = tg;
          const g0 = this.jumpRef(fi), g1 = this.jumpRef(fi + 1); tg = g0; adv = [g1[0] - g0[0], g1[1] - g0[1]];
          ppW = m.past.map(o => { const g = this.jumpRef(fi + o); return [g[0] - g0[0], g[1] - g0[1]]; });
          fpW = m.future.map(o => { const g = this.jumpRef(fi + o); return [g[0] - g0[0], g[1] - g0[1]]; });
        } else if (this.jpost) { this.base = [this.jpost[0] - P.org[0], this.jpost[1] - P.org[1]]; tg = this.jpost; this.jpost = null; }      // 跳完：计划接着从落点算
        const N = this.glideN || 1;
        const ref = N === 1 ? tg : [tg[0] + (this.root[0] - tg[0]) * (1 - 1 / N), tg[1] + (this.root[1] - tg[1]) * (1 - 1 / N)];
        const sh = toLocal(this.root[0] - ref[0], this.root[1] - ref[1], yaw);
        for (let j = 0; j < NJ; j++) { this.pose[j * 3] += sh[0]; this.pose[j * 3 + 2] += sh[1]; }
        this.root = ref; const hl = this.hist[this.hist.length - 1]; hl[0] = ref[0]; hl[1] = ref[1];
        const dd = N === 1 ? [0, 0] : toLocal(ref[0] - tg[0], ref[1] - tg[1], yaw);
        pg = { pp: ppW.map(v => { const p = toLocal(v[0], v[1], yaw); return [p[0] - dd[0], p[1] - dd[1]]; }), fp: fpW.map(v => { const p = toLocal(v[0], v[1], yaw); return [p[0] - dd[0], p[1] - dd[1]]; }), adv };
      }
      const past = m.past.map(o => { const h = this.hist[this.hist.length + o - 1]; const p = pg ? pg.pp[m.past.indexOf(o)] : toLocal(h[0] - this.root[0], h[1] - this.root[1], yaw); return [p[0], p[1], Math.sin(h[2] - yaw), Math.cos(h[2] - yaw)]; });
      const fut = this.tau.map((tau, i) => {
        let p = pg ? pg.fp[i] : fw ? toLocal(fw[i][0], fw[i][1], yaw) : toLocal(dv[0] * sp * tau, dv[1] * sp * tau, yaw), d = [Math.sin(th - yaw), Math.cos(th - yaw)];
        if (J && !J.run && !pg) { const a = this.jumpPath(fi + m.future[i]), b = this.jumpPath(fi); p = toLocal(a[0] - b[0], a[1] - b[1], yaw); }      // 跳的路线：腾空前不动，腾空期间匀速移动
        if (this.fut) {                                                           // 与模型上一步的预测混合：越远的点越听指令
          const f = this.fut[i];
          p = [f[0] + (p[0] - f[0]) * this.wPos[i], f[1] + (p[1] - f[1]) * this.wPos[i]];
          d = [f[2] + (d[0] - f[2]) * this.wDir[i], f[3] + (d[1] - f[3]) * this.wDir[i]];
          const n = Math.hypot(d[0], d[1]) + 1e-8; d = [d[0] / n, d[1] / n];
        }
        return [p[0], p[1], d[0], d[1]];
      });
      let k = 0;
      for (const q of past.concat(fut)) for (const v of q) x[k++] = v;
      for (let i = 0; i < DP; i++) x[k++] = this.pose[i];
      const gait = cmd.gait != null ? (sp > 1e-6 ? (wfa ? 0 : cmd.gait) : 0) : (sp > 2.2 ? 1 : 0);
      let cad = cmd.cadence != null ? cmd.cadence : this.cadOf(sp, gait, dc) * (cmd.cadScale || 1);
      if (J && J.run && J.ph != null && fi < J.a && this.dph.length) {             // 垫步：把剩下的相位在剩下的帧数里走完
        const rate = this.dph.reduce((u, v) => u + v, 0) / this.dph.length, need = (J.ph - this.phase) / (J.a - fi);
        cad *= clamp(need / Math.max(rate, 1e-3), 0.8, 1.25);
      }
      x[k++] = gait;
      x[k++] = ((cmd.lean != null ? cmd.lean : 2.0) - m.style_mean[0]) / m.style_std[0];
      x[k++] = ((cmd.swing != null ? cmd.swing : 25.0) - m.style_mean[1]) / m.style_std[1];
      x[k++] = cad;
      if (m.lead) {
        const L = this.lead;
        if (this.rules !== false && L.on && want <= 1e-6) { const deg = ((this.phase * 180 / Math.PI) % 360 + 360) % 360; L.foot = deg >= LEAD_LO && deg < LEAD_HI ? -1 : 1; }
        if (L.on && want > 1e-6 && sp >= 0.7 * want) L.on = false; else if (!L.on && want <= 1e-6 && sp < V_STOP) L.on = true;
        x[k++] = L.val = L.on && !jin ? L.foot : 0;                                 // 跳的时候不给先迈脚
      }
      if (m.jump) {
        if (jin) { x[k++] = clamp((fi - J.o) / Math.max(J.a - J.o, 1), 0, 1); x[k++] = clamp((fi - J.a) / Math.max(J.b - J.a, 1), 0, 1); x[k++] = clamp((fi - J.b) / JUMP_REC, 0, 1); x[k++] = (J.b - J.a) / fps; }
        else { x[k++] = 0; x[k++] = 0; x[k++] = 0; x[k++] = 0; }
      }
      x[k++] = Math.sin(this.phase); x[k++] = Math.cos(this.phase);
      for (let i = 0; i < m.d_in; i++) x[i] = (x[i] - m.x_mean[i]) / m.x_std[i];
      const o = this.net.step(x), y = new Float64Array(m.d_out);
      for (let i = 0; i < m.d_out; i++) y[i] = o[i] * m.y_std[i] + m.y_mean[i];
      const pose = y.subarray(0, DP), dr = y.subarray(DP, DP + 3);
      for (let i = 0; i < 4; i++) this.con[i] = sigmoid(y[DP + 3 + i]);
      this.fut = []; for (let i = 0; i < NF; i++) this.fut.push(Array.from(y.subarray(DP + 7 + i * 4, DP + 11 + i * 4)));
      const dp = clamp(y[m.d_out - 1], 0.0, 0.6); this.phase += dp; this.dph.push(dp); if (this.dph.length > 8) this.dph.shift();      // 周期只进不退
      if (this.standLock !== false && !J && sp <= 1e-6 && Math.min(...this.con) > 0.5) dr.fill(0);                  // 站定：不再移动，否则身体会慢慢漂走
      const w = pg ? pg.adv : toWorld(dr[0], dr[1], yaw);
      this.speed = Math.hypot(w[0], w[1]) * fps;
      this.root = [this.root[0] + w[0], this.root[1] + w[1]]; this.yaw = yaw + dr[2];
      this.hist.push([this.root[0], this.root[1], this.yaw]); if (this.hist.length > 16) this.hist.shift();
      // 骨长拉回标准值再喂回
      const src = Float64Array.from(pose.subarray(0, NJ * 3)), par = m.parents;
      for (let j = 1; j < NJ; j++) {
        const p = par[j], dx = src[j * 3] - src[p * 3], dy = src[j * 3 + 1] - src[p * 3 + 1], dz = src[j * 3 + 2] - src[p * 3 + 2];
        const s = m.bone_len[j] / (Math.hypot(dx, dy, dz) + 1e-9);
        pose[j * 3] = pose[p * 3] + dx * s; pose[j * 3 + 1] = pose[p * 3 + 1] + dy * s; pose[j * 3 + 2] = pose[p * 3 + 2] + dz * s;
      }
      if (J && J.air === 'engine') {                                              // 这一步输出的是第 fi+1 帧：腾空期间骨盆高度按抛物线走，全身跟着平移
        if (fi + 1 === J.a) J.ya = pose[1];
        else if (fi + 1 > J.a && fi + 1 <= J.b) {
          const tf = (J.b - J.a) / fps, v0 = 0.5 * (this.grav || GRAV) * tf + m.jump_stats.dy / tf, hgt = u => J.ya + v0 * u - 0.5 * (this.grav || GRAV) * u * u, u1 = (fi + 1 - J.a) / fps;
          const dy = hgt(u1) - pose[1], dvy = (hgt(u1) - hgt(u1 - 1 / fps)) * fps - pose[NJ * 3 + 1];
          for (let j = 0; j < NJ; j++) { pose[j * 3 + 1] += dy; pose[NJ * 3 + j * 3 + 1] += dvy; }
        }
      }
      if (J && J.air === 'com') {                                                 // 质心按抛物线：腾空期间把全身竖直平移，让质心（不是骨盆）走抛物线；改过的姿态喂回模型
        const c = comY(pose);
        if (fi + 1 === J.a) J.ya = c;
        else if (fi + 1 > J.a && fi + 1 <= J.b && J.ya != null) {
          const tf = (J.b - J.a) / fps, dl = J.run ? 0 : (m.jump_stats.dy || 0), v0 = 0.5 * (this.grav || GRAV) * tf + dl / tf, hgt = u => J.ya + v0 * u - 0.5 * (this.grav || GRAV) * u * u, u1 = (fi + 1 - J.a) / fps;
          const dy = hgt(u1) - c, dvy = (hgt(u1) - hgt(u1 - 1 / fps)) * fps - comY(pose, NJ * 3);
          for (let j = 0; j < NJ; j++) { pose[j * 3 + 1] += dy; pose[NJ * 3 + j * 3 + 1] += dvy; }
        }
      }
      if (this.idleTake !== false && m.rest) {                                     // 站立由程序接管：软限制，向标准站姿靠
        const settle = !J && !this.can && !this.jreq && want <= 1e-6 && sp <= 1e-6 && Math.min(...this.con) > 0.5;
        this.idleK = settle ? this.idleK + 1 : 0;
        this.idleW = settle && this.idleK > IDLE_WAIT ? Math.min(1, this.idleW + 1 / IDLE_RAMP) : 0;
        if (this.idleW > 0) { const R = m.rest, bt = IDLE_PULL * this.idleW; for (let i = 0; i < NJ * 3; i++) { pose[i] += (R[i] - pose[i]) * bt; pose[NJ * 3 + i] *= 1 - bt; } this.idleT++; } else this.idleT = 0;
      }
      this.pose = Float64Array.from(pose);
      let shown = pose;
      if (this.landSoft !== false) {
        const fresh = !this.soft; if (fresh) this.soft = new Float64Array(NJ * 3);
        const S = this.soft;
        for (let j = SOFT_J0; j < NJ; j++) for (let c = 0; c < 3; c++) { const r = pose[j * 3 + c] - pose[c]; S[j * 3 + c] = fresh ? r : S[j * 3 + c] + (r - S[j * 3 + c]) * SOFT_K; }
        const JJ = this.jmp; let w = 0;
        if (JJ) { const lo = JJ.a - SOFT_PRE, hi = JJ.b + SOFT_POST, d = fi < lo ? lo - fi : (fi > hi ? fi - hi : 0); w = clamp(1 - d / SOFT_FADE, 0, 1); }
        if (w > 0) { shown = Float64Array.from(pose); for (let j = SOFT_J0; j < NJ; j++) for (let c = 0; c < 3; c++) shown[j * 3 + c] += (S[j * 3 + c] + pose[c] - pose[j * 3 + c]) * w; }
      }
      for (let j = 0; j < NJ; j++) {
        const q = toWorld(shown[j * 3], shown[j * 3 + 2], this.yaw);
        this.W[j * 3] = q[0] + this.root[0]; this.W[j * 3 + 1] = shown[j * 3 + 1]; this.W[j * 3 + 2] = q[1] + this.root[1];
      }
      if (this.idleW > 0) {                                                       // 呼吸（约 4.2 秒一次，上身起伏 4 毫米）和重心左右晃（约 7.3 秒一次，8 毫米）：只在画面上
        const t = this.idleT / fps, br = 0.004 * Math.sin(2 * Math.PI * t / 4.2) * this.idleW, sw = 0.008 * Math.sin(2 * Math.PI * t / 7.3) * this.idleW, lx = toWorld(1, 0, this.yaw);
        for (const [j, w] of BREATH) this.W[j * 3 + 1] += br * w;
        for (const [j, w] of SWAY) { this.W[j * 3] += lx[0] * sw * w; this.W[j * 3 + 2] += lx[1] * sw * w; }
      }
      if (this.body && this.body.epoch !== this.bodyEpoch) { this.lock.reset(); this.bodyEpoch = this.body.epoch; }      // 体态换了比例或重置过：钉脚的旧落点作废
      if (this.body) this.body.apply(this.W, this.root, this.yaw);                          // 体态层（viewer/body.js）：换身材和姿势，只改画面
      this.lock.kneeSteady = this.kneeSteady == null ? KNEE_STEADY : this.kneeSteady;      // 默认开；webcheck 设 0 与 Python 比
      this.lock.still = this.standFlat !== false && this.idleK > IDLE_WAIT;      // 站定后钉脚踝（见 FootLock）；webcheck 设 standFlat = false
      if (cmd.footlock !== false) this.lock.apply(this.W, this.con);
      this.gait = gait; this.cad = cad; this.dc = dc;
      const W = this.W, SH = this.shift;
      if (SH[0] || SH[1]) for (let j = 0; j < NJ; j++) { W[j * 3] += SH[0]; W[j * 3 + 2] += SH[1]; }      // 播过片段之后：模型的站姿整体平移到落点
      if (this.can) {                                                             // 引擎全包：模型在后台一直站着，画面换成真人片段
        const C = this.can, n = C.seg.length;
        if (C.k === 0) {
          const ax = (W[3] - W[15]) + (W[42] - W[54]), az = (W[5] - W[17]) + (W[44] - W[56]);      // 左右髋、左右肩的连线，转 90 度就是前方
          C.ym = Math.atan2(-az, ax); C.org = [W[0], W[2]];
          const e = toWorld(C.seg[n - 1][0], C.seg[n - 1][2], C.ym); C.end = e;
        }
        const F = C.seg[C.k], f0 = C.k < BLEND ? (C.k + 1) / (BLEND + 1) : 1, kt = C.k - (n - BLEND), f1 = kt >= 0 && C.k >= BLEND ? (kt + 1) / (BLEND + 1) : 0;
        for (let j = 0; j < NJ; j++) {
          const q = toWorld(F[j * 3], F[j * 3 + 2], C.ym), sx = q[0] + C.org[0], sy = F[j * 3 + 1], sz = q[1] + C.org[1];
          if (f1 > 0) { W[j * 3] = (1 - f1) * sx + f1 * (W[j * 3] + C.end[0]); W[j * 3 + 1] = (1 - f1) * sy + f1 * W[j * 3 + 1]; W[j * 3 + 2] = (1 - f1) * sz + f1 * (W[j * 3 + 2] + C.end[1]); }
          else { W[j * 3] = (1 - f0) * W[j * 3] + f0 * sx; W[j * 3 + 1] = (1 - f0) * W[j * 3 + 1] + f0 * sy; W[j * 3 + 2] = (1 - f0) * W[j * 3 + 2] + f0 * sz; }
        }
        this.jstate = '播放真人片段';
        if (++C.k >= n) { SH[0] += C.end[0]; SH[1] += C.end[1]; this.can = null; }
      } else if (J && J.run) {
        this.jstate = fi < J.o ? `${J.ph != null ? '垫步' : '等起跳的那一步'}（还有 ${J.a - fi} 帧离地）` : fi < J.a ? '预备' : fi < J.b ? '腾空' : '落地';
        if (fi >= J.b + JUMP_REC) this.jmp = null;
      } else if (J) {
        this.jstate = fi < J.a ? '预备' : fi < J.b ? '腾空' : fi <= J.b + JUMP_REC ? '落地' : '站稳';
        if (fi >= J.b + JUMP_REC + JUMP_TAIL) { if (m.prog) this.jpost = this.jumpRef(fi + 1); this.jmp = null; }
      } else this.jstate = '';
      return W;
    }
  }

  const api = { Model: Motion, Net, FootLock, Planner, PLAN_NEW, WASM: true };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MotionRT = api;
})(typeof self !== 'undefined' ? self : this);
