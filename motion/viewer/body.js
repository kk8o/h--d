// 体态层（程序）：把模型给出的"标准身材"动作，换成另一种身材和姿势。只改画面，不喂回模型。
// 做法：
//   1. 各段骨头按方向不变、长度换成新比例重新接起来（腿以外：躯干、颈、头、肩宽、手臂、髋宽）；
//   2. 腿：髋点随髋宽移动，脚踝跟着平移（再加步宽），膝盖用两段骨的 IK 重新求，腿长不变；
//      下蹲（膝微屈）= 骨盆整体放低，同样用 IK 求膝盖；
//   3. 头前伸：颈和头两段绕身体的左右轴向前转；
//   4. 风格（放大或缩小模型自己的摆动，所以和步伐天然同步）：骨盆侧倾、骨盆转动、肩部转动、骨盆左右晃，各取左右反对称的那一部分乘倍数；
//      手臂内收：上臂、前臂、手绕肩、沿前后轴向身体转一个角度；步子靠中线：步宽取负值；
//   5. 最后整体按腿长比例 s 缩放，位置也按 s 累加（模型每走 1 米，画面里走 s 米），所以脚不会滑。
// 控制层要配合：给模型的速度 = 想要的速度 / s；跳的重力 = 9.81 / s（模型空间），画面里才是真实重力。
(function (root) {
  const NJ = 22;
  const TRUNK = [9, 10, 11], NECK = 12, HEAD = 13, SHOULDER = [14, 18], ARM = [15, 16, 17, 19, 20, 21], HIP = [1, 5];
  const LEGS = [[1, 2, 3, 4, -1], [5, 6, 7, 8, 1]];             // 髋 膝 踝 脚尖，外侧方向（左 -1 / 右 +1，相对"右手边"轴）
  // 参数（都是相对模型原样的倍数，除非注明）
  const DEFAULT = { stature: 1, legRel: 1, trunk: 1, neck: 1, head: 1, shoulder: 1, arm: 1, hip: 1, stepW: 0, crouch: 0, headFwd: 0,
    hipTilt: 1, pelvisRot: 1, shoulderRot: 1, sway: 1, armIn: 0 };      // 风格：前四个是倍数（1 = 模型原样），armIn 是度
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const len = a => Math.hypot(a[0], a[1], a[2]), norm = a => mul(a, 1 / (len(a) + 1e-9));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const rot = (v, ax, t) => { const c = Math.cos(t), s = Math.sin(t); return add(add(mul(v, c), mul(cross(ax, v), s)), mul(ax, dot(ax, v) * (1 - c))); };

  class Body {
    constructor(meta) { this.parents = meta.parents; this.L = meta.bone_len; this.set({}); this.reset(); }
    set(p) { const s0 = this.s; this.p = Object.assign({}, DEFAULT, p); this.s = this.p.stature * this.p.legRel; if (s0 != null && s0 !== this.s) this.reset(); return this; }      // 比例一变，画面位置要重新对齐
    reset() { this.mr = null; this.dr = null; this.lat = null; this.epoch = (this.epoch || 0) + 1; }      // epoch：画面位置重置过，钉脚的旧落点要作废
    get headScale() { return this.p.head * this.p.stature; }
    get active() { const p = this.p; return Object.keys(DEFAULT).some(k => p[k] !== DEFAULT[k]); }
    // 段长倍数（缩放前，模型空间）：段的目标比例 ÷ 腿的比例
    f(k) { return this.p[k] * this.p.stature / this.s; }
    apply(W, rootXZ, yaw) {
      if (!this.active) { this.mr = null; return; }
      const s = this.s, P = this.parents, L = this.L;
      if (!this.mr) { this.mr = rootXZ.slice(); this.dr = rootXZ.slice(); }
      this.dr[0] += (rootXZ[0] - this.mr[0]) * s; this.dr[1] += (rootXZ[1] - this.mr[1]) * s; this.mr = rootXZ.slice();
      const p = []; for (let j = 0; j < NJ; j++) p.push([W[j * 3] - rootXZ[0], W[j * 3 + 1], W[j * 3 + 2] - rootXZ[1]]);
      const q = new Array(NJ);
      let right = yaw == null ? norm([p[5][0] - p[1][0], 0, p[5][2] - p[1][2]]) : [Math.cos(yaw), 0, -Math.sin(yaw)];      // 身体的"右手边"（水平；有朝向就用朝向，不随骨盆转）
      if (dot(right, sub(p[5], p[1])) < 0) right = mul(right, -1);
      const fwd = cross([0, 1, 0], right);                                   // 前方（上 × 右；之前写成 右 × 上，指向了后方）
      const crouch = this.p.crouch / s;                                      // 画面里的米 → 模型空间
      q[0] = [p[0][0], p[0][1] - crouch, p[0][2]];
      const fac = j => (TRUNK.includes(j) ? this.f('trunk') : j === NECK ? this.f('neck') : j === HEAD ? this.f('head')
        : SHOULDER.includes(j) ? this.f('shoulder') : ARM.includes(j) ? this.f('arm') : HIP.includes(j) ? this.f('hip') : 1);
      const hf = this.p.headFwd * Math.PI / 180;
      for (let j = 1; j < NJ; j++) {
        if (j >= 2 && j <= 4 || j >= 6 && j <= 8) continue;                 // 腿另算
        let d = norm(sub(p[j], p[P[j]]));
        if (hf && (j === NECK || j === HEAD)) d = rot(d, right, -hf);        // 绕右手轴转负角 = 向前（右 × 上 指向后方）
        q[j] = add(q[P[j]], mul(d, L[j] * fac(j)));
      }
      const tg = LEGS.map(([hip, knee, ank, toe, out]) => { const sh = sub(q[hip], p[hip]); sh[1] = 0; return add(add(p[ank], sh), mul(right, out * this.p.stepW / 2 / s)); });
      this.style(q, right, fwd);
      for (const [hip, knee, ank, toe, out] of LEGS) {
        const a = tg[hip === 1 ? 0 : 1];
        const l1 = L[knee], l2 = L[ank], h = q[hip];
        let dv = sub(a, h), dist = len(dv); const dmax = (l1 + l2) * 0.999;
        let at = a; if (dist > dmax) { at = add(h, mul(dv, dmax / dist)); dv = sub(at, h); dist = dmax; }
        dist = Math.max(dist, Math.abs(l1 - l2) + 1e-4);
        const dh = norm(dv), x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), y = Math.sqrt(Math.max(l1 * l1 - x * x, 0));
        let b = add(sub(p[knee], p[hip]), mul(fwd, 0.03)); b = norm(sub(b, mul(dh, dot(b, dh))));      // 膝盖朝原来的方向（偏前一点）
        q[knee] = add(add(h, mul(dh, x)), mul(b, y)); q[ank] = at; q[toe] = add(at, sub(p[toe], p[ank]));
      }
      for (let j = 0; j < NJ; j++) { W[j * 3] = this.dr[0] + q[j][0] * s; W[j * 3 + 1] = q[j][1] * s; W[j * 3 + 2] = this.dr[1] + q[j][2] * s; }
    }
  }
  // 风格：q 是重接好的非腿部关节（缩放前），原地修改。腿之后再用 IK 接到新的髋点上
  Body.prototype.style = function (q, right, fwd) {
    const p = this.p, up = [0, 1, 0];
    const pair = (c, a, b, axis, g) => {                                    // 关节 a、b 相对中心 c 在 axis 方向上的反对称部分乘 g，长度不变
      if (g === 1) return [[0, 0, 0], [0, 0, 0]];
      const va = sub(q[a], q[c]), vb = sub(q[b], q[c]), d = (dot(vb, axis) - dot(va, axis)) / 2 * (g - 1);
      const na = mul(norm(sub(va, mul(axis, d))), len(va)), nb = mul(norm(add(vb, mul(axis, d))), len(vb));
      const da = sub(na, va), db = sub(nb, vb); q[a] = add(q[c], na); q[b] = add(q[c], nb); return [da, db];
    };
    pair(0, 1, 5, up, p.hipTilt);                                           // 骨盆侧倾：两髋的高度差
    pair(0, 1, 5, fwd, p.pelvisRot);                                        // 骨盆转动：两髋的前后差
    const [dl, dr] = pair(11, 14, 18, fwd, p.shoulderRot);                  // 肩部转动：两肩的前后差，手臂跟着肩走
    for (const j of [15, 16, 17]) q[j] = add(q[j], dl); for (const j of [19, 20, 21]) q[j] = add(q[j], dr);
    if (p.sway !== 1) {                                                     // 骨盆左右晃：相对 1 秒的滑动平均
      const x = dot(q[0], right); this.lat = this.lat == null ? x : this.lat + (x - this.lat) / 30;
      const d = mul(right, (x - this.lat) * (p.sway - 1));
      for (let j = 0; j < NJ; j++) if (j < 2 || j === 5 || j >= 9) q[j] = add(q[j], d);
    }
    if (p.armIn) {                                                          // 手臂内收：绕肩、沿前后轴，左臂转向右、右臂转向左
      const t = p.armIn * Math.PI / 180;
      for (const [sh, js, sg] of [[14, [15, 16, 17], 1], [18, [19, 20, 21], -1]]) for (const j of js) q[j] = add(q[sh], rot(sub(q[j], q[sh]), fwd, sg * t));
    }
  };
  // 预设：数值是大致的人群平均（见 live.html 的说明和出处），模型原样的身高约 1.73 米
  const MODEL_H = 1.73;
  const PRESETS = {
    std: { name: '模型原样', p: {}, ctl: {} },
    man: { name: '成年男性', p: { stature: 1.75 / MODEL_H }, ctl: {} },
    woman: { name: '成年女性', p: { stature: 1.62 / MODEL_H, shoulder: 0.92, hip: 1.12, arm: 0.97, hipTilt: 1.3, pelvisRot: 1.25, shoulderRot: 0.8, sway: 1.3, armIn: 4, stepW: -0.02 }, ctl: { walk: 1.25 } },
    old: { name: '老人（约 75 岁）', p: { stature: 1.66 / MODEL_H, crouch: 0.03, headFwd: 14, stepW: 0.03 }, ctl: { lean: 8, swing: 15, walk: 1.0, run: 2.4, jump: 0.15, cad: 1.1 } },
    kid: { name: '孩子（约 7 岁）', p: { stature: 1.22 / MODEL_H, legRel: 0.97, head: 1.3, neck: 0.85, shoulder: 0.92 }, ctl: { walk: 1.1, run: 2.6, jump: 0.2, cad: 1.22 } },
  };
  const api = { Body, PRESETS, MODEL_H };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MotionBody = api;
})(typeof self !== 'undefined' ? self : this);
