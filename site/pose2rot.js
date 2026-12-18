// 姿态求解：把 22 个关节的位置换成每根骨头的旋转（给蒙皮网格用）。只用当前这一帧的位置，不训练。
// 每根骨头用"两个向量对齐"定旋转：主方向 = 骨头本身（父关节 → 子关节），副方向决定绕骨头的扭转：
//   骨盆：两髋连线；脊柱三节：从两髋连线渐变到两肩连线；颈、头：两肩连线（头的左右转没有信息，跟着胸）；
//   锁骨：胸的前方；脚：骨盆的右手方向；
//   上臂、前臂：肘的弯曲轴（伸直时按肘尖朝后算）；手：同前臂。大腿、小腿同理用膝的弯曲轴（伸直时按膝盖朝前算）。
// 返回每根骨头在世界坐标里的旋转（四元数 [x, y, z, w]），把"静止姿势里的骨头"转到"现在的骨头"。
// 静止姿势（rest）也用同一套规则算副方向，所以换任何绑定姿势（T 姿势、A 姿势）都成立。
(function (root) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const len = a => Math.hypot(a[0], a[1], a[2]), norm = a => mul(a, 1 / (len(a) + 1e-12));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const perp = (v, d) => sub(v, mul(d, dot(v, d)));                       // v 去掉沿 d 的分量
  const smooth = (x, a, b) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  // 关节编号（与模型相同）
  const J = { pelvis: 0, lhip: 1, lknee: 2, lank: 3, ltoe: 4, rhip: 5, rknee: 6, rank: 7, rtoe: 8, sp1: 9, sp2: 10, chest: 11, neck: 12, head: 13,
              lsh: 14, lelb: 15, lwri: 16, lhand: 17, rsh: 18, relb: 19, rwri: 20, rhand: 21 };
  // 骨头：名字（人形骨架的常用名）、起点关节、终点关节
  const BONES = [
    ['hips', 0, 9], ['spine', 9, 10], ['chest', 10, 11], ['upperChest', 11, 12], ['head', 12, 13],
    ['leftShoulder', 11, 14], ['leftUpperArm', 14, 15], ['leftLowerArm', 15, 16], ['leftHand', 16, 17],
    ['rightShoulder', 11, 18], ['rightUpperArm', 18, 19], ['rightLowerArm', 19, 20], ['rightHand', 20, 21],
    ['leftUpperLeg', 1, 2], ['leftLowerLeg', 2, 3], ['leftFoot', 3, 4], ['rightUpperLeg', 5, 6], ['rightLowerLeg', 6, 7], ['rightFoot', 7, 8],
  ];
  const P = (W, j) => [W[j * 3], W[j * 3 + 1], W[j * 3 + 2]];

  // 一帧的身体坐标：右手方向（左髋 → 右髋）、胸的右手方向（左肩 → 右肩）、身体前方
  function frame(W) {
    const up = [0, 1, 0];
    const hr = norm(perp(sub(P(W, J.rhip), P(W, J.lhip)), up)), sr = norm(perp(sub(P(W, J.rsh), P(W, J.lsh)), up));
    return { hr, sr, hf: cross(up, hr), sf: cross(up, sr), hR: norm(sub(P(W, J.rhip), P(W, J.lhip))), sR: norm(sub(P(W, J.rsh), P(W, J.lsh))) };
  }
  // 肢体的"弯向"：中间关节偏离两端连线的方向；伸直时退回 fallback
  // 肢体的弯曲轴：上段 × 下段（弯得再厉害也稳定；用"中间关节偏离两端连线"的方向在弯过 90° 时会翻）。
  // 伸直时退回 fallback（由"弯向"poleFb 算出的轴）；反关节（轴和 fallback 相反，多是模型输出的小误差）时去掉相反的那一部分
  function hinge(a, m, c, poleFb) {
    const u = norm(sub(m, a)), f = norm(sub(c, m)), fb = norm(cross(poleFb, u));
    let n = cross(u, f); const back = dot(n, fb); if (back < 0) n = sub(n, mul(fb, back));
    const k = smooth(len(n), 0.05, 0.2);
    return norm(add(mul(norm(n), k), mul(fb, 1 - k)));
  }
  // 每根骨头的 (主方向, 副方向)，副方向已经和主方向正交
  function axes(W) {
    const F = frame(W), out = {};
    const put = (nm, a, b, sec) => { const d = norm(sub(P(W, b), P(W, a))); out[nm] = [d, norm(perp(sec, d))]; };
    put('hips', J.pelvis, J.sp1, F.hR);
    put('spine', J.sp1, J.sp2, norm(add(mul(F.hR, 2 / 3), mul(F.sR, 1 / 3))));
    put('chest', J.sp2, J.chest, norm(add(mul(F.hR, 1 / 3), mul(F.sR, 2 / 3))));
    put('upperChest', J.chest, J.neck, F.sR);
    put('head', J.neck, J.head, F.sR);
    put('leftShoulder', J.chest, J.lsh, F.sf); put('rightShoulder', J.chest, J.rsh, F.sf);
    for (const [s, sh, el, wr, hd] of [['left', J.lsh, J.lelb, J.lwri, J.lhand], ['right', J.rsh, J.relb, J.rwri, J.rhand]]) {
      const pl = hinge(P(W, sh), P(W, el), P(W, wr), mul(F.sf, -1));       // 肘的弯曲轴（伸直时按"肘尖朝后"算）
      put(s + 'UpperArm', sh, el, pl); put(s + 'LowerArm', el, wr, pl); put(s + 'Hand', wr, hd, pl);
    }
    for (const [s, hp, kn, an, to] of [['left', J.lhip, J.lknee, J.lank, J.ltoe], ['right', J.rhip, J.rknee, J.rank, J.rtoe]]) {
      const pl = hinge(P(W, hp), P(W, kn), P(W, an), F.hf);                  // 膝的弯曲轴（伸直时按"膝盖朝前"算）
      put(s + 'UpperLeg', hp, kn, pl); put(s + 'LowerLeg', kn, an, pl); put(s + 'Foot', an, to, F.hR);
    }
    return out;
  }
  // 由正交的 (d, s) 组成旋转矩阵的三列 [d, s, d×s]
  const basis = ([d, s]) => [d, s, cross(d, s)];
  // 四元数：把 rest 的基转到 cur 的基，R = C · Rᵀ
  function quatFrom(rest, cur) {
    const A = basis(rest), B = basis(cur), M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) M[i][j] += B[k][i] * A[k][j];
    const t = M[0][0] + M[1][1] + M[2][2]; let x, y, z, w;
    if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (M[2][1] - M[1][2]) / s; y = (M[0][2] - M[2][0]) / s; z = (M[1][0] - M[0][1]) / s; }
    else if (M[0][0] > M[1][1] && M[0][0] > M[2][2]) { const s = Math.sqrt(1 + M[0][0] - M[1][1] - M[2][2]) * 2; w = (M[2][1] - M[1][2]) / s; x = s / 4; y = (M[0][1] + M[1][0]) / s; z = (M[0][2] + M[2][0]) / s; }
    else if (M[1][1] > M[2][2]) { const s = Math.sqrt(1 + M[1][1] - M[0][0] - M[2][2]) * 2; w = (M[0][2] - M[2][0]) / s; x = (M[0][1] + M[1][0]) / s; y = s / 4; z = (M[1][2] + M[2][1]) / s; }
    else { const s = Math.sqrt(1 + M[2][2] - M[0][0] - M[1][1]) * 2; w = (M[1][0] - M[0][1]) / s; x = (M[0][2] + M[2][0]) / s; y = (M[1][2] + M[2][1]) / s; z = s / 4; }
    return [x, y, z, w];
  }
  const qrot = (q, v) => { const [x, y, z, w] = q, u = [x, y, z], t = mul(cross(u, v), 2); return add(add(v, mul(t, w)), cross(u, t)); };

  class Pose2Rot {
    // restW：目标骨架在绑定姿势下 22 个点的世界位置（按上面的关节编号对应好）
    constructor(restW) { this.rest = axes(restW); this.restW = Float64Array.from(restW); }
    // 返回 { 骨头名: 世界旋转四元数 }；同一根骨头前后帧的四元数取同一半球，免得插值时绕远路
    solve(W) {
      const cur = axes(W), q = {};
      for (const [nm] of BONES) { let r = quatFrom(this.rest[nm], cur[nm]); const p = this.prev && this.prev[nm]; if (p && p[0] * r[0] + p[1] * r[1] + p[2] * r[2] + p[3] * r[3] < 0) r = r.map(v => -v); q[nm] = r; }
      this.prev = q; return q;
    }
    // 核对用：用旋转把静止姿势的骨头转过去、首尾相接，重建 22 个点（骨长取静止姿势的）
    rebuild(q, pelvisPos) {
      const R = this.restW, out = new Float64Array(66); out.set(pelvisPos, 0);
      const order = [['hips', 0, 9], ['spine', 9, 10], ['chest', 10, 11], ['upperChest', 11, 12], ['head', 12, 13], ['leftShoulder', 11, 14], ['leftUpperArm', 14, 15], ['leftLowerArm', 15, 16], ['leftHand', 16, 17],
        ['rightShoulder', 11, 18], ['rightUpperArm', 18, 19], ['rightLowerArm', 19, 20], ['rightHand', 20, 21]];
      for (const [nm, a, b] of order) { const v = qrot(q[nm], sub(P(R, b), P(R, a))); out.set(add(P(out, a), v), b * 3); }
      for (const [s, hp] of [['left', 1], ['right', 5]]) {
        out.set(add(pelvisPos, qrot(q.hips, sub(P(R, hp), P(R, 0)))), hp * 3);       // 髋点跟骨盆走
        for (const [nm, a, b] of [[s + 'UpperLeg', hp, hp + 1], [s + 'LowerLeg', hp + 1, hp + 2], [s + 'Foot', hp + 2, hp + 3]]) out.set(add(P(out, a), qrot(q[nm], sub(P(R, b), P(R, a)))), b * 3);
      }
      return out;
    }
  }
  const api = { Pose2Rot, BONES, J, qrot };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MotionPose2Rot = api;
})(typeof self !== 'undefined' ? self : this);
