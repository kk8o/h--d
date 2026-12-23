// 套用检查：3D 角色被我们的骨架驱动时，身形是否还是它建模时的样子。构建时对每个角色文件跑一遍（deploy/build_site.py 调用），不过就不出站。
// 用法：node deploy/check_shell.js <角色.vrm> ...
// 只读角色文件里的骨架（静止时各骨头的位置），和网页用同一份求解代码（motion/viewer/pose2rot.js），不需要浏览器。
// 查五件事：
//   1. 标准站姿（pose2rot.js 的 REF）左右对称、面朝 +z；
//   2. 我们站成标准站姿时，角色的躯干、颈和头、锁骨、脚一点不转，肩宽、肩高、颈长和静止时相同（差 0.1 毫米以内）；
//   3. 整个人原地转一个角度，这些骨头转的就是这个角度，肩宽不变；
//   4. 耸肩（两肩抬高 3 厘米）：角色的肩也抬高、左右一样，肩宽变化不到 1 厘米；
//   5. 四肢的方向和我们的一致（0.01 度以内）。
// 另外打印旧做法（所有骨头都抄方向）在标准站姿下的肩宽、肩高偏差，作对照，不参与判定。
const fs = require('fs'), path = require('path');
const { Pose2Rot, J, REF, DELTA, qrot } = require(path.join(__dirname, '..', 'motion', 'viewer', 'pose2rot.js'));

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const len = a => Math.hypot(a[0], a[1], a[2]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const P = (W, j) => [W[j * 3], W[j * 3 + 1], W[j * 3 + 2]];
const deg = r => r * 180 / Math.PI;
const qmul = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const qangle = (a, b) => deg(2 * Math.acos(Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]))));      // 两个旋转相差多少度
const vangle = (a, b) => deg(Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (len(a) * len(b))))));
const ID = [0, 0, 0, 1];

// 我们的 22 个点 ← 角色骨头的起点（和 shell3d.js 的 POINTS 同一张表）
const POINTS = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes', 'spine', 'chest', 'upperChest',
  'neck', 'head', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'leftMiddleProximal', 'rightUpperArm', 'rightLowerArm', 'rightHand', 'rightMiddleProximal'];

// 读 VRM（glTF 二进制）里的骨架：各人形骨头静止时的世界位置，统一成面朝 +z、左手在 +x
function restPoints(file) {
  const b = fs.readFileSync(file), n = b.readUInt32LE(12), g = JSON.parse(b.slice(20, 20 + n).toString('utf8'));
  const ext = g.extensions || {}, bones = {};
  let v0 = false;
  if (ext.VRMC_vrm) for (const k in ext.VRMC_vrm.humanoid.humanBones) bones[k] = ext.VRMC_vrm.humanoid.humanBones[k].node;
  else if (ext.VRM) { v0 = true; for (const h of ext.VRM.humanoid.humanBones) bones[h.bone] = h.node; }
  else throw new Error('不是 VRM 文件');
  const parent = {}; g.nodes.forEach((nd, i) => (nd.children || []).forEach(c => { parent[c] = i; }));
  const world = i => {                                                        // 节点的世界位置和旋转（缩放按 1 处理，不是 1 就报错）
    const chain = []; for (let k = i; k != null; k = parent[k]) chain.unshift(k);
    let p = [0, 0, 0], q = ID;
    for (const k of chain) {
      const nd = g.nodes[k]; if (nd.matrix) throw new Error('骨头用了矩阵变换，这个检查没处理');
      const s = nd.scale || [1, 1, 1]; if (Math.max(...s.map(x => Math.abs(x - 1))) > 1e-4) throw new Error('骨头带缩放，这个检查没处理');
      p = add(p, qrot(q, nd.translation || [0, 0, 0])); q = qmul(q, nd.rotation || ID);
    }
    return p;
  };
  const pos = {}; for (const k in bones) { const p = world(bones[k]); pos[k] = v0 ? [-p[0], p[1], -p[2]] : p; }      // VRM 0.x 面朝 -z，转半圈
  const lerp = (a, b, t) => add(a, sub(b, a).map(x => x * t));
  if (!pos.upperChest) pos.upperChest = lerp(pos.chest, pos.neck, 0.5);       // 缺的点和 shell3d.js 一样补
  for (const s of ['left', 'right']) {
    if (!pos[s + 'Toes']) { const f = pos[s + 'Foot']; pos[s + 'Toes'] = [f[0], 0, f[2] + 0.12]; }
    if (!pos[s + 'MiddleProximal']) { const h = pos[s + 'Hand'], l = pos[s + 'LowerArm']; pos[s + 'MiddleProximal'] = add(h, sub(h, l).map(x => x * 0.35)); }
  }
  const W = []; for (const nm of POINTS) { if (!pos[nm]) throw new Error('缺骨头 ' + nm); W.push(...pos[nm]); }
  for (const s of ['left', 'right']) if (!pos[s + 'Shoulder']) throw new Error('缺骨头 ' + s + 'Shoulder');
  return { W, clav: { left: pos.leftShoulder, right: pos.rightShoulder } };      // 锁骨根不在 22 个点里，量肩要用
}

// 身形的几个量（米）：肩宽（两个肩关节的距离）、肩头相对锁骨根的高度（左右）、颈点到头点。
// 肩头按角色真实的骨头算：锁骨根跟着上胸转，肩头绕锁骨根转（求解里"胸点 → 肩点"只用来定方向，不是真的骨头）
function shape(solver, q, rest, clav) {
  const B = solver.rebuild(q, P(rest, 0)), tip = {}, rise = {};
  for (const [s, j] of [['left', J.lsh], ['right', J.rsh]]) {
    const root = add(P(B, J.chest), qrot(q.upperChest, sub(clav[s], P(rest, J.chest))));
    tip[s] = add(root, qrot(q[s + 'Shoulder'], sub(P(rest, j), clav[s]))); rise[s] = tip[s][1] - root[1];
  }
  return { width: len(sub(tip.left, tip.right)), riseL: rise.left, riseR: rise.right, neck: len(sub(P(B, J.head), P(B, J.neck))), B };
}
const yawQ = a => [0, Math.sin(a / 2), 0, Math.cos(a / 2)];
const turned = (W, a) => { const o = []; for (let j = 0; j < 22; j++) o.push(...qrot(yawQ(a), P(W, j))); return o; };

const fails = [];
const need = (ok, who, what) => { if (!ok) fails.push(`${who}：${what}`); };

// 1. 标准站姿本身
{
  const mir = { 1: 5, 2: 6, 3: 7, 4: 8, 14: 18, 15: 19, 16: 20, 17: 21 }; let worst = 0;
  for (let j = 0; j < 22; j++) {
    let k = j; for (const a in mir) { if (+a === j) k = mir[a]; if (mir[a] === j) k = +a; }
    const p = P(REF, j), m = P(REF, k); worst = Math.max(worst, Math.abs(p[0] + m[0]), Math.abs(p[1] - m[1]), Math.abs(p[2] - m[2]));
  }
  need(worst < 1e-6, '标准站姿', `左右不对称（最大差 ${(worst * 1000).toFixed(2)} 毫米）`);
  need(P(REF, J.lhip)[0] > 0 && P(REF, J.ltoe)[2] > P(REF, J.lank)[2], '标准站姿', '朝向不对：应当左手在 +x、脚尖朝 +z');
}

const files = process.argv.slice(2);
if (!files.length) { console.error('用法：node deploy/check_shell.js <角色.vrm> ...'); process.exit(2); }
for (const file of files) {
  const who = path.basename(file).replace(/\.vrm$/i, '');
  let restW, clav; try { ({ W: restW, clav } = restPoints(file)); } catch (e) { fails.push(`${who}：读不了骨架（${e.message}）`); continue; }
  const solver = new Pose2Rot(restW), sh = (sv, W) => shape(sv, sv.solve(W), restW, clav);
    const s0 = { width: len(sub(P(restW, J.lsh), P(restW, J.rsh))), riseL: P(restW, J.lsh)[1] - clav.left[1], riseR: P(restW, J.rsh)[1] - clav.right[1], neck: len(sub(P(restW, J.head), P(restW, J.neck))) };

  // 2. 标准站姿 → 角色保持原样
  const q = solver.solve(REF), s = shape(solver, q, restW, clav);
  const turn = Math.max(...DELTA.map(nm => qangle(q[nm], ID)));
  need(turn < 0.01, who, `标准站姿下躯干、颈、锁骨或脚转了 ${turn.toFixed(3)} 度（应当不转）`);
  for (const k of ['width', 'riseL', 'riseR', 'neck']) need(Math.abs(s[k] - s0[k]) < 1e-4, who, `标准站姿下 ${k} 和静止时差 ${((s[k] - s0[k]) * 100).toFixed(2)} 厘米`);

  // 3. 原地转身
  const a = 37 * Math.PI / 180, q3 = solver.solve(turned(REF, a)), off = Math.max(...DELTA.map(nm => qangle(q3[nm], yawQ(a))));
  need(off < 0.01, who, `转身 37 度时，躯干这些骨头和 37 度差了 ${off.toFixed(3)} 度`);
  need(Math.abs(shape(solver, q3, restW, clav).width - s0.width) < 1e-4, who, '转身后肩宽变了');

  // 4. 耸肩：两肩和手臂一起抬高 3 厘米
  const up = REF.slice(); for (let j = 14; j < 22; j++) up[j * 3 + 1] += 0.03;
  const s4 = sh(solver, up), dl = s4.riseL - s0.riseL, dr = s4.riseR - s0.riseR;
  need(dl > 0.003 && dl < 0.04 && Math.abs(dl - dr) < 1e-3, who, `耸肩 3 厘米时角色的肩抬了 左 ${(dl * 100).toFixed(2)} / 右 ${(dr * 100).toFixed(2)} 厘米（应当都抬、左右一样）`);
  need(Math.abs(s4.width - s0.width) < 0.01, who, `耸肩时肩宽变了 ${((s4.width - s0.width) * 100).toFixed(2)} 厘米`);

  // 5. 四肢抄方向
  const B = s.B; let limb = 0;
  for (const [x, y] of [[J.lsh, J.lelb], [J.lelb, J.lwri], [J.rsh, J.relb], [J.relb, J.rwri], [J.lhip, J.lknee], [J.lknee, J.lank], [J.rhip, J.rknee], [J.rknee, J.rank]])
    limb = Math.max(limb, vangle(sub(P(B, y), P(B, x)), sub(P(REF, y), P(REF, x))));
  need(limb < 0.01, who, `四肢方向和我们的骨架差了 ${limb.toFixed(3)} 度`);

  // 对照：旧做法
  const old = new Pose2Rot(restW, null), so = sh(old, REF);
  console.log(`  ${who.padEnd(14)} 肩宽 ${(s0.width * 100).toFixed(1)} 厘米，标准站姿下偏差 ${((s.width - s0.width) * 100).toFixed(2)}；耸肩 3 厘米 → 肩抬 ${(dl * 100).toFixed(1)}；`
    + `旧做法对照：肩宽 ${((so.width - s0.width) * 100).toFixed(1)}、肩高 ${((so.riseL - s0.riseL) * 100).toFixed(1)} 厘米`);
}
if (fails.length) { console.error('套用检查没过：\n  ' + fails.join('\n  ')); process.exit(1); }
console.log(`套用检查通过：${files.length} 个角色`);
