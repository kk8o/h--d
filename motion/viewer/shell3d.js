// 3D 外壳（试验）：把模型 + 程序给出的 22 个关节位置，换成骨头旋转（pose2rot.js），驱动一个蒙皮角色。
// 支持两种角色：
//   · glTF，UE 式骨架（Quaternius Universal Base Characters 免费版，CC0，viewer/assets/ubc/）
//   · VRM（0.x / 1.0，用 three-vrm 读，viewer/lib/three-vrm/，MIT）：标准人形骨架，带弹簧骨（头发、衣服摆动）和表情（眨眼）
// 只在本地用。live.html 每画一帧调用 window.__shell(fr)；相机和 2D 画面完全一致（同样的投影公式），地面网格、路线仍由 2D 画布画在下面。
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// 内部一律用 VRM 人形骨头的名字；UE 式骨架按这张表换名
const UBC = {
  hips: 'pelvis', spine: 'spine_01', chest: 'spine_02', upperChest: 'spine_03', neck: 'neck_01', head: 'Head',
  leftShoulder: 'clavicle_l', leftUpperArm: 'upperarm_l', leftLowerArm: 'lowerarm_l', leftHand: 'hand_l', leftMiddleProximal: 'middle_01_l',
  rightShoulder: 'clavicle_r', rightUpperArm: 'upperarm_r', rightLowerArm: 'lowerarm_r', rightHand: 'hand_r', rightMiddleProximal: 'middle_01_r',
  leftUpperLeg: 'thigh_l', leftLowerLeg: 'calf_l', leftFoot: 'foot_l', leftToes: 'ball_l', rightUpperLeg: 'thigh_r', rightLowerLeg: 'calf_r', rightFoot: 'foot_r', rightToes: 'ball_r',
};
// 从上往下的顺序（先父后子）
const ORDER = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand',
  'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot'];
// pose2rot 的骨头 → 角色骨头（世界旋转相同）；头那根（颈点 → 头点）同时给颈和头
const MAP = { head: ['neck', 'head'] };
// 我们的 22 个点 ← 角色骨头的起点（静止姿势用）
const POINTS = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes', 'spine', 'chest', 'upperChest',
  'neck', 'head', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'leftMiddleProximal', 'rightUpperArm', 'rightLowerArm', 'rightHand', 'rightMiddleProximal'];

export async function makeShell(canvas, file, onProgress) {      // onProgress(0–1)：下载进度（可选）
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setPixelRatio(1); renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(2, 4, 3); scene.add(sun);
  const camera = new THREE.PerspectiveCamera(); camera.matrixAutoUpdate = false;
  const isVRM = /\.vrm$/i.test(file), loader = new GLTFLoader();
  let vrm = null, deepDispose = null;
  if (isVRM) { const { VRMLoaderPlugin } = await import('@pixiv/three-vrm'); loader.register(p => new VRMLoaderPlugin(p)); }
  const gltf = await loader.loadAsync(file, e => { if (onProgress && e.total) onProgress(e.loaded / e.total); });
  const H = {};                                                                // 人形骨头名 → 节点
  let root;
  if (isVRM) {
    const { VRMUtils } = await import('@pixiv/three-vrm'); deepDispose = VRMUtils.deepDispose;
    vrm = gltf.userData.vrm; VRMUtils.rotateVRM0(vrm); root = vrm.scene;      // VRM 0.x 朝 -Z，转成朝 +Z（1.0 不动）
    // 用"规范化"骨头：静止时世界旋转都是单位旋转，vrm.update() 再把它们抄到真正的骨头上
    for (const n of new Set([...ORDER, ...POINTS])) { const o = vrm.humanoid.getNormalizedBoneNode(n); if (o) H[n] = o; }
  } else {
    root = gltf.scene; const byName = {}; root.traverse(o => { if (o.isBone) byName[o.name] = o; });
    for (const n in UBC) if (byName[UBC[n]]) H[n] = byName[UBC[n]];
  }
  scene.add(root); root.traverse(o => { if (o.isMesh) o.frustumCulled = false; }); root.updateMatrixWorld(true);
  if (vrm) vrm.update(0);
  // 静止姿势：各骨头的世界位置、世界旋转
  const restPos = {}, restQ = {}, v = new THREE.Vector3();
  for (const n in H) { restPos[n] = H[n].getWorldPosition(new THREE.Vector3()); restQ[n] = H[n].getWorldQuaternion(new THREE.Quaternion()); }
  // 缺的点补上：上胸 = 胸和颈的中点，脚尖 = 脚踝往前 12 厘米落地，中指根 = 手腕顺着小臂再伸出 35%
  if (!restPos.upperChest) restPos.upperChest = restPos.chest.clone().lerp(restPos.neck, 0.5);
  for (const s of ['left', 'right']) {
    if (!restPos[s + 'Toes']) { const f = restPos[s + 'Foot']; restPos[s + 'Toes'] = new THREE.Vector3(f.x, 0, f.z + 0.12); }
    if (!restPos[s + 'MiddleProximal']) { const h = restPos[s + 'Hand'], l = restPos[s + 'LowerArm']; restPos[s + 'MiddleProximal'] = h.clone().add(h.clone().sub(l).multiplyScalar(0.35)); }
  }
  // 脚的俯仰按"放平"对齐：角色静止时的脚（脚踝 → 脚尖骨）俯仰各不相同（高跟鞋的 VRM 约朝下 39 度），我们的骨架脚放平时约朝下 20.6 度
  // （脚踝高 0.061、脚尖高 0.0175、脚长 0.124）。求解时把角色的"静止脚"当成朝下 20.6 度，这样我们的脚放平时角色的脚也是它自己的静止样子，不会翘脚尖
  const FLAT = Math.asin((0.061 - 0.0175) / 0.1236);
  const solveRest = {}; for (const n in restPos) solveRest[n] = restPos[n];
  for (const s of ['left', 'right']) {
    const f = restPos[s + 'Foot'], t = restPos[s + 'Toes'], h = new THREE.Vector3(t.x - f.x, 0, t.z - f.z).normalize(), l = f.distanceTo(t);
    solveRest[s + 'Toes'] = f.clone().addScaledVector(h, l * Math.cos(FLAT)).add(new THREE.Vector3(0, -l * Math.sin(FLAT), 0));
  }
  const restW = new Float64Array(66); POINTS.forEach((n, j) => { const p = solveRest[n]; restW.set([p.x, p.y, p.z], j * 3); });
  const solver = new MotionPose2Rot.Pose2Rot(restW);
  const box = new THREE.Box3().setFromObject(root), sole = box.min.y;
  const leg = restPos.leftUpperLeg.distanceTo(restPos.leftLowerLeg) + restPos.leftLowerLeg.distanceTo(restPos.leftFoot);
  const info = { leg, height: box.max.y - box.min.y, ankle: restPos.leftFoot.y - sole, kind: isVRM ? 'vrm' : 'ubc', meta: vrm ? vrm.meta : null };
  const qw = new THREE.Quaternion(), qp = new THREE.Quaternion();
  // 头发（只用于 UE 式角色）：包里"Origin at 0"的版本是不带骨架的网格，坐标和角色的静止姿势一致。挂在头骨下面，
  // 本地变换 = 静止时头骨世界矩阵的逆，这样静止时原样重合，之后跟着头整体转动
  const headRestInv = H.head.matrixWorld.clone().invert(); let hair = null, hairTok = 0;
  let hairColor = '#4a3426';
  const tint = () => { if (hair) hair.traverse(o => { if (o.isMesh) for (const m of [].concat(o.material)) m.color.set(hairColor); }); };      // 贴图是灰度的（原包靠着色器上色），这里用材质颜色相乘
  function setHairColor(c) { hairColor = c; tint(); const eb = root.getObjectByName('Eyebrows'); if (eb) eb.traverse(o => { if (o.isMesh) for (const m of [].concat(o.material)) m.color.set(c); }); }
  async function setHair(f) {
    const my = ++hairTok; if (hair) { H.head.remove(hair); hair = null; } if (!f || isVRM) return;
    const g = await new GLTFLoader().loadAsync(f); if (my !== hairTok) return;
    const grp = new THREE.Group(); grp.matrixAutoUpdate = false; grp.matrix.copy(headRestInv); grp.add(g.scene);
    g.scene.traverse(o => { if (o.isMesh) o.frustumCulled = false; });
    H.head.add(grp); hair = grp; tint();
  }
  // 手臂外张（度）：整条手臂绕肩往身体外侧转，裙子蓬的角色手臂垂下时不再插进裙子。?armOut=度数 可指定初值，VRM 默认 15，其余 0
  const AQ = parseFloat(new URLSearchParams(location.search).get('armOut'));
  let armOut = Number.isFinite(AQ) ? AQ : (isVRM ? 15 : 0);
  const restLeft = restPos.leftUpperArm.clone().sub(restPos.rightUpperArm).normalize(), qa = new THREE.Quaternion(), ax = new THREE.Vector3();
  const SHRUG = 0;
  function pose(fr) {
    const q = solver.solve(fr);
    const want = {};
    for (const nm in q) { const r = q[nm]; qw.set(r[0], r[1], r[2], r[3]); for (const b of MAP[nm] || [nm]) if (H[b]) want[b] = qw.clone().multiply(restQ[b]); }
    // 锁骨跟着上胸整体转，不按“胸点 → 肩点”的方向另外转：我们骨架的胸点在两肩连线上方（来自 CMU 的颈根），角色的上胸骨起点在肩下面，
    // 两者方向差二十多度，照着转会把角色的肩头压低、收窄几厘米（看着溜肩、脖子长）。SHRUG 是保留多少原来的转法：0 = 完全跟着上胸，肩保持角色自己的样子
    if (q.upperChest) for (const s of ['left', 'right']) {
      const b = s + 'Shoulder'; if (!want[b]) continue;
      const r = q.upperChest, rigid = qw.set(r[0], r[1], r[2], r[3]).clone().multiply(restQ[b]);
      want[b] = SHRUG > 0 ? rigid.slerp(want[b], SHRUG) : rigid;
    }
    if (armOut && want.hips) {                                                // 轴 = 身体"向下"叉乘"向左"（都跟着骨盆转），左臂正转、右臂反转
      const hd = want.hips.clone().multiply(restQ.hips.clone().invert());
      ax.set(0, -1, 0).applyQuaternion(hd).cross(restLeft.clone().applyQuaternion(hd)).normalize();
      for (const [s, sg] of [['left', 1], ['right', -1]]) {
        qa.setFromAxisAngle(ax, sg * armOut * Math.PI / 180);
        for (const b of [s + 'UpperArm', s + 'LowerArm', s + 'Hand']) if (want[b]) want[b].premultiply(qa);
      }
    }
    for (const b of ORDER) {                                                  // 从上往下：本地旋转 = 父骨头世界旋转的逆 × 想要的世界旋转
      const B = H[b]; if (!B || !want[b]) continue; B.parent.updateWorldMatrix(true, false); B.parent.getWorldQuaternion(qp);
      B.quaternion.copy(qp.invert().multiply(want[b])); B.updateMatrixWorld(true);
    }
    // 位置：先把骨盆放在我们的骨盆点，再整体平移，让角色的两个脚踝对上我们的脚踝（贴地的那只权重大，钉脚钉住的就是它），
    // 高度另加"角色脚踝离鞋底"减"我们脚踝离地"（0.061 米），鞋底才落在地面上。骨盆到髋的距离两套骨架不一样，所以不能直接用骨盆点
    const P = H.hips; v.set(fr[0], fr[1], fr[2]);
    P.parent.updateWorldMatrix(true, false); P.position.copy(P.parent.worldToLocal(v.clone())); P.updateMatrixWorld(true);      // worldToLocal 会改动传入的向量
    const fl = H.leftFoot.getWorldPosition(new THREE.Vector3()), frt = H.rightFoot.getWorldPosition(new THREE.Vector3());
    const yl = fr[3 * 3 + 1], yr = fr[7 * 3 + 1], lo = Math.min(yl, yr), wl = Math.exp(-(yl - lo) / 0.03), wr = Math.exp(-(yr - lo) / 0.03), ws = wl + wr;
    const d = new THREE.Vector3(((fr[9] - fl.x) * wl + (fr[21] - frt.x) * wr) / ws, ((yl - fl.y) * wl + (yr - frt.y) * wr) / ws + info.ankle - 0.061, ((fr[11] - fl.z) * wl + (fr[23] - frt.z) * wr) / ws);
    v.add(d); P.position.copy(P.parent.worldToLocal(v.clone())); P.updateMatrixWorld(true);
  }
  // VRM：每帧把规范化骨头抄到真骨头上，跑弹簧骨，眨眼（约每 3.5 秒一次，0.15 秒）
  let last = null, blinkT = 2, jumpGuard = null;
  function vrmUpdate(fr) {
    const now = performance.now() / 1000, dt = last == null ? 1 / 60 : Math.min(now - last, 0.1); last = now;
    const hp = new THREE.Vector3(fr[0], fr[1], fr[2]);
    if ((!jumpGuard || hp.distanceTo(jumpGuard) > 1) && vrm.springBoneManager) { vrm.humanoid.update(); vrm.springBoneManager.reset(); }      // 第一帧、重置人物时瞬移：弹簧骨从当前姿势重新开始，别甩飞
    jumpGuard = hp;
    blinkT -= dt; let b = 0; if (blinkT < 0.15) b = Math.sin(Math.PI * Math.max(blinkT, 0) / 0.15); if (blinkT <= 0) blinkT = 2.5 + Math.random() * 2.5;
    if (vrm.expressionManager) vrm.expressionManager.setValue('blink', b);
    vrm.update(dt);
  }
  // 相机：和 live.html 的 project() 同一套公式（见那里）
  function setCamera(cam, w, h) {
    const { camYaw, pitch, dist, target } = cam, cy = Math.cos(camYaw), sy = Math.sin(camYaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    // 世界（减去 target）→ (x1, y2, z2)；three 的相机坐标 = (-x1, y2, -z2)
    const R = new THREE.Matrix4().set(
      -cy, 0, sy, 0,
      sy * sp, cp, cy * sp, 0,
      -(sy * cp), sp, -(cy * cp), 0,
      0, 0, 0, 1);
    const V = new THREE.Matrix4().multiplyMatrices(new THREE.Matrix4().makeTranslation(0, 0, -dist), R).multiply(new THREE.Matrix4().makeTranslation(-target[0], -target[1], -target[2]));
    camera.matrixWorldInverse.copy(V); camera.matrix.copy(V).invert(); camera.matrixWorld.copy(camera.matrix);
    const f = h * 1.1, n = 0.05, fa = 200;
    camera.projectionMatrix.set(2 * f / w, 0, 0, 0, 0, 2 * f / h, 0.1, 0, 0, 0, -(fa + n) / (fa - n), -2 * fa * n / (fa - n), 0, 0, -1, 0);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  }
  function render(fr, cam) {
    const w = canvas.clientWidth, h = canvas.clientHeight; if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false);
    pose(fr); if (vrm) vrmUpdate(fr); setCamera(cam, w, h); renderer.render(scene, camera);
  }
  function setArmOut(d) { armOut = +d || 0; }
  // 换角色前调用：释放这个角色的几何体、材质、贴图和渲染器自己的缓存（画布和它的 WebGL 上下文留给下一个角色）
  function dispose() {
    if (deepDispose) deepDispose(root);
    else root.traverse(o => { if (!o.isMesh) return; o.geometry.dispose(); for (const m of [].concat(o.material)) { for (const k in m) if (m[k] && m[k].isTexture) m[k].dispose(); m.dispose(); } });
    scene.remove(root); renderer.dispose();
  }
  return { render, info, dispose, bone: H, restW, setHair, setHairColor, vrm, setArmOut, get armOut() { return armOut; } };
}
