// 3D 外壳（试验）：把模型 + 程序给出的 22 个关节位置，换成骨头旋转（pose2rot.js），驱动一个蒙皮角色（glTF）。
// 只在本地用：three.js 在 viewer/lib/three/，角色在 viewer/assets/ubc/（Quaternius Universal Base Characters 免费版，CC0）。
// live.html 每画一帧调用 window.__shell(fr)；相机和 2D 画面完全一致（同样的投影公式），所以地面网格、路线仍由 2D 画布画在下面。
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const MAP = {                // 我们的骨头 → 角色的骨头（世界旋转相同）
  hips: ['pelvis'], spine: ['spine_01'], chest: ['spine_02'], upperChest: ['spine_03'], head: ['neck_01', 'Head'],
  leftShoulder: ['clavicle_l'], leftUpperArm: ['upperarm_l'], leftLowerArm: ['lowerarm_l'], leftHand: ['hand_l'],
  rightShoulder: ['clavicle_r'], rightUpperArm: ['upperarm_r'], rightLowerArm: ['lowerarm_r'], rightHand: ['hand_r'],
  leftUpperLeg: ['thigh_l'], leftLowerLeg: ['calf_l'], leftFoot: ['foot_l'], rightUpperLeg: ['thigh_r'], rightLowerLeg: ['calf_r'], rightFoot: ['foot_r'],
};
const ORDER = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head', 'clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'clavicle_r', 'upperarm_r', 'lowerarm_r', 'hand_r', 'thigh_l', 'calf_l', 'foot_l', 'thigh_r', 'calf_r', 'foot_r'];
// 角色骨头的起点 → 我们的 22 个点（静止姿势用）
const POINTS = { 0: 'pelvis', 1: 'thigh_l', 2: 'calf_l', 3: 'foot_l', 4: 'ball_l', 5: 'thigh_r', 6: 'calf_r', 7: 'foot_r', 8: 'ball_r', 9: 'spine_01', 10: 'spine_02', 11: 'spine_03',
  12: 'neck_01', 13: 'Head', 14: 'upperarm_l', 15: 'lowerarm_l', 16: 'hand_l', 17: 'middle_01_l', 18: 'upperarm_r', 19: 'lowerarm_r', 20: 'hand_r', 21: 'middle_01_r' };

export async function makeShell(canvas, file) {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setPixelRatio(1); renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(2, 4, 3); scene.add(sun);
  const camera = new THREE.PerspectiveCamera(); camera.matrixAutoUpdate = false;
  const gltf = await new GLTFLoader().loadAsync(file);
  const root = gltf.scene; scene.add(root); root.updateMatrixWorld(true);
  const bone = {}; root.traverse(o => { if (o.isBone) bone[o.name] = o; if (o.isMesh) o.frustumCulled = false; });
  // 静止姿势：各骨头的世界位置、世界旋转；脚底（网格最低点）
  const restPos = {}, restQ = {}, v = new THREE.Vector3();
  for (const n in bone) { restPos[n] = bone[n].getWorldPosition(new THREE.Vector3()); restQ[n] = bone[n].getWorldQuaternion(new THREE.Quaternion()); }
  const restW = new Float64Array(66); for (const j in POINTS) { const p = restPos[POINTS[j]]; restW.set([p.x, p.y, p.z], j * 3); }
  const solver = new MotionPose2Rot.Pose2Rot(restW);
  const box = new THREE.Box3().setFromObject(root), sole = box.min.y;
  const leg = restPos.thigh_l.distanceTo(restPos.calf_l) + restPos.calf_l.distanceTo(restPos.foot_l);
  const info = { leg, height: box.max.y - box.min.y, ankle: restPos.foot_l.y - sole };
  const qw = new THREE.Quaternion(), qp = new THREE.Quaternion();
  // 头发：包里"Origin at 0"的版本是不带骨架的网格，坐标和角色的静止姿势一致。挂在 Head 骨头下面，
  // 本地变换 = 静止时 Head 世界矩阵的逆，这样静止时原样重合，之后跟着头整体转动
  const headRestInv = bone.Head.matrixWorld.clone().invert(), loader = new GLTFLoader(); let hair = null, hairTok = 0;
  let hairColor = '#4a3426';
  const tint = () => { if (hair) hair.traverse(o => { if (o.isMesh) for (const m of [].concat(o.material)) m.color.set(hairColor); }); };      // 贴图是灰度的（原包靠着色器上色），这里用材质颜色相乘
  function setHairColor(c) { hairColor = c; tint(); const eb = root.getObjectByName('Eyebrows'); if (eb) eb.traverse(o => { if (o.isMesh) for (const m of [].concat(o.material)) m.color.set(c); }); }
  async function setHair(f) {
    const my = ++hairTok; if (hair) { bone.Head.remove(hair); hair = null; } if (!f) return;
    const g = await loader.loadAsync(f); if (my !== hairTok) return;
    const grp = new THREE.Group(); grp.matrixAutoUpdate = false; grp.matrix.copy(headRestInv); grp.add(g.scene);
    g.scene.traverse(o => { if (o.isMesh) o.frustumCulled = false; });
    bone.Head.add(grp); hair = grp; tint();
  }
  function pose(fr) {
    const q = solver.solve(fr);
    const want = {};
    for (const nm in MAP) { const r = q[nm]; qw.set(r[0], r[1], r[2], r[3]); for (const b of MAP[nm]) want[b] = qw.clone().multiply(restQ[b]); }
    for (const b of ORDER) {                                                  // 从上往下：本地旋转 = 父骨头世界旋转的逆 × 想要的世界旋转
      const B = bone[b]; if (!B) continue; B.parent.updateWorldMatrix(true, false); B.parent.getWorldQuaternion(qp);
      B.quaternion.copy(qp.invert().multiply(want[b])); B.updateMatrixWorld(true);
    }
    // 位置：先把骨盆放在我们的骨盆点，再整体平移，让角色的两个脚踝对上我们的脚踝（贴地的那只权重大，钉脚钉住的就是它），
    // 高度另加"角色脚踝离鞋底"减"我们脚踝离地"（0.061 米），鞋底才落在地面上。骨盆到髋的距离两套骨架不一样，所以不能直接用骨盆点
    const P = bone.pelvis; v.set(fr[0], fr[1], fr[2]);
    P.parent.updateWorldMatrix(true, false); P.position.copy(P.parent.worldToLocal(v.clone())); P.updateMatrixWorld(true);      // worldToLocal 会改动传入的向量
    const fl = bone.foot_l.getWorldPosition(new THREE.Vector3()), frt = bone.foot_r.getWorldPosition(new THREE.Vector3());
    const yl = fr[3 * 3 + 1], yr = fr[7 * 3 + 1], lo = Math.min(yl, yr), wl = Math.exp(-(yl - lo) / 0.03), wr = Math.exp(-(yr - lo) / 0.03), ws = wl + wr;
    const d = new THREE.Vector3(((fr[9] - fl.x) * wl + (fr[21] - frt.x) * wr) / ws, ((yl - fl.y) * wl + (yr - frt.y) * wr) / ws + info.ankle - 0.061, ((fr[11] - fl.z) * wl + (fr[23] - frt.z) * wr) / ws);
    v.add(d); P.position.copy(P.parent.worldToLocal(v.clone())); P.updateMatrixWorld(true);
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
    // 第三行：-z2 = -(z1 cp - y sp + dist) = -(x sy + z cy) cp + y sp - dist
    const V = new THREE.Matrix4().multiplyMatrices(new THREE.Matrix4().makeTranslation(0, 0, -dist), R).multiply(new THREE.Matrix4().makeTranslation(-target[0], -target[1], -target[2]));
    camera.matrixWorldInverse.copy(V); camera.matrix.copy(V).invert(); camera.matrixWorld.copy(camera.matrix);
    const f = h * 1.1, n = 0.05, fa = 200;
    camera.projectionMatrix.set(2 * f / w, 0, 0, 0, 0, 2 * f / h, 0.1, 0, 0, 0, -(fa + n) / (fa - n), -2 * fa * n / (fa - n), 0, 0, -1, 0);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  }
  function render(fr, cam) {
    const w = canvas.clientWidth, h = canvas.clientHeight; if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false);
    pose(fr); setCamera(cam, w, h); renderer.render(scene, camera);
  }
  return { render, info, bone, restW, setHair, setHairColor };
}
