// 角色页「舞台」：角色跟着音乐跳一段舞。动作是 .vrma（VRM 动画），音乐是 .m4a，两者从同一刻开始。
// 页面上先只有按钮；第一次按播放才下载 three.js、角色和这段舞（角色约 3 MB）。
// 音乐和动作同一个时钟：每帧按 audio.currentTime 取动作（动作第 i 帧 = 原视频第 i 帧 = 音乐第 i/30 秒；原视频音视频都从 0 开始、30 帧），所以不会越播越偏。
// 页面里的 #stage 元素带数据：data-vrm-<角色>="文件"，每个 .dance 按钮带 data-vrma、data-audio。
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';

const root = document.getElementById('stage');
const $ = s => root.querySelector(s);
const cv = $('canvas'), audio = $('audio'), playB = $('.play'), seek = $('.seek'), timeEl = $('.time'), msg = $('.msg');
const en = document.documentElement.lang === 'en', T = (zh, e) => en ? e : zh;
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

let renderer, scene, camera, clock, vrm = null, mixer = null, action = null, clipDur = 0, B = {}, restQ = {}, restLeft = null;
let charKey = $('.char[aria-pressed=true]').dataset.char, dance = $('.dance[aria-pressed=true]'), loading = 0, lastT = 0;
const cam = { yaw: 0, pitch: 0.12, dist: 4.4, y: 0.85 };
const loader = new GLTFLoader(); loader.register(p => new VRMLoaderPlugin(p)); loader.register(p => new VRMAnimationLoaderPlugin(p));

function init() {
  renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio)); renderer.outputColorSpace = THREE.SRGBColorSpace;
  scene = new THREE.Scene(); camera = new THREE.PerspectiveCamera(30, 1, 0.05, 100); clock = new THREE.Clock();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(2, 4, 3); scene.add(sun);
  scene.add(new THREE.GridHelper(8, 16, 0x555555, 0x2a2a2a));
  renderer.setAnimationLoop(frame);
}

async function loadChar(key) {
  const my = ++loading; say(T('下载角色…', 'Loading the character…'));
  const v = (await loader.loadAsync(root.dataset['vrm' + key[0].toUpperCase() + key.slice(1).replace(/-(\w)/g, (_, c) => c.toUpperCase())])).userData.vrm;
  if (my !== loading) return false;
  if (vrm) { scene.remove(vrm.scene); VRMUtils.deepDispose(vrm.scene); }
  vrm = v; VRMUtils.rotateVRM0(vrm); scene.add(vrm.scene);   // 角色面朝 +Z，镜头在 +Z 那边（动作识别时已转成面朝观众）
  vrm.scene.traverse(o => { if (o.isMesh) o.frustumCulled = false; });
  vrm.scene.updateMatrixWorld(true); vrm.update(0);
  B = {}; restQ = {};
  for (const n of ['hips', 'leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm']) { B[n] = vrm.humanoid.getNormalizedBoneNode(n); restQ[n] = B[n].getWorldQuaternion(new THREE.Quaternion()); }
  restLeft = B.leftUpperArm.getWorldPosition(new THREE.Vector3()).sub(B.rightUpperArm.getWorldPosition(new THREE.Vector3())).normalize();
  mixer = new THREE.AnimationMixer(vrm.scene); action = null;
  return true;
}

async function loadDance(btn) {
  const my = ++loading; say(T('下载这段舞…', 'Loading the dance…'));
  const anim = (await loader.loadAsync(btn.dataset.vrma)).userData.vrmAnimations[0];
  if (my !== loading) return false;
  if (action) { restoreArms(); action.stop(); mixer.uncacheAction(action.getClip()); }
  const clip = createVRMAnimationClip(anim, vrm); action = mixer.clipAction(clip); action.play(); clipDur = clip.duration;
  if (!audio.src.endsWith(btn.dataset.audio)) { audio.src = btn.dataset.audio; audio.load(); }
  return true;
}

// 手臂外张：蓬裙子的角色手臂垂下时会插进裙子，播放时整条手臂绕肩往外转 15°（手臂抬到水平就不加）。和试一试页的 3D 角色相同
const ARM_OUT = 15 * Math.PI / 180, armBase = {};
const hq = new THREE.Quaternion(), aq = new THREE.Quaternion(), wq = new THREE.Quaternion(), pq = new THREE.Quaternion();
function restoreArms() { for (const k in armBase) B[k].quaternion.copy(armBase[k]); }
function armOut() {
  for (const s of ['left', 'right']) (armBase[s + 'UpperArm'] ||= new THREE.Quaternion()).copy(B[s + 'UpperArm'].quaternion);
  B.hips.getWorldQuaternion(hq).multiply(restQ.hips.clone().invert());
  const down = new THREE.Vector3(0, -1, 0).applyQuaternion(hq), ax = down.clone().cross(restLeft.clone().applyQuaternion(hq)).normalize();
  for (const [s, sg] of [['left', 1], ['right', -1]]) {
    const N = B[s + 'UpperArm'], dir = B[s + 'LowerArm'].getWorldPosition(new THREE.Vector3()).sub(N.getWorldPosition(new THREE.Vector3())).normalize();
    const x = Math.min(1, Math.max(0, dir.dot(down) / 0.6)), w = x * x * (3 - 2 * x); if (w <= 0) continue;
    aq.setFromAxisAngle(ax, sg * w * ARM_OUT); N.getWorldQuaternion(wq); N.parent.getWorldQuaternion(pq);
    N.quaternion.copy(pq.invert().multiply(aq.multiply(wq))); N.updateMatrixWorld(true);
  }
}

function frame() {
  const dt = Math.min(clock.getDelta(), 0.1), w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * renderer.getPixelRatio()) || cv.height !== Math.round(h * renderer.getPixelRatio())) { renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
  if (vrm && action) {
    const t = Math.min(audio.currentTime, clipDur - 1e-3);
    if (Math.abs(t - lastT) > 0.5) vrm.springBoneManager?.reset();      // 跳转、从头再来时弹簧骨复位，头发不会甩飞
    restoreArms(); mixer.setTime(t); vrm.scene.updateMatrixWorld(true); armOut(); lastT = t;
    if (!seek.matches(':active')) seek.value = String(t / clipDur * 1000);
    timeEl.textContent = `${fmt(t)} / ${fmt(clipDur)}`;
  }
  if (vrm) {
    vrm.update(dt);
    const hp = B.hips.getWorldPosition(new THREE.Vector3()), tg = new THREE.Vector3(hp.x, cam.y, hp.z);
    camera.position.set(tg.x + Math.sin(cam.yaw) * Math.cos(cam.pitch) * cam.dist, tg.y + Math.sin(cam.pitch) * cam.dist, tg.z + Math.cos(cam.yaw) * Math.cos(cam.pitch) * cam.dist);
    camera.lookAt(tg);
  }
  renderer.render(scene, camera);
}

const say = s => { msg.textContent = s; msg.hidden = !s; };
async function ensure() {
  if (!renderer) { init(); $('.poster').hidden = true; }
  if (!vrm || vrm.__key !== charKey) { if (!(await loadChar(charKey))) return false; vrm.__key = charKey; action = null; }
  if (!action || action.__d !== dance) { if (!(await loadDance(dance))) return false; action.__d = dance; }
  say(''); return true;
}
async function play() {
  playB.disabled = true;
  try { if (await ensure()) { if (audio.ended || audio.currentTime >= clipDur - 0.05) audio.currentTime = 0; await audio.play(); } }
  catch (e) { if (e.name !== 'AbortError') say(T('出错了：', 'Something went wrong: ') + e.message); }      // 播放中途被暂停、换舞打断不算错
  playB.disabled = false;
}
const sync = () => { playB.textContent = audio.paused ? T('▶ 播放', '▶ Play') : T('❚❚ 暂停', '❚❚ Pause'); playB.setAttribute('aria-label', audio.paused ? T('播放', 'Play') : T('暂停', 'Pause')); };
audio.addEventListener('play', sync); audio.addEventListener('pause', sync); audio.addEventListener('ended', sync);
playB.onclick = () => (audio.paused ? play() : audio.pause());
seek.oninput = () => { if (clipDur) audio.currentTime = seek.value / 1000 * clipDur; };
const pick = (sel, btn) => root.querySelectorAll(sel).forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
root.querySelectorAll('.dance').forEach(b => b.onclick = () => {
  pick('.dance', b); dance = b; audio.pause(); audio.currentTime = 0;
  root.querySelectorAll('.credit').forEach(c => c.hidden = c.dataset.for !== b.dataset.id); play();
});
root.querySelectorAll('.char').forEach(b => b.onclick = () => { pick('.char', b); charKey = b.dataset.char; if (renderer) play(); });

// 拖动转镜头，滚轮/双指缩放
let drag = null;
cv.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, yaw: cam.yaw, pitch: cam.pitch }; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => { if (!drag) return; cam.yaw = drag.yaw - (e.clientX - drag.x) * 0.008; cam.pitch = Math.max(-0.2, Math.min(1.2, drag.pitch + (e.clientY - drag.y) * 0.006)); });
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('wheel', e => { e.preventDefault(); cam.dist = Math.max(2, Math.min(9, cam.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
sync();
