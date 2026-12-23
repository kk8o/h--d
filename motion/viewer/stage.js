// 角色页「舞台」：角色跟着音乐跳一段舞。动作是 .vrma（VRM 动画），音乐是 .m4a，两者从同一刻开始。
// 页面上先只有按钮；第一次按播放才下载 three.js、角色和这段舞（角色约 3 MB）。
// 音乐和动作同一个时钟：每帧按 audio.currentTime 取动作（动作第 i 帧 = 原视频第 i 帧 = 音乐第 i/30 秒；原视频音视频都从 0 开始、30 帧），所以不会越播越偏。
// 页面里的 #stage 元素带数据：data-vrm-<角色>="文件"，每个 .dance 按钮带 data-vrma、data-audio。
// 多人舞：.dance 按钮带 data-duet="角色1,角色2,…"（从左到右），几个角色用同一段动作、同一个时钟，左右并排站，各自按腿长缩放；
// 可带 data-gap="米"：相邻两人髋部的左右距离，不带时用 DUET_GAP。
// 可带 data-join="秒,秒,…"：每人从第几秒加入（和音乐同一时刻的动作，不是从头跳）；加入前原地等着，提前 JOIN_FADE 秒渐变过去、到加入那一刻正好合上。
// 等待的样子：带 data-idle="起点秒,长度秒" 时循环这段舞里的这一小段（如前奏的原地上下颠，长度取整拍，和音乐不错拍）；不带时停在第 0 帧。
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';

const root = document.getElementById('stage');
const $ = s => root.querySelector(s);
const cv = $('canvas'), audio = $('audio'), playB = $('.play'), seek = $('.seek'), timeEl = $('.time'), msg = $('.msg');
const en = document.documentElement.lang === 'en', T = (zh, e) => en ? e : zh;
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

const IDLE_SEAM = 0.15;                    // 等待动作循环的接缝：每圈最后这么多秒渐变到下一圈开头，首尾姿势不完全一样也不顿
const JOIN_FADE = 0.2;                     // 后加入的人从站姿渐变到舞蹈动作用的时间（秒），渐变在加入那一刻结束
const DUET_GAP = 1.3;                      // 多人舞时相邻两人髋部的左右距离（米）
let renderer, scene, camera, clock, onScreen = true, clipDur = 0, anim = null, animOf = null, actors = [];
const cache = {}, pending = {};            // 下载过的角色：key → 演员（换舞、换人时不重新下载）；pending 是正在下载的，同一个角色不会下两次
let charKey = $('.char[aria-pressed=true]').dataset.char, dance = $('.dance[aria-pressed=true]'), loading = 0, playing = 0, lastT = 0;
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
  // 滚出视口就停止渲染（省电），滚回来再接着画
  new IntersectionObserver(es => { const v = es[es.length - 1].isIntersecting; if (v !== onScreen) { onScreen = v; renderer.setAnimationLoop(v ? frame : null); } }).observe(cv);
}

const dataKey = key => 'vrm' + key[0].toUpperCase() + key.slice(1).replace(/-(\w)/g, (_, c) => c.toUpperCase());
const loadActor = key => cache[key] || (pending[key] ||= loadActor1(key).finally(() => { delete pending[key]; }));
async function loadActor1(key) {
  const vrm = (await loader.loadAsync(root.dataset[dataKey(key)])).userData.vrm;
  VRMUtils.rotateVRM0(vrm);                // 角色面朝 +Z，镜头在 +Z 那边（动作识别时已转成面朝观众）
  vrm.scene.traverse(o => { if (o.isMesh) o.frustumCulled = false; });
  const group = new THREE.Group(); group.add(vrm.scene);
  vrm.scene.updateMatrixWorld(true); vrm.update(0);
  const B = {}, restQ = {};
  for (const n of ['hips', 'leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm']) { B[n] = vrm.humanoid.getNormalizedBoneNode(n); restQ[n] = B[n].getWorldQuaternion(new THREE.Quaternion()); }
  const restLeft = B.leftUpperArm.getWorldPosition(new THREE.Vector3()).sub(B.rightUpperArm.getWorldPosition(new THREE.Vector3())).normalize();
  return (cache[key] = { key, vrm, group, B, restQ, restLeft, armBase: {}, mixer: new THREE.AnimationMixer(vrm.scene), action: null, clip: null });
}

// 换上这一组角色（单人一个，多人按从左到右的顺序）。下载完才换，免得换到一半
// my 是这次请求的编号（ensure 里发的）：等下载的时候用户又点了别的，编号就对不上，这次的结果作废
async function setCast(keys, my) {
  say(T('下载角色…', 'Loading the character…'));
  const list = await Promise.all(keys.map(loadActor));
  if (my !== loading) return false;
  for (const a of actors) if (!list.includes(a)) { stopAction(a); scene.remove(a.group); }
  const gap = +dance.dataset.gap || DUET_GAP;
  list.forEach((a, i) => { a.group.position.x = (i - (list.length - 1) / 2) * gap; scene.add(a.group); a.vrm.springBoneManager?.reset(); });
  actors = list; cam.dist = list.length > 2 ? 4.0 : list.length > 1 ? 5.6 : 4.4;
  // 三人：在 16:9 画面里量过整段 529摇，4.0 米、看向 0.95 米高时头脚和张开的手都在画面 95% 以内；画面更窄时按宽高比退远
  cam.y = list.length > 2 ? 0.95 : 0.85; cam.fit = list.length > 2 ? 16 / 9 : 0;
  return true;
}

function stopAction(a) {
  if (a.stand) { for (const s of [a.stand, a.stand2]) { s.stop(); a.mixer.uncacheAction(s.getClip()); } a.stand = a.stand2 = a.standClip = null; }
  if (!a.action) return; restoreArms(a); a.action.stop(); a.mixer.uncacheAction(a.clip); a.action = a.clip = null; a.d = null;
}
// 舞蹈动作文件里锁骨带着一个固定的上抬（肩头比角色原样高 5–7 厘米，手臂垂着时也在，看着耸肩、脖子短）。播放前把它减掉：
// 取“肩抬得最低的三成帧”的平均旋转当作这个固定偏转，从每一帧的锁骨旋转里除掉；上臂同时补回去，手臂在空间里的方向不变。
// 抬手时锁骨跟着动的那部分还在。
function fixShoulders(clip, vrm) {
  const Q = (v, i) => new THREE.Quaternion(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]);
  for (const [s, sg] of [['left', 1], ['right', -1]]) {
    const track = n => { const b = vrm.humanoid.getNormalizedBoneNode(n); return b && clip.tracks.find(t => t.name === b.name + '.quaternion'); };
    const sh = track(s + 'Shoulder'), ua = track(s + 'UpperArm'); if (!sh || !ua || sh.values.length !== ua.values.length) continue;
    const n = sh.values.length / 4, lat = new THREE.Vector3(), elev = [];
    for (let i = 0; i < n; i++) elev.push([lat.set(sg, 0, 0).applyQuaternion(Q(sh.values, i)).y, i]);      // 锁骨朝外的那根轴抬了多少
    elev.sort((a, b) => a[0] - b[0]);
    const base = Q(sh.values, elev[0][1]), acc = [0, 0, 0, 0], m = Math.max(1, Math.round(n * 0.3));
    for (let k = 0; k < m; k++) { const q = Q(sh.values, elev[k][1]); if (q.dot(base) < 0) q.set(-q.x, -q.y, -q.z, -q.w); acc[0] += q.x; acc[1] += q.y; acc[2] += q.z; acc[3] += q.w; }
    const inv = new THREE.Quaternion(...acc).normalize().invert();
    for (let i = 0; i < n; i++) {
      const q0 = Q(sh.values, i), q1 = q0.clone().multiply(inv);              // 新的锁骨旋转：原来的 × 固定偏转的逆
      const u = q1.clone().invert().multiply(q0).multiply(Q(ua.values, i));   // 上臂：新锁骨的逆 × 原锁骨 × 原上臂，世界方向不变
      q1.toArray(sh.values, i * 4); u.toArray(ua.values, i * 4);
    }
  }
  return clip;
}
async function loadDance(btn, my) {
  if (animOf !== btn) {
    say(T('下载这段舞…', 'Loading the dance…'));
    const an = (await loader.loadAsync(btn.dataset.vrma)).userData.vrmAnimations[0];
    if (my !== loading) return false;
    anim = an; animOf = btn;
  }
  const joins = (btn.dataset.join || '').split(',').map(Number);
  actors.forEach((a, i) => {
    if (a.d === btn) return;
    stopAction(a); a.clip = fixShoulders(createVRMAnimationClip(anim, a.vrm), a.vrm); a.action = a.mixer.clipAction(a.clip); a.action.play(); a.d = btn;
    a.join = joins[i] > 0 ? joins[i] : 0;
    if (a.join) {                          // 同一段舞另外两份，用来放等待的动作（第二份接缝用）
      a.standClip = a.clip.clone(); a.stand = a.mixer.clipAction(a.standClip); a.stand.play();
      a.stand2 = a.mixer.clipAction(a.clip.clone()); a.stand2.play();
    }
    a.idle = (btn.dataset.idle || '').split(',').map(Number);
  });
  clipDur = Math.min(...actors.map(a => a.clip.duration));
  if (audio.src !== new URL(btn.dataset.audio, location.href).href) { audio.src = btn.dataset.audio; audio.load(); }      // 比完整地址：英文页的路径带 ../，只比结尾会每次都当成换了音乐
  return true;
}

// 手臂外张：蓬裙子的角色手臂垂下时会插进裙子，播放时整条手臂绕肩往外转 15°（手臂抬到水平就不加）。和试一试页的 3D 角色相同
const ARM_OUT = 15 * Math.PI / 180;
const hq = new THREE.Quaternion(), aq = new THREE.Quaternion(), wq = new THREE.Quaternion(), pq = new THREE.Quaternion();
function restoreArms(a) { for (const k in a.armBase) a.B[k].quaternion.copy(a.armBase[k]); }
function armOut({ B, restQ, restLeft, armBase }) {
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
  const ready = actors.length && actors.every(a => a.action);
  if (ready) {
    const t = Math.min(audio.currentTime, clipDur - 1e-3), jump = Math.abs(t - lastT) > 0.5;
    for (const a of actors) {
      if (jump) a.vrm.springBoneManager?.reset();      // 跳转、从头再来时弹簧骨复位，头发不会甩飞
      if (a.stand) {
        const w = Math.min(1, Math.max(0, (t - a.join + JOIN_FADE) / JOIN_FADE)); a.action.setEffectiveWeight(w); a.stand.setEffectiveWeight(1 - w);
        const [s0 = 0, len = 0] = a.idle, ti = len > 0 ? s0 + (((t - s0) % len) + len) % len : 0;     // 等待动作在这一刻该放到第几秒
        const b = len > 0 ? Math.min(1, Math.max(0, (ti - (s0 + len - IDLE_SEAM)) / IDLE_SEAM)) : 0;   // 接近一圈末尾时渐变到「下一圈开头之前」
        a.stand.setEffectiveWeight((1 - w) * (1 - b)); a.stand2.setEffectiveWeight((1 - w) * b);
        a.stand.timeScale = t > 0 ? ti / t : 0; a.stand2.timeScale = t > 0 ? Math.max(0, ti - len) / t : 0;   // mixer.setTime(t) 把每个动作放到 t × timeScale
      }
      restoreArms(a); a.mixer.setTime(t); a.group.updateMatrixWorld(true); armOut(a);
    }
    lastT = t;
    if (!seek.matches(':active')) seek.value = String(t / clipDur * 1000);
    timeEl.textContent = `${fmt(t)} / ${fmt(clipDur)}`;
  }
  if (actors.length) {
    const tg = new THREE.Vector3();
    for (const a of actors) { a.vrm.update(dt); tg.add(a.B.hips.getWorldPosition(new THREE.Vector3())); }
    tg.divideScalar(actors.length); tg.y = cam.y;
    const d = cam.dist * Math.max(1, (cam.fit || 0) / camera.aspect);
    camera.position.set(tg.x + Math.sin(cam.yaw) * Math.cos(cam.pitch) * d, tg.y + Math.sin(cam.pitch) * d, tg.z + Math.cos(cam.yaw) * Math.cos(cam.pitch) * d);
    camera.lookAt(tg);
  }
  renderer.render(scene, camera);
}

const say = s => { msg.textContent = s; msg.hidden = !s; };
const castOf = () => dance.dataset.duet ? dance.dataset.duet.split(',') : [charKey];
async function ensure() {
  if (!renderer) { init(); $('.poster').hidden = true; }
  const my = ++loading, keys = castOf();            // 每次请求都发新编号，哪怕这次什么都不用下载：还在路上的旧下载回来时就知道自己过期了
  if (actors.map(a => a.key).join() !== keys.join()) { if (!(await setCast(keys, my))) return false; }
  if (!actors.every(a => a.d === dance)) { if (!(await loadDance(dance, my))) return false; }
  say(''); return true;
}
async function play() {
  const my = ++playing; playB.disabled = true;
  try { if (await ensure()) { if (audio.ended || audio.currentTime >= clipDur - 0.05) audio.currentTime = 0; await audio.play(); } }
  catch (e) {
    if (e.name === 'NotAllowedError') say(T('浏览器拦住了自动播放，请再点一次「播放」', 'The browser blocked playback. Press Play once more'));      // 有的手机浏览器只认紧跟着点击的播放
    else if (e.name !== 'AbortError') say(T('出错了：', 'Something went wrong: ') + e.message);
  }      // 播放中途被暂停、换舞打断不算错
  if (my === playing) playB.disabled = false;
}
const sync = () => { playB.textContent = audio.paused ? T('▶ 播放', '▶ Play') : T('❚❚ 暂停', '❚❚ Pause'); playB.setAttribute('aria-label', audio.paused ? T('播放', 'Play') : T('暂停', 'Pause')); };
audio.addEventListener('play', sync); audio.addEventListener('pause', sync); audio.addEventListener('ended', sync);
playB.onclick = () => (audio.paused ? play() : audio.pause());
seek.oninput = () => { if (clipDur) audio.currentTime = seek.value / 1000 * clipDur; };
const pick = (sel, btn) => root.querySelectorAll(sel).forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
const charGrp = $('.char')?.closest('.grp');
const showChars = () => { if (charGrp) charGrp.style.display = dance.dataset.duet ? 'none' : ''; };    // 多人舞的角色是定的，不用选
root.querySelectorAll('.dance').forEach(b => b.onclick = () => {
  pick('.dance', b); dance = b; audio.pause(); audio.currentTime = 0; showChars();
  root.querySelectorAll('.credit').forEach(c => c.hidden = c.dataset.for !== b.dataset.id); play();
});
root.querySelectorAll('.char').forEach(b => b.onclick = () => { pick('.char', b); charKey = b.dataset.char; if (renderer) play(); });
showChars();

// 拖动转镜头；滚轮或双指缩放。画布在页面中间，不能拦住页面滚动：
//   · 触屏：画布只接左右拖动（样式里 touch-action: pan-y），上下划还是滚页面；
//   · 滚轮：点过画面之后才缩放，鼠标移出画布就交还给页面。
const pts = new Map(); let pinch = 0, armed = false;
const clampD = d => Math.max(2, Math.min(9, d));
cv.addEventListener('pointerdown', e => { pts.set(e.pointerId, [e.clientX, e.clientY]); pinch = 0; armed = true; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => {
  const p = pts.get(e.pointerId); if (!p) return;
  if (pts.size === 1) { cam.yaw -= (e.clientX - p[0]) * 0.008; cam.pitch = Math.max(-0.2, Math.min(1.2, cam.pitch + (e.clientY - p[1]) * 0.006)); }
  pts.set(e.pointerId, [e.clientX, e.clientY]);
  if (pts.size === 2) { const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch && d > 1) cam.dist = clampD(cam.dist * pinch / d); pinch = d; }
});
const up = e => { pts.delete(e.pointerId); pinch = 0; };
cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
cv.addEventListener('pointerleave', () => { if (!pts.size) armed = false; });
cv.addEventListener('wheel', e => { if (!armed) return; e.preventDefault(); cam.dist = clampD(cam.dist * Math.exp(e.deltaY * 0.001)); }, { passive: false });
sync();
