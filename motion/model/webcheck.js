// 与 model/webcheck.py 配套：用 viewer/runtime.js 按同样的指令重跑，逐帧比较关节的世界坐标。
// 用法: node model/webcheck.js <导出目录（含 model.json、model.bin）> <webcheck.py 写出的 json>
const fs = require('fs'), path = require('path');
const RT = require(path.join(__dirname, '..', 'viewer', 'runtime.js'));
RT.WASM = false;            // 和 Python 逐帧比：用纯 JS 的矩阵乘法（WASM 版输入量化成 16 位，结果差约千分之三）
const dir = process.argv[2], cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const meta = JSON.parse(fs.readFileSync(path.join(dir, 'model.json'), 'utf8')), b = fs.readFileSync(path.join(dir, 'model.bin'));
const buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const jf = path.join(dir, '..', 'jumps.json'), clips = fs.existsSync(jf) ? JSON.parse(fs.readFileSync(jf, 'utf8')) : {};      // “播真人片段”用的片段（model/export_jumps.py）
let worst = 0;
for (const c of cases) {
  const H = new RT.Model(meta, buf); H.standLock = false; H.jumpTiming = 'step'; H.idleTake = false; H.landSoft = false; H.kneeSteady = 0; H.standFlat = false; H.speedGap = false; if (c.plan) H.plan = RT.PLAN_NEW; if (!c.rules) H.rules = false; if (c.glide) H.glideN = c.glide;      // 与 Python 比：用原来的起跳时机，站立不由程序接管
  let mx = 0, at = 0, sw = 0, feet = [];
  for (let i = 0; i < c.frames.length; i++) {
    let speed = 0, gait = 0; for (const [t, v, g] of c.sched) if (i / 30 >= t) { speed = v; gait = g; }
    if (c.jump && i === Math.round(c.jump.t * 30) && !H.jump(c.jump.air === 'run' ? { run: true } : { air: c.jump.air, tf: c.jump.tf, tp: c.jump.tp, d: c.jump.d, clip: clips[c.jump.clip] })) console.log('  跳的请求被拒绝');
    const W = H.step({ speed, heading: H.yaw0, move: H.yaw0, gait, footlock: false }), F = c.frames[i];
    for (let k = 0; k < 66; k++) { const e = Math.abs(W[k] - F[k]); if (!(e <= mx)) { mx = isNaN(e) ? Infinity : e; at = i; } }      // NaN 记成无穷大，免得算出来是 NaN 也被当成一致
    if (meta.lead && H.lead.val !== sw) { sw = H.lead.val; if (sw) feet.push((i / 30).toFixed(2) + '秒' + (sw > 0 ? '左' : '右')); }
  }
  worst = Math.max(worst, mx);
  console.log(`${c.name}：${c.frames.length} 帧，关节位置最大相差 ${(mx * 100).toFixed(3)} 厘米（第 ${at} 帧）${feet.length ? '；先迈脚 ' + feet.join(' ') : ''}`);
}
console.log('全部场景最大相差', (worst * 100).toFixed(3), '厘米');
