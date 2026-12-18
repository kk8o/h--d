// 给导出的模型加"标准站姿"（model.json 的 rest），供 viewer/runtime.js 的"站立由程序接管"用。
// 做法：从起始状态让模型站 6 秒（不接管），取第 2–6 秒里两脚间距最接近 STANCE、动得最少的一帧（局部坐标的关节位置，速度置 0），
// 再由程序把腿摆正：两脚踝左右对称、间距 STANCE，前后在髋的正下方附近（保持原来的平均前后位置），膝盖弯 KNEE 度、朝前，
// 骨盆和上身整体升降到这个腿长对应的高度；两只脚放平（原来脚的俯仰照抄模型，一只脚尖朝下 38 度、另一只 14 度）。
// 旧做法取站满 30 秒的姿势：模型站久了两脚会越分越开（种子 1 到 65 厘米），程序往这个姿势拉，钉脚又按住脚，膝盖就弯下去了。
// 用法: node model/restpose.js <导出目录> ...
const fs = require('fs'), path = require('path'), RT = require(path.join(__dirname, '..', 'viewer', 'runtime.js'));
const STANCE = 0.20, KNEE = 10, FOOT_DROP = 0.061 - 0.0175;
const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b) => a.map((v, i) => v + b[i]), mul = (a, s) => a.map(v => v * s);
const len = a => Math.hypot(...a), norm = a => mul(a, 1 / len(a)), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
for (const dir of process.argv.slice(2)) {
  const f = path.join(dir, 'model.json'), meta = JSON.parse(fs.readFileSync(f, 'utf8')), b = fs.readFileSync(path.join(dir, 'model.bin'));
  delete meta.rest; const H = new RT.Model(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); H.idleTake = false; if (meta.prog) { H.plan = RT.PLAN_NEW; H.glideN = 5; }
  const n = meta.n_j * 3, fps = meta.fps; let best = null, prev = null;
  for (let i = 0; i < 6 * fps; i++) {
    H.step({ speed: 0, heading: H.yaw0, footlock: false });
    const p = Array.from(H.pose.slice(0, n));
    if (prev && i >= 2 * fps) {
      const w = Math.hypot(p[9] - p[21], p[11] - p[23]); let mv = 0; for (let k = 0; k < n; k++) mv += Math.abs(p[k] - prev[k]);
      const score = Math.abs(w - STANCE) * 10 + mv; if (!best || score < best.score) best = { score, p, w, t: i / fps };
    }
    prev = p;
  }
  const r = best.p, P = j => r.slice(j * 3, j * 3 + 3), put = (j, v) => { r[j * 3] = v[0]; r[j * 3 + 1] = v[1]; r[j * 3 + 2] = v[2]; };
  // 局部坐标：x 朝左（左髋 x 大），z 朝前，y 朝上
  const legs = [[1, 2, 3, 4, +1], [5, 6, 7, 8, -1]];
  const L = legs.map(([h, k, a]) => [len(sub(P(k), P(h))), len(sub(P(a), P(k)))]);
  const ankY = (r[3 * 3 + 1] + r[7 * 3 + 1]) / 2, ankZ = (r[3 * 3 + 2] + r[7 * 3 + 2]) / 2, midX = (r[1 * 3] + r[5 * 3]) / 2;
  const hipY = (r[1 * 3 + 1] + r[5 * 3 + 1]) / 2, c = Math.cos(KNEE * Math.PI / 180);
  const reach = legs.map((_, i) => Math.sqrt(L[i][0] ** 2 + L[i][1] ** 2 + 2 * L[i][0] * L[i][1] * c));
  const tgt = legs.map(([h, , , , s]) => [midX + s * STANCE / 2, ankY, ankZ]);
  const dy = Math.min(...legs.map(([h], i) => { const d = sub(tgt[i], P(h)); return tgt[i][1] + Math.sqrt(Math.max(reach[i] ** 2 - d[0] ** 2 - d[2] ** 2, 0)) - r[h * 3 + 1]; }));
  for (let j = 0; j < meta.n_j; j++) if (![2, 3, 4, 6, 7, 8].includes(j)) r[j * 3 + 1] += dy;                 // 骨盆、上身、两髋整体升降
  legs.forEach(([h, k, a, t], i) => {
    const foot = sub(P(t), P(a)), hp = P(h), d = sub(tgt[i], hp), dist = len(d), dh = norm(d), [l1, l2] = L[i];
    const x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), y = Math.sqrt(Math.max(l1 * l1 - x * x, 0));
    let fw = [0, 0, 1]; fw = norm(sub(fw, mul(dh, dot(fw, dh))));
    put(k, add(add(hp, mul(dh, x)), mul(fw, y))); put(a, tgt[i]); const fl = len(foot), dr = Math.min(FOOT_DROP, fl * 0.9);
    put(t, add(tgt[i], [0, -dr, Math.sqrt(fl * fl - dr * dr)]));      // 脚尖朝正前、脚放平（两脚一样：脚尖比脚踝低 FOOT_DROP，即运行时的脚踝高减脚尖高）
  });
  const rest = r.map(v => Math.round(v * 1e6) / 1e6).concat(new Array(H.pose.length - n).fill(0));
  meta.rest = rest; fs.writeFileSync(f, JSON.stringify(meta));
  console.log(dir, `标准站姿：取第 ${best.t.toFixed(1)} 秒（原两脚间距 ${best.w.toFixed(2)} 米），骨盆高 ${rest[1].toFixed(3)} 米（升 ${(dy * 100).toFixed(1)} 厘米），头高 ${rest[13 * 3 + 1].toFixed(3)} 米`);
}
