// 给导出的模型加"标准站姿"（model.json 的 rest），供 viewer/runtime.js 的"站立由程序接管"用。
// 做法：从起始状态让模型站 30 秒（不接管），取最后的姿态（局部坐标的关节位置），速度置 0。
// 用法: node model/restpose.js <导出目录> ...
const fs = require('fs'), path = require('path'), RT = require(path.join(__dirname, '..', 'viewer', 'runtime.js'));
for (const dir of process.argv.slice(2)) {
  const f = path.join(dir, 'model.json'), meta = JSON.parse(fs.readFileSync(f, 'utf8')), b = fs.readFileSync(path.join(dir, 'model.bin'));
  delete meta.rest; const H = new RT.Model(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); H.idleTake = false; if (meta.prog) { H.plan = RT.PLAN_NEW; H.glideN = 5; }
  for (let i = 0; i < 30 * meta.fps; i++) H.step({ speed: 0, heading: H.yaw0, footlock: true });
  const n = meta.n_j * 3, rest = Array.from(H.pose, (v, i) => (i < n ? Math.round(v * 1e6) / 1e6 : 0));
  meta.rest = rest; fs.writeFileSync(f, JSON.stringify(meta));
  console.log(dir, '标准站姿：骨盆高', rest[1].toFixed(3), '米，头高', rest[13 * 3 + 1].toFixed(3), '米');
}
