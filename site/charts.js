// 站内图表：按容器实际宽度画 SVG，带悬停读数、图例和可展开的数据表。数字全部来自 data.json。
(() => {
  const NS = 'http://www.w3.org/2000/svg';

  // ---- 英文版：页面 <html lang="en"> 时，把图表里的文字换成英文。中文是原文，这里只是对照表 ----
  const EN = document.documentElement.lang === 'en';
  const DICT = {
    '看数字': 'Show the numbers', '（数据表）': ' (data table)', '图表数据加载失败，请刷新重试。': 'Could not load chart data. Please reload.',
    '已复制': 'Copied', '复制失败，请手动选中': 'Copy failed. Please select the text manually.',
    '训练过程中的验证误差': 'Validation error during training',
    '同一批没见过的片段，两种考法：每一步都把真实的上一帧姿态喂给它（给标准答案），或让它拿自己的输出接着往下走 3 秒（自己接自己）。越低越好。': 'The same held-out clips, tested two ways: feed it the true previous pose at every step (teacher-forced), or let it carry on from its own output for 3 seconds (free-running). Lower is better.',
    '训练步数': 'Training step', '归一化后的均方误差': 'Normalized mean squared error', '逐步改成自己接自己': 'Gradually switched to its own output',
    '自己接自己': 'Free-running', '给标准答案': 'Teacher-forced',
    '只会"给标准答案"的模型一旦自己接自己就崩（第 1000 步：0.05 对 1.34）。训练中途逐步把输入换成它自己的输出后，两条线才靠拢。给标准答案的误差反而略升，是因为模型不再只为那一种考法优化。': 'A model that has only seen teacher forcing falls apart as soon as it runs on its own output (step 1000: 0.05 vs 1.34). The two lines only come together once training gradually swaps its input for its own output. The teacher-forced error rises a little because the model is no longer optimized for that test alone.',
    '步数': 'Step', '自接比例': 'Own-output ratio', '用时（秒）': 'Time (s)',
    '走路': 'Walking', '跑步': 'Running', '模型原始输出': 'Raw model output', '钉脚之后': 'After foot locking', '真实动捕数据': 'Real mocap data',
    '脚着地时还在滑多快': 'How fast the foot still slides while on the ground',
    '模型自己判断"脚着地"的那些帧里，脚在地面上的平均移动速度（米/秒）。理想值不是 0：真实数据的着地标注本身就带一点滑动。': 'Average speed of the foot over the ground (m/s) in the frames where the model itself says the foot is in contact. The ideal is not 0: the contact labels in the real data include a little sliding too.',
    '米/秒': 'm/s', '厘米/秒': 'cm/s', '步/秒': 'steps/s', '厘米': 'cm', '分钟': 'min',
    '钉脚之后，走路和跑步都和真实数据差不多。上一版模型的跑步是 0.28，是真实数据的两倍多。': 'After foot locking, both walking and running are about the same as the real data. The previous model was at 0.28 for running, more than twice the real data.',
    '十次里的中位数': 'Median of ten trials', '十次里最差的一次': 'Worst of ten trials', '修之前': 'Before the fix', '修之后': 'After the fix',
    '站着不动时的漂移': 'Drift while standing still',
    '走一段后把指令速度设为 0，量站定后人物的平移速度（厘米/秒）。关掉"站定锁"测的，量的是模型本身。': 'Walk for a while, set the commanded speed to 0, then measure how fast the figure keeps sliding once it has stopped (cm/s). Measured with the stand lock off, so this is the model itself.',
    '修法是换一种对站立更敏感的损失，并让站立片段在训练里被抽到的次数变多，在原模型上再训练 2500 步。': 'The fix: a loss that is more sensitive to standing, standing clips sampled more often, and 2,500 more training steps on top of the original model.',
    '数据里的人走多快、迈多密': 'How fast people in the data move, and how often they step',
    '训练数据中匀速直行时的典型步频（步/秒，中位数），按速度分档。生成时没指定步频就按这两条线取。': 'Typical cadence (steps/s, median) for steady straight-line motion in the training data, binned by speed. When no cadence is given at run time, it is read off these two lines.',
    '速度（米/秒）': 'Speed (m/s)', '走': 'Walk', '跑': 'Run',
    '1.4–1.8 米/秒这一段走和跑都存在，步频却差出一截。只告诉模型速度，它不知道该用哪一种，所以走/跑和步频都得作为输入明说。': 'Between 1.4 and 1.8 m/s both walking and running exist, at clearly different cadences. Given only a speed, the model cannot tell which one is wanted, so walk/run and cadence both have to be explicit inputs.',
    '训练数据有多少': 'How much training data there is', '来源 · 步态': 'Source · gait', '片段数': 'Clips',
    'CMU 的跑步只有 3.6 分钟，而且大多不到 3 秒。这是跑步比走路难训的直接原因，训练时跑步片段被抽到的权重调高到 8 倍。': 'CMU has only 3.6 minutes of running, most clips under 3 seconds. That is the direct reason running is harder to train than walking. Running clips are sampled with 8× weight during training.',
    '隐藏层 512，原始': 'Hidden size 512, float32', '512 + 8 位量化': '512 + 8-bit quantization', '256 + 8 位量化': '256 + 8-bit quantization', '128 + 8 位量化': '128 + 8-bit quantization', '线上在用': 'live',
    '模型文件大小': 'Model file size', '浏览器要下载的权重文件。蓝色是线上在用的。': 'The weight file the browser downloads. Blue is the one in use.', '方案': 'Variant',
    '线上在用（两段训练）': 'Live (two-stage training)', '512 一次训完': '512 trained in one go', '种子 0': 'seed 0', '种子 1': 'seed 1', '种子 2': 'seed 2',
    '两段式·第一段': 'two-stage, stage 1', '两段式·第二段': 'two-stage, stage 2', '老师 + 0.3 真实数据': 'teacher + 0.3 real data', '只学老师': 'teacher only',
    '微调：只学数据': 'fine-tune: data only', '微调：继续跟老师': 'fine-tune: keep the teacher', '128 直接训练': '128 trained directly',
    '256 直接训练\n0.97 MB': '256 direct\n0.97 MB', '256 蒸馏\n0.97 MB': '256 distilled\n0.97 MB', '256 蒸馏后微调\n0.97 MB': '256 distilled + fine-tuned\n0.97 MB',
    '256 直接训练': '256 direct', '256 蒸馏': '256 distilled', '256 蒸馏后微调': '256 distilled + fine-tuned',
    '模型越小，慢走的步子越碎': 'The smaller the model, the shorter its slow-walk steps', '线上模型': 'Live model',
    '直接训练的 256 五次都落在 48–50 厘米。让 512 当老师教它（蒸馏）能回到 57，但站立变差；再微调修站立，步幅又退回 53–55。128 的步幅没掉，但它在别的指标上坏了（见下表）。': 'All five directly trained 256 runs land at 48–50 cm. With the 512 model as a teacher (distillation) it gets back to 57, but standing gets worse; fine-tuning to fix standing drops the stride back to 53–55. The 128 model keeps its stride but breaks on other metrics (see the table below).',
    '训练': 'Training run', '慢走步幅（厘米）': 'Slow-walk stride length (cm)',
  };
  const RULES = [
    [/^第 (\d+) 步$/, m => `step ${m[1]}`], [/^([\d.]+) 米\/秒$/, m => `${m[1]} m/s`], [/^(\d+) 个片段$/, m => `${m[1]} clips`],
    [/^一共 ([\d.]+) 小时、(\d+) 个片段，30 帧\/秒。按来源和步态分。$/, m => `${m[1]} hours and ${m[2]} clips in total, at 30 frames per second. Split by source and gait.`],
    [/^以 0\.6 米\/秒慢走时的平均步幅（厘米）。每个点是一次独立训练，全部做了 8 位量化。灰色横线是线上模型（([\d.]+) 厘米）。$/, m => `Average stride length (cm) when walking slowly at 0.6 m/s. Each dot is one independent training run, all 8-bit quantized. The grey line is the live model (${m[1]} cm).`],
  ];
  const tx = s => {
    if (!EN || typeof s !== 'string') return s;
    if (DICT[s] != null) return DICT[s];
    for (const [re, f] of RULES) { const m = s.match(re); if (m) return f(m); }
    if (s.includes(' · ')) return s.split(' · ').map(tx).join(' · ');
    return s;
  };
  const deep = o => Array.isArray(o) ? o.map(deep) : typeof o === 'function' ? (...a) => tx(o(...a)) : o && typeof o === 'object' ? Object.fromEntries(Object.entries(o).map(([k, v]) => [k, deep(v)])) : tx(o);
  const C = { s1: '#338ced', s2: '#e76624', s3: '#00a888', ref: '#8a8a8a', grid: '#222222', axis: '#3a3a3a', bg: '#0c0c0c', mute: '#5a5a5a' };
  const el = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
  const h = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d) => v == null ? '—' : (d != null ? v.toFixed(d) : (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)));
  function ticks(max, n = 5) {
    const raw = max / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = [1, 2, 2.5, 5, 10].find(m => m * p >= raw) * p;
    const out = []; for (let v = 0; v <= max + 1e-9; v += m) out.push(+v.toFixed(10)); return out;
  }
  function tipFor(plot) {
    const tip = h('div', 'tip'); plot.append(tip);
    return {
      show(x, y, rows) {
        tip.replaceChildren();
        rows.forEach((r, i) => {
          if (i) tip.append(document.createElement('br'));
          if (r.color) { const k = document.createElement('i'); k.style.background = r.color; tip.append(k); }
          const b = document.createElement('b'); b.textContent = r.value; tip.append(b);
          if (r.label) { const s = document.createElement('span'); s.textContent = ' ' + r.label; tip.append(s); }
        });
        tip.style.opacity = 1;
        const w = tip.offsetWidth, pw = plot.clientWidth;
        tip.style.left = Math.max(4, Math.min(pw - w - 4, x + 12)) + 'px'; tip.style.top = Math.max(0, y - tip.offsetHeight - 8) + 'px';
      },
      hide() { tip.style.opacity = 0; },
    };
  }
  function frame(fig, spec) {
    fig.replaceChildren();
    const head = h('header'); head.append(h('h3', '', spec.title)); if (spec.sub) head.append(h('p', '', spec.sub)); fig.append(head);
    if (spec.legend && spec.legend.length > 1) {
      const lg = h('div', 'legend');
      for (const s of spec.legend) { const it = h('span'); const sw = h('i', s.line ? 'ln' : ''); sw.style.background = s.color; it.append(sw, document.createTextNode(s.name)); lg.append(it); }
      fig.append(lg);
    }
    const plot = h('div', 'plot'); fig.append(plot);
    if (spec.caption) fig.append(h('figcaption', '', spec.caption));
    if (spec.table) {
      const det = h('details'); det.append(h('summary', '', tx('看数字')));
      const wrap = h('div', 'table-wrap'); wrap.tabIndex = 0; wrap.setAttribute('role', 'region'); wrap.setAttribute('aria-label', spec.title + tx('（数据表）'));
      const t = h('table'), th = h('thead'), tr = h('tr');
      spec.table.head.forEach((c, i) => { const x = h('th', i ? 'num' : '', c); tr.append(x); }); th.append(tr); t.append(th);
      const tb = h('tbody');
      for (const row of spec.table.rows) { const r = h('tr'); row.forEach((c, i) => r.append(h(i ? 'td' : 'th', i ? 'num' : '', typeof c === 'number' ? fmt(c) : (c ?? '—')))); tb.append(r); }
      t.append(tb); wrap.append(t); det.append(wrap); fig.append(det);
    }
    return plot;
  }
  const svgIn = (plot, H, label) => { const W = Math.max(280, plot.clientWidth - 2); const s = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': label }); plot.append(s); return [s, W]; };
  function axes(svg, W, H, m, yMax, yLabel, yt) {
    const y = v => H - m.b - v / yMax * (H - m.t - m.b);
    for (const v of yt || ticks(yMax)) {
      svg.append(el('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? C.axis : C.grid, 'stroke-width': 1 }));
      svg.append(el('text', { x: m.l - 8, y: y(v) + 4, 'text-anchor': 'end' }, String(v)));
    }
    if (yLabel) svg.append(el('text', { x: 4, y: m.t - 12 }, yLabel));
    return y;
  }

  // ---- 折线图 ----
  function line(fig, spec) {
    const plot = frame(fig, { ...spec, legend: spec.series.map(s => ({ ...s, line: true })) });
    const H = 300, m = { t: 30, r: spec.endLabels ? 96 : 20, b: 42, l: 46 };
    const [svg, W] = svgIn(plot, H, spec.title);
    const xs = spec.x, x0 = spec.xMin ?? Math.min(...xs), x1 = spec.xMax ?? Math.max(...xs);
    const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
    if (spec.band) {
      svg.append(el('rect', { x: X(spec.band.from), y: m.t, width: X(spec.band.to) - X(spec.band.from), height: H - m.t - m.b, fill: '#ffffff', opacity: 0.045 }));
      svg.append(el('text', { x: X(spec.band.from) + 6, y: m.t + 14 }, spec.band.label));
    }
    const Y = axes(svg, W, H, m, spec.yMax, spec.yLabel);
    for (const v of spec.xTicks) { svg.append(el('text', { x: X(v), y: H - m.b + 18, 'text-anchor': 'middle' }, String(v))); }
    svg.append(el('text', { x: W - m.r, y: H - 6, 'text-anchor': 'end' }, spec.xLabel));
    for (const s of spec.series) {
      const pts = s.values.map((v, i) => v == null ? null : [X(s.x ? s.x[i] : xs[i]), Y(Math.min(v, spec.yMax))]).filter(Boolean);
      svg.append(el('path', { d: 'M' + pts.map(p => p.join(',')).join('L'), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      const e = pts[pts.length - 1];
      svg.append(el('circle', { cx: e[0], cy: e[1], r: 4, fill: s.color, stroke: C.bg, 'stroke-width': 2 }));
      if (spec.endLabels) svg.append(el('text', { x: e[0] + 9, y: e[1] + 4, class: 'val' }, fmt(s.values[s.values.length - 1]) + (s.short ? ' ' + s.short : '')));
    }
    const cross = el('line', { y1: m.t, y2: H - m.b, stroke: '#6a6a6a', 'stroke-width': 1, opacity: 0 }); svg.append(cross);
    const tip = tipFor(plot), all = [...new Set(spec.series.flatMap(s => s.x || xs))].sort((a, b) => a - b);
    const hit = el('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' }); svg.append(hit);
    hit.addEventListener('pointermove', ev => {
      const r = svg.getBoundingClientRect(), px = ev.clientX - r.left;
      const xv = all.reduce((a, b) => Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a);
      cross.setAttribute('x1', X(xv)); cross.setAttribute('x2', X(xv)); cross.setAttribute('opacity', 1);
      const rows = [{ value: spec.xFmt ? spec.xFmt(xv) : String(xv) }];
      for (const s of spec.series) { const i = (s.x || xs).indexOf(xv); if (i >= 0 && s.values[i] != null) rows.push({ color: s.color, value: fmt(s.values[i]), label: s.name }); }
      tip.show(X(xv), ev.clientY - r.top + 8, rows);
    });
    hit.addEventListener('pointerleave', () => { cross.setAttribute('opacity', 0); tip.hide(); });
  }

  // ---- 分组柱状图 ----
  function bars(fig, spec) {
    const plot = frame(fig, { ...spec, legend: spec.series });
    const H = 280, m = { t: 30, r: 16, b: 40, l: 46 };
    const [svg, W] = svgIn(plot, H, spec.title);
    const Y = axes(svg, W, H, m, spec.yMax, spec.yLabel), tip = tipFor(plot);
    const n = spec.cats.length, k = spec.series.length, band = (W - m.l - m.r) / n, gap = band / k > 44 ? 12 : 2, bw = Math.min(24, (band * 0.8) / k - gap);
    spec.cats.forEach((c, i) => {
      const cx = m.l + band * (i + 0.5), x0 = cx - (k * (bw + gap) - gap) / 2;
      svg.append(el('text', { x: cx, y: H - m.b + 18, 'text-anchor': 'middle' }, c));
      spec.series.forEach((s, j) => {
        const v = s.values[i]; if (v == null) return;
        const x = x0 + j * (bw + gap), y = Y(v), hh = Y(0) - y, r = Math.min(4, hh);
        const d = `M${x},${Y(0)}V${y + r}q0,-${r} ${r},-${r}H${x + bw - r}q${r},0 ${r},${r}V${Y(0)}Z`;
        const b = el('path', { d, fill: s.color, tabindex: 0, role: 'img', 'aria-label': `${c} ${s.name} ${fmt(v)}` });
        const on = () => { b.setAttribute('opacity', 0.8); tip.show(x + bw / 2, y, [{ color: s.color, value: fmt(v) + (spec.unit ? ' ' + spec.unit : ''), label: `${c} · ${s.name}` }]); };
        const off = () => { b.setAttribute('opacity', 1); tip.hide(); };
        b.addEventListener('pointerenter', on); b.addEventListener('pointerleave', off); b.addEventListener('focus', on); b.addEventListener('blur', off);
        svg.append(b);
        if (gap > 2) svg.append(el('text', { x: x + bw / 2, y: y - 6, 'text-anchor': 'middle', class: 'val' }, fmt(v)));
      });
    });
  }

  // ---- 横向条形图（单一序列） ----
  function hbar(fig, spec) {
    const plot = frame(fig, spec);
    const rowH = 34, m = { t: 8, r: 70, b: 8, l: spec.labelW || 150 }, H = m.t + m.b + rowH * spec.rows.length;
    const [svg, W] = svgIn(plot, H, spec.title), tip = tipFor(plot);
    const lw = Math.min(m.l, W * 0.42), X = v => lw + v / spec.max * (W - lw - m.r);
    spec.rows.forEach((r, i) => {
      const y = m.t + rowH * i + rowH / 2, w = Math.max(2, X(r.value) - lw), rr = Math.min(4, w);
      svg.append(el('text', { x: lw - 10, y: y + 4, 'text-anchor': 'end', class: r.hl ? 'val' : '' }, r.label));
      const b = el('path', { d: `M${lw},${y - 8}H${lw + w - rr}q${rr},0 ${rr},${rr}V${y + 8 - rr}q0,${rr} -${rr},${rr}H${lw}Z`, fill: r.hl === false ? C.mute : (spec.color || C.s1), tabindex: 0, role: 'img', 'aria-label': `${r.label} ${fmt(r.value)} ${spec.unit}` });
      const on = () => tip.show(lw + w, y, [{ value: fmt(r.value) + ' ' + spec.unit, label: r.note || r.label }]), off = () => tip.hide();
      b.addEventListener('pointerenter', on); b.addEventListener('pointerleave', off); b.addEventListener('focus', on); b.addEventListener('blur', off);
      svg.append(b); svg.append(el('text', { x: lw + w + 8, y: y + 4, class: 'val' }, fmt(r.value) + ' ' + spec.unit));
    });
    svg.append(el('line', { x1: lw, x2: lw, y1: m.t, y2: H - m.b, stroke: C.axis }));
  }

  // ---- 点图：每组若干次实验，一条参考线 ----
  function strip(fig, spec) {
    const plot = frame(fig, spec);
    const H = 320, m = { t: 30, r: 16, b: 58, l: 46 };
    const [svg, W] = svgIn(plot, H, spec.title), tip = tipFor(plot);
    const lo = spec.yMin, hi = spec.yMax, Y = v => H - m.b - (v - lo) / (hi - lo) * (H - m.t - m.b);
    for (const v of spec.yTicks) { svg.append(el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: C.grid })); svg.append(el('text', { x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end' }, String(v))); }
    svg.append(el('text', { x: 4, y: m.t - 12 }, spec.yLabel));
    for (const r of spec.refs || []) {
      svg.append(el('line', { x1: m.l, x2: W - m.r, y1: Y(r.v), y2: Y(r.v), stroke: C.ref, 'stroke-width': 1 }));
    }
    const band = (W - m.l - m.r) / spec.groups.length, narrow = band < 120, MARK = '①②③④⑤⑥⑦⑧';
    if (narrow) { const key = h('div', 'legend'); spec.groups.forEach((g, i) => key.append(h('span', '', MARK[i] + ' ' + g.label.replace('\n', EN ? ', ' : '，')))); plot.after(key); }
    spec.groups.forEach((g, i) => {
      const cx = m.l + band * (i + 0.5);
      if (narrow) svg.append(el('text', { x: cx, y: H - m.b + 20, 'text-anchor': 'middle', class: 'val' }, MARK[i]));
      else g.label.split('\n').forEach((t, k) => svg.append(el('text', { x: cx, y: H - m.b + 18 + k * 15, 'text-anchor': 'middle' }, t)));
      const n = g.pts.length;
      g.pts.forEach((p, j) => {
        const x = cx + (n > 1 ? (j - (n - 1) / 2) * Math.min(16, band / (n + 1)) : 0), y = Y(p.v);
        svg.append(el('circle', { cx: x, cy: y, r: 5, fill: g.color || C.s1, stroke: C.bg, 'stroke-width': 2 }));
        const hitc = el('circle', { cx: x, cy: y, r: 13, fill: 'transparent', tabindex: 0, role: 'img', 'aria-label': `${p.label} ${fmt(p.v, 1)} ${spec.unit}` });
        const on = () => tip.show(x, y, [{ color: g.color || C.s1, value: fmt(p.v, 1) + ' ' + spec.unit, label: p.label }]), off = () => tip.hide();
        hitc.addEventListener('pointerenter', on); hitc.addEventListener('pointerleave', off); hitc.addEventListener('focus', on); hitc.addEventListener('blur', off);
        svg.append(hitc);
      });
    });
  }

  // ---- 各图的内容 ----
  const E = (d, k, m) => d.eval[k] ? d.eval[k][m] : null;
  const SPECS = {
    curve(d) {
      const b = d.curves.base, x = b.map(r => r.step);
      return [line, { title: '训练过程中的验证误差', sub: '同一批没见过的片段，两种考法：每一步都把真实的上一帧姿态喂给它（给标准答案），或让它拿自己的输出接着往下走 3 秒（自己接自己）。越低越好。',
        x, xTicks: [0, 2000, 4000, 6000, 8000, 10000, 12000], xLabel: '训练步数', xFmt: v => `第 ${v} 步`, yMax: 2, yLabel: '归一化后的均方误差', endLabels: true,
        band: { from: 1200, to: 7200, label: '逐步改成自己接自己' },
        series: [{ name: '自己接自己', short: '', color: C.s1, values: b.map(r => r.val_ar) }, { name: '给标准答案', short: '', color: C.s2, values: b.map(r => r.val_tf) }],
        caption: '只会"给标准答案"的模型一旦自己接自己就崩（第 1000 步：0.05 对 1.34）。训练中途逐步把输入换成它自己的输出后，两条线才靠拢。给标准答案的误差反而略升，是因为模型不再只为那一种考法优化。',
        table: { head: ['步数', '自接比例', '给标准答案', '自己接自己', '用时（秒）'], rows: b.map(r => [String(r.step), r.p_self, r.val_tf, r.val_ar, String(r.secs)]) } }];
    },
    skate(d) {
      const k = 'live_q8', cats = ['走路', '跑步'];
      const s = [{ name: '模型原始输出', color: C.s1, values: [E(d, k, '走路脚滑_钉脚前'), E(d, k, '跑步脚滑_钉脚前')] }, { name: '钉脚之后', color: C.s2, values: [E(d, k, '走路脚滑_钉脚后'), E(d, k, '跑步脚滑_钉脚后')] }, { name: '真实动捕数据', color: C.s3, values: [d.refs.skate_walk, d.refs.skate_run] }];
      return [bars, { title: '脚着地时还在滑多快', sub: '模型自己判断"脚着地"的那些帧里，脚在地面上的平均移动速度（米/秒）。理想值不是 0：真实数据的着地标注本身就带一点滑动。', cats, series: s, yMax: 0.5, yLabel: '米/秒', unit: '米/秒',
        caption: '钉脚之后，走路和跑步都和真实数据差不多。上一版模型的跑步是 0.28，是真实数据的两倍多。',
        table: { head: ['', ...s.map(x => x.name)], rows: cats.map((c, i) => [c, ...s.map(x => x.values[i])]) } }];
    },
    stand(d) {
      const cats = ['十次里的中位数', '十次里最差的一次'], g = (k, m) => E(d, k, m);
      const s = [{ name: '修之前', color: C.s1, values: [g('live_base', '站立漂移_中位_厘米每秒'), g('live_base', '站立漂移_最大_厘米每秒')] }, { name: '修之后', color: C.s2, values: [g('live', '站立漂移_中位_厘米每秒'), g('live', '站立漂移_最大_厘米每秒')] }];
      return [bars, { title: '站着不动时的漂移', sub: '走一段后把指令速度设为 0，量站定后人物的平移速度（厘米/秒）。关掉"站定锁"测的，量的是模型本身。', cats, series: s, yMax: 10, yLabel: '厘米/秒', unit: '厘米/秒',
        caption: '修法是换一种对站立更敏感的损失，并让站立片段在训练里被抽到的次数变多，在原模型上再训练 2500 步。',
        table: { head: ['', ...s.map(x => x.name)], rows: cats.map((c, i) => [c, ...s.map(x => x.values[i])]) } }];
    },
    cadence(d) {
      const w = d.cadence.walk, r = d.cadence.run;
      return [line, { title: '数据里的人走多快、迈多密', sub: '训练数据中匀速直行时的典型步频（步/秒，中位数），按速度分档。生成时没指定步频就按这两条线取。', x: w.map(p => p[0]), xMin: 0, xMax: 4.4, xTicks: [0, 1, 2, 3, 4], xLabel: '速度（米/秒）', xFmt: v => `${v} 米/秒`, yMax: 4, yLabel: '步/秒',
        series: [{ name: '走', color: C.s1, x: w.map(p => p[0]), values: w.map(p => p[1]) }, { name: '跑', color: C.s2, x: r.map(p => p[0]), values: r.map(p => p[1]) }],
        caption: '1.4–1.8 米/秒这一段走和跑都存在，步频却差出一截。只告诉模型速度，它不知道该用哪一种，所以走/跑和步频都得作为输入明说。',
        table: { head: ['速度（米/秒）', '走', '跑'], rows: [...new Set([...w, ...r].map(p => p[0]))].sort((a, b) => a - b).map(v => [String(v), (w.find(p => p[0] === v) || [])[1] ?? null, (r.find(p => p[0] === v) || [])[1] ?? null]) } }];
    },
    dataset(d) {
      const rows = d.dataset.parts.map(p => ({ label: `${p.source} · ${p.gait}`, value: p.minutes, note: `${p.clips} 个片段` }));
      return [hbar, { title: '训练数据有多少', sub: `一共 ${d.dataset.hours.toFixed(1)} 小时、${d.dataset.parts.reduce((a, p) => a + p.clips, 0)} 个片段，30 帧/秒。按来源和步态分。`, rows, max: 90, unit: '分钟', labelW: 130,
        caption: 'CMU 的跑步只有 3.6 分钟，而且大多不到 3 秒。这是跑步比走路难训的直接原因，训练时跑步片段被抽到的权重调高到 8 倍。',
        table: { head: ['来源 · 步态', '片段数', '分钟'], rows: d.dataset.parts.map(p => [`${p.source} · ${p.gait}`, String(p.clips), p.minutes]) } }];
    },
    size(d) {
      const rows = [{ label: '隐藏层 512，原始', value: 14.36, hl: false }, { label: '512 + 8 位量化', value: 3.64, note: '线上在用' }, { label: '256 + 8 位量化', value: 0.97, hl: false }, { label: '128 + 8 位量化', value: 0.27, hl: false }];
      return [hbar, { title: '模型文件大小', sub: '浏览器要下载的权重文件。蓝色是线上在用的。', rows, max: 15, unit: 'MB', labelW: 150,
        table: { head: ['方案', 'MB'], rows: rows.map(r => [r.label, r.value]) } }];
    },
    stride(d) {
      const m = '慢走步幅_厘米', p = (k, label) => ({ v: E(d, k, m), label });
      const groups = [
        { label: '512\n3.6 MB', pts: [p('cur_q8', '线上在用（两段训练）'), p('h512_q8', '512 一次训完')] },
        { label: '256 直接训练\n0.97 MB', pts: [p('h256_q8', '种子 0'), p('h256_s1_q8', '种子 1'), p('h256_s2_q8', '种子 2'), p('h256_two_a_q8', '两段式·第一段'), p('h256_two_b_q8', '两段式·第二段')] },
        { label: '256 蒸馏\n0.97 MB', color: C.s2, pts: [p('d_a_q8', '老师 + 0.3 真实数据'), p('d_b_q8', '只学老师')] },
        { label: '256 蒸馏后微调\n0.97 MB', color: C.s2, pts: [p('d_f1_q8', '微调：只学数据'), p('d_f2_q8', '微调：继续跟老师')] },
        { label: '128\n0.27 MB', pts: [p('h128_q8', '128 直接训练')] },
      ];
      return [strip, { title: '模型越小，慢走的步子越碎', sub: '以 0.6 米/秒慢走时的平均步幅（厘米）。每个点是一次独立训练，全部做了 8 位量化。灰色横线是线上模型（' + E(d, 'cur_q8', m).toFixed(1) + ' 厘米）。', groups, yMin: 44, yMax: 60, yTicks: [44, 48, 52, 56, 60], yLabel: '厘米', unit: '厘米',
        refs: [{ v: E(d, 'cur_q8', m), label: '线上模型' }],
        caption: '直接训练的 256 五次都落在 48–50 厘米。让 512 当老师教它（蒸馏）能回到 57，但站立变差；再微调修站立，步幅又退回 53–55。128 的步幅没掉，但它在别的指标上坏了（见下表）。',
        table: { head: ['训练', '慢走步幅（厘米）'], rows: groups.flatMap(g => g.pts.map(q => [`${g.label.split('\n')[0]} · ${q.label}`, q.v])) } }];
    },
  };

  let DATA = null;
  function renderAll() {
    for (const fig of document.querySelectorAll('figure[data-chart]')) {
      const make = SPECS[fig.dataset.chart]; if (!make) continue;
      const open = fig.querySelector('details')?.open;
      const [fn, spec] = make(DATA); fn(fig, EN ? deep(spec) : spec);
      if (open) fig.querySelector('details').open = true;
    }
  }
  if (document.querySelector('figure[data-chart]')) {
    fetch((EN ? '../' : '') + 'data.json', { cache: 'no-cache' }).then(r => r.json()).then(d => {
      DATA = d; renderAll();
      let w = innerWidth, t; addEventListener('resize', () => { if (innerWidth === w) return; w = innerWidth; clearTimeout(t); t = setTimeout(renderAll, 150); });
      // 表格里引用 data.json 的数字：<td data-v="cur_q8|慢走步幅_厘米|1"></td>
      for (const c of document.querySelectorAll('[data-v]')) { const [k, m, dg] = c.dataset.v.split('|'); const v = E(d, k, m); c.textContent = v == null ? '—' : v.toFixed(dg == null ? 2 : +dg); }
    }).catch(() => { for (const f of document.querySelectorAll('figure[data-chart]')) f.textContent = tx('图表数据加载失败，请刷新重试。'); });
  }

  // 复制按钮
  const timers = new WeakMap();
  document.addEventListener('click', async ev => {
    const b = ev.target.closest('button.copy-button'); if (!b) return;
    const target = document.getElementById(b.dataset.copy), st = b.nextElementSibling; if (!target) return;
    let ok = true; try { await navigator.clipboard.writeText(target.innerText.trim()); } catch { ok = false; }
    clearTimeout(timers.get(b)); st.textContent = ''; requestAnimationFrame(() => { st.textContent = tx(ok ? '已复制' : '复制失败，请手动选中'); });
    timers.set(b, setTimeout(() => { st.textContent = ''; }, 2000));
  });
})();
