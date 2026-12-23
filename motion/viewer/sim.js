// 模型线程：每一步的计算（电脑上约 6–15 毫秒）放到 Web Worker 里做，主线程只插值和画，跑起来不再每 33 毫秒卡一帧（看着像重影）。
// 同一个文件两种用法：
//   · 页面里用 <script src="sim.js"> 载入（要在 body.js、runtime.js 之后），得到 MotionSim.Model：和 MotionRT.Model 用法相近的替身；
//   · 替身用这个文件本身建 Worker，Worker 里 importScripts body.js、runtime.js，跑真正的模型。
// 建不了 Worker（或 Worker 出错）时退回主线程，跑同一份代码，页面照样能用，只是卡顿会回来（sim.mode 写着在哪个线程）。
// 替身和真模型的不同：
//   · step 不再直接调用。页面每帧调用 sim.fill(取指令的函数) 让它往前多备几步，sim.advance() 往前走一步；
//     画面在 sim.prev、sim.curr 两步之间插值。按键到画面多了约一两步（0.03–0.07 秒）的延迟。
//   · jump() 返回 Promise<是否答应>。
//   · sp、speed、gait、dc、cad、jstate、jmp、can、jreq、lead.val 是 sim.curr 那一步的状态（只读）。
//   · plan、glideN、rules、grav 赋值后，从下一次请求的那步起生效；body 照旧用 MotionBody.Body（主线程留一份，用来读 s、p、headScale）。
(function (root) {
  'use strict';
  const IN_WORKER = typeof WorkerGlobalScope !== 'undefined' && root instanceof WorkerGlobalScope;

  // ---- 模型这一侧：消息按顺序处理 ----
  function side() {
    let H = null;
    const state = () => ({ sp: H.sp, speed: H.speed, gait: H.gait, dc: H.dc, cad: H.cad, yaw: H.yaw, jstate: H.jstate,
      jmp: !!H.jmp, can: !!H.can, jreq: !!H.jreq, lead: { val: H.lead ? H.lead.val : 0 } });
    return (m, reply) => {
      if (m.t === 'init') {
        if (IN_WORKER) importScripts(...m.urls);
        H = new root.MotionRT.Model(m.meta, m.buf); reply({ t: 'ready', nn: H.net.kind });
      } else if (m.t === 'set') Object.assign(H, m.v);
      else if (m.t === 'body') { if (!H.body) H.body = new root.MotionBody.Body(H.m); H.body.set(m.p); }
      else if (m.t === 'bodyreset') { if (H.body) H.body.reset(); }
      else if (m.t === 'reset') H.reset(m.speed || 0);
      else if (m.t === 'jump') reply({ t: 'jump', id: m.id, ok: !!H.jump(m.o) });
      else if (m.t === 'step') {
        const t0 = performance.now(), fr = Float64Array.from(H.step(m.cmd));
        reply({ t: 'frame', ep: m.ep, fr, st: state(), ms: performance.now() - t0 }, [fr.buffer]);
      }
    };
  }

  if (IN_WORKER) {
    const handle = side();
    root.onmessage = e => {
      try { handle(e.data, (r, tr) => root.postMessage(r, tr || [])); }
      catch (err) { root.postMessage({ t: 'error', of: e.data.t, id: e.data.id, message: String(err && err.message || err) }); }
    };
    return;
  }

  // ---- 页面这一侧：替身 ----
  const SELF = document.currentScript && document.currentScript.src;
  const srcOf = name => { for (const s of document.scripts) if (s.src && new URL(s.src).pathname.endsWith('/' + name)) return s.src; return null; };
  const AHEAD = 3;                      // 手里最多备几步（含正在插值的两步）

  class Model {
    constructor(meta, buf, opts = {}) {
      this.m = meta; this.Q = []; this.inflight = 0; this.ep = 0; this.ms = 0; this.mode = ''; this.nn = ''; this.ok = false; this.err = '';
      this._jid = 0; this._jcb = new Map(); this._b = null;
      const last = meta.init.hist[meta.init.hist.length - 1]; this.yaw0 = last[2];
      this._clear();
      const urls = [srcOf('body.js'), srcOf('runtime.js')];
      const local = () => {             // 退回主线程：同一份代码，回复改成异步，和 Worker 一样
        const handle = side(); this.mode = '主线程';
        this._post = m => { try { handle(m, r => setTimeout(() => this._on(r))); } catch (err) { this._on({ t: 'error', of: m.t, id: m.id, message: String(err.message || err) }); } };
      };
      if (opts.worker !== false && SELF && urls[0] && urls[1] && typeof Worker !== 'undefined') {
        try {
          const w = new Worker(SELF), pending = [];
          let up = false;
          this.mode = '后台线程';
          const fallback = why => {         // 起不来：退回主线程，把已经发出去的消息重放一遍
            console.warn('模型线程建不起来，改在主线程算', why); w.onmessage = w.onerror = null; w.terminate(); local();
            this.inflight = 0; for (const m of pending.splice(0)) { if (m.t === 'step') this.inflight++; this._post(m); }
          };
          w.onmessage = e => {
            if (e.data.t === 'error' && !up) return fallback(e.data.message);      // 线程里载入脚本或建模型就出错（被它自己接住了）：同样退回主线程
            if (e.data.t === 'ready') { up = true; pending.length = 0; }           // 起来了，重放用的那份（含 3.6 MB 权重）不用再留
            this._on(e.data);
          };
          w.onerror = e => {
            e.preventDefault && e.preventDefault();
            if (up) { this._on({ t: 'error', message: e.message || 'Worker 出错' }); return; }
            fallback(e.message);
          };
          this._post = m => { if (!up) pending.push(m); w.postMessage(m); };
        } catch (err) { console.warn('模型线程建不起来，改在主线程算', err); local(); }
      } else local();
      this._post({ t: 'init', urls, meta, buf });
    }
    _clear() {
      this.prev = this.curr = null; this.Q = [];
      Object.assign(this, { sp: 0, speed: 0, gait: 0, dc: 0, cad: 0, yaw: this.yaw0, jstate: '', jmp: false, can: false, jreq: false, lead: { val: 0 } });
    }
    _on(r) {
      if (r.t === 'ready') { this.ok = true; this.nn = r.nn; }     // nn：网络的矩阵乘法用 'wasm'（WASM SIMD）还是 'js'
      else if (r.t === 'frame') {
        this.inflight--; if (r.ep !== this.ep) return;     // 重置之前要的步，作废
        this.ms += (r.ms - this.ms) * 0.1;
        this.Q.push(r); if (this.Q.length === 1) this.Q.push(r);     // 第一步：前后两步相同
        if (!this.curr) this._show();
      } else if (r.t === 'jump') { const cb = this._jcb.get(r.id); this._jcb.delete(r.id); if (cb) cb(r.ok); }
      else if (r.t === 'error') {       // 出错的那一步不算在路上了，等着的跳也给个答复，免得画面永远等下去
        this.err = r.message; console.error('模型线程出错', r.message);
        if (r.of === 'step') this.inflight = Math.max(0, this.inflight - 1);
        if (r.of === 'jump') { const cb = this._jcb.get(r.id); this._jcb.delete(r.id); if (cb) cb(false); }
      }
    }
    _show() { this.prev = this.Q[0].fr; this.curr = this.Q[1].fr; Object.assign(this, this.Q[1].st); }
    // 页面每帧调用：手里不够就往后要几步。cmdFn 每调用一次就是"下一步"的指令
    fill(cmdFn) { while (this.ok && this.Q.length + this.inflight < AHEAD) { this._post({ t: 'step', ep: this.ep, cmd: cmdFn() }); this.inflight++; } }
    // 往前走一步：成功返回 true；模型还没算出来就返回 false（画面停在最新一步等它）
    advance() { if (this.Q.length < 3) return false; this.Q.shift(); this._show(); return true; }
    get ready() { return this.Q.length >= 2; }
    reset(speed = 0) { this.ep++; this._clear(); this._post({ t: 'reset', speed }); if (this._b) this._b.reset(); }
    jump(o) { const id = ++this._jid; return new Promise(res => { this._jcb.set(id, res); this._post({ t: 'jump', id, o }); }); }
    get body() { return this._b; }
    set body(b) {                       // 主线程留一份 Body（读 s、p、headScale），set、reset 同时发给模型线程
      if (b && !b.__sim) {
        const set0 = b.set.bind(b), reset0 = b.reset.bind(b), me = this;
        b.set = function (p) { set0(p); me._post({ t: 'body', p: this.p }); return this; };
        b.reset = function () { reset0(); me._post({ t: 'bodyreset' }); return this; };
        b.__sim = true; this._post({ t: 'body', p: b.p });
      }
      this._b = b;
    }
  }
  for (const k of ['plan', 'glideN', 'rules', 'grav'])
    Object.defineProperty(Model.prototype, k, { get() { return this['_' + k]; }, set(v) { this['_' + k] = v; this._post({ t: 'set', v: { [k]: v } }); } });

  root.MotionSim = { Model };
})(typeof self !== 'undefined' ? self : this);
