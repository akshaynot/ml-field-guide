/* ML Field Guide — three.js visual engine (core).
   Every visual is a pure function of time t (seconds), so the same frame can be
   rendered live in the browser or captured for the PDF. */
(function () {
  const T = window.THREE;
  const P = { red: 0xff4d45, blue: 0x3d8bff, amber: 0xffb400, green: 0x1fc46f, white: 0xe8ecf2, grey: 0x6b7685, dim: 0x2a313c, ink: 0x0e1116, teal: 0x2fd3c7 };
  const CL = [P.blue, P.red, P.amber, P.green, P.teal];
  const V = {};

  // ---------- math helpers ----------
  function rng(s) { return function () { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function gs(r) { let u = 0; while (!u) u = r(); const v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (t) => { t = clamp(t); return t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2; };
  const seg = (t, a, b) => clamp((t - a) / (b - a)); // 0..1 progress of t inside [a,b]
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const lerp3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
  function solve(A, b) { // gaussian elimination, A n×n
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / (M[c][c] || 1e-12); for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    return M.map((r, i) => r[n] / (r[i] || 1e-12));
  }
  function polyfit(xs, ys, d, lam = 1e-7) {
    const n = d + 1, A = [...Array(n)].map(() => Array(n).fill(0)), b = Array(n).fill(0);
    xs.forEach((x, i) => { const pw = [...Array(n)].map((_, k) => x ** k); for (let r = 0; r < n; r++) { b[r] += pw[r] * ys[i]; for (let c = 0; c < n; c++) A[r][c] += pw[r] * pw[c]; } });
    for (let r = 0; r < n; r++) A[r][r] += lam;
    return solve(A, b);
  }
  const peval = (w, x) => w.reduce((s, c, k) => s + c * x ** k, 0);
  // greedy regression tree on 1D x -> returns predict function
  function rtree(xs, ys, depth, minLeaf = 2) {
    const idx = xs.map((_, i) => i);
    function build(ids, d) {
      const mean = ids.reduce((s, i) => s + ys[i], 0) / ids.length;
      if (d === 0 || ids.length < 2 * minLeaf) return { v: mean };
      const srt = [...ids].sort((a, b) => xs[a] - xs[b]);
      let best = null;
      for (let k = minLeaf; k <= srt.length - minLeaf; k++) {
        const L = srt.slice(0, k), R = srt.slice(k);
        const sse = (S) => { const m = S.reduce((s, i) => s + ys[i], 0) / S.length; return S.reduce((s, i) => s + (ys[i] - m) ** 2, 0); };
        const e = sse(L) + sse(R);
        if (!best || e < best.e) best = { e, th: (xs[srt[k - 1]] + xs[srt[k]]) / 2, L, R };
      }
      if (!best) return { v: mean };
      return { th: best.th, l: build(best.L, d - 1), r: build(best.R, d - 1) };
    }
    const root = build(idx, depth);
    const f = (x) => { let n = root; while (n.v === undefined) n = x <= n.th ? n.l : n.r; return n.v; };
    return f;
  }

  // ---------- shared geometry / materials ----------
  let SG, BG, CG;
  const mats = {};
  function mat(c, op = 1) {
    const key = c + ':' + op;
    if (!mats[key]) mats[key] = new T.MeshStandardMaterial({ color: c, roughness: 0.45, metalness: 0.05, emissive: c, emissiveIntensity: 0.18, transparent: op < 1, opacity: op });
    mats[key].userData.shared = true;
    return mats[key];
  }
  function dotTex() {
    const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d');
    const gr = g.createRadialGradient(32, 32, 0, 32, 32, 30); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.55, 'rgba(255,255,255,0.95)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.beginPath(); g.arc(32, 32, 30, 0, 7); g.fill();
    const t = new T.CanvasTexture(c); t.userData.shared = true; return t;
  }
  let DT;

  // ---------- kit: builders bound to a scene ----------
  function Kit(scene, overlay) { this.s = scene; this.ov = overlay; this.labs = []; }
  const K = Kit.prototype;
  K.v = (a) => new T.Vector3(a[0], a[1], a[2]);
  K.add = function (o) { this.s.add(o); return o; };
  K.dot = function (p, c, r = 0.08, op = 1) { const m = new T.Mesh(SG, op < 1 ? mat(c, op) : mat(c)); m.position.set(p[0], p[1], p[2]); m.scale.setScalar(r); return this.add(m); };
  K.ownDot = function (p, c, r = 0.08) { const mm = new T.MeshStandardMaterial({ color: c, roughness: 0.45, emissive: c, emissiveIntensity: 0.18, transparent: true }); const m = new T.Mesh(SG, mm); m.position.set(p[0], p[1], p[2]); m.scale.setScalar(r); return this.add(m); };
  K.box = function (p, s, c, op = 1) { const m = new T.Mesh(BG, op < 1 ? mat(c, op) : mat(c)); m.position.set(p[0], p[1], p[2]); m.scale.set(s[0], s[1], s[2]); return this.add(m); };
  K.ownBox = function (p, s, c, op = 1) { const mm = new T.MeshStandardMaterial({ color: c, roughness: 0.5, emissive: c, emissiveIntensity: 0.15, transparent: true, opacity: op }); const m = new T.Mesh(BG, mm); m.position.set(p[0], p[1], p[2]); m.scale.set(s[0], s[1], s[2]); return this.add(m); };
  K.line = function (pts, c, op = 1) { const g = new T.BufferGeometry().setFromPoints(pts.map((p) => this.v(p))); const l = new T.Line(g, new T.LineBasicMaterial({ color: c, transparent: true, opacity: op })); return this.add(l); };
  K.setLine = function (l, pts) { l.geometry.dispose(); l.geometry = new T.BufferGeometry().setFromPoints(pts.map((p) => this.v(p))); };
  K.segs = function (c, op = 1) { const l = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ color: c, transparent: true, opacity: op })); return this.add(l); };
  K.setSegs = function (l, pairs) { const a = []; pairs.forEach(([p, q]) => a.push(this.v(p), this.v(q))); l.geometry.dispose(); l.geometry = new T.BufferGeometry().setFromPoints(a); };
  K.rod = function (a, b, c, r = 0.03, op = 1) { const m = new T.Mesh(CG, op < 1 ? mat(c, op) : mat(c)); m.userData.r = r; this.setRod(m, a, b); return this.add(m); };
  K.setRod = function (m, a, b) {
    const A = this.v(a), B = this.v(b), d = B.clone().sub(A), L = d.length();
    m.position.copy(A).add(B).multiplyScalar(0.5); m.scale.set(m.userData.r, Math.max(L, 1e-4), m.userData.r);
    if (L > 1e-6) m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d.normalize());
  };
  K.cone = function (p, dir, c, s = 0.15) { const m = new T.Mesh(new T.ConeGeometry(s * 0.6, s * 1.6, 16), mat(c)); m.position.set(p[0], p[1], p[2]); m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), this.v(dir).normalize()); return this.add(m); };
  K.arrow = function (a, b, c, r = 0.035) { const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]]; const L = Math.hypot(...d); const e = [b[0] - d[0] / L * 0.2, b[1] - d[1] / L * 0.2, b[2] - d[2] / L * 0.2]; const g = new T.Group(); this.s.add(g); const r1 = this.rod(a, e, c, r); const c1 = this.cone(e.map((v, i) => v + d[i] / L * 0.1), d, c, 0.14); g.add(r1, c1); return g; };
  K.ribbon = function (c, w = 0.035, op = 1) {
    const g = new T.BufferGeometry(); const m = new T.Mesh(g, new T.MeshBasicMaterial({ color: c, side: T.DoubleSide, transparent: true, opacity: op })); this.add(m);
    m.set = (pts) => {
      const n = pts.length; if (n < 2) { m.visible = false; return; } m.visible = true;
      const pos = new Float32Array(n * 6), idx = [];
      for (let i = 0; i < n; i++) {
        const a = pts[Math.max(0, i - 1)], b = pts[Math.min(n - 1, i + 1)], p = pts[i];
        const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1, nx = (-dy / L) * w, ny = (dx / L) * w;
        pos.set([p[0] + nx, p[1] + ny, p[2], p[0] - nx, p[1] - ny, p[2]], i * 6);
        if (i < n - 1) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
      }
      m.geometry.dispose(); m.geometry = new T.BufferGeometry(); m.geometry.setAttribute('position', new T.BufferAttribute(pos, 3)); m.geometry.setIndex(idx);
    };
    return m;
  };
  K.tube = function (pts, c, r = 0.03) { const cu = new T.CatmullRomCurve3(pts.map((p) => this.v(p))); return this.add(new T.Mesh(new T.TubeGeometry(cu, Math.max(20, pts.length * 2), r, 8, false), mat(c))); };
  K.cloud = function (pts, cols, size = 0.14, op = 1) {
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(new Float32Array(pts.flat()), 3));
    const cc = new Float32Array(pts.length * 3); const col = new T.Color();
    pts.forEach((_, i) => { col.setHex(Array.isArray(cols) ? cols[i] : cols); cc.set([col.r, col.g, col.b], i * 3); });
    g.setAttribute('color', new T.BufferAttribute(cc, 3));
    const m = new T.Points(g, new T.PointsMaterial({ size, map: DT, vertexColors: true, transparent: true, opacity: op, alphaTest: 0.15, depthWrite: false }));
    m.setP = (arr) => { const a = g.attributes.position; arr.forEach((p, i) => a.setXYZ(i, p[0], p[1], p[2])); a.needsUpdate = true; };
    m.setC = (arr) => { const a = g.attributes.color; arr.forEach((h, i) => { col.setHex(h); a.setXYZ(i, col.r, col.g, col.b); }); a.needsUpdate = true; };
    return this.add(m);
  };
  K.plane = function (p, w, h, c, op = 0.25, rot = [0, 0, 0]) { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshStandardMaterial({ color: c, transparent: true, opacity: op, side: T.DoubleSide, roughness: 0.8, depthWrite: false, emissive: c, emissiveIntensity: 0.2 })); m.position.set(p[0], p[1], p[2]); m.rotation.set(rot[0], rot[1], rot[2]); return this.add(m); };
  K.disc = function (p, r, c, op = 0.3, seg = 48) { const m = new T.Mesh(new T.CircleGeometry(r, seg), new T.MeshStandardMaterial({ color: c, transparent: true, opacity: op, side: T.DoubleSide, depthWrite: false, emissive: c, emissiveIntensity: 0.25 })); m.position.set(p[0], p[1], p[2]); m.rotation.x = -Math.PI / 2; return this.add(m); };
  K.ring = function (p, r, c, w = 0.04, flat = true) { const m = new T.Mesh(new T.RingGeometry(r - w, r + w, 64), new T.MeshBasicMaterial({ color: c, side: T.DoubleSide, transparent: true })); m.position.set(p[0], p[1], p[2]); if (flat) m.rotation.x = -Math.PI / 2; return this.add(m); };
  K.surface = function (fn, x0, x1, z0, z1, n, colorFn, op = 0.88) {
    const g = new T.PlaneGeometry(x1 - x0, z1 - z0, n, n); g.rotateX(-Math.PI / 2); g.translate((x0 + x1) / 2, 0, (z0 + z1) / 2);
    const pos = g.attributes.position, cols = new Float32Array(pos.count * 3), col = new T.Color();
    for (let i = 0; i < pos.count; i++) { const x = pos.getX(i), z = pos.getZ(i), y = fn(x, z); pos.setY(i, y); col.setHex(colorFn ? colorFn(y, x, z) : P.blue); cols.set([col.r, col.g, col.b], i * 3); }
    g.setAttribute('color', new T.BufferAttribute(cols, 3)); g.computeVertexNormals();
    const m = new T.Mesh(g, new T.MeshStandardMaterial({ vertexColors: true, side: T.DoubleSide, transparent: op < 1, opacity: op, roughness: 0.6, metalness: 0.05 }));
    this.add(m);
    const w = new T.LineSegments(new T.WireframeGeometry(g), new T.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.07 })); this.add(w); m.wire = w;
    m.refresh = (f2, cf) => { for (let i = 0; i < pos.count; i++) { const x = pos.getX(i), z = pos.getZ(i), y = f2(x, z); pos.setY(i, y); if (cf) { col.setHex(cf(y, x, z)); g.attributes.color.setXYZ(i, col.r, col.g, col.b); } } pos.needsUpdate = true; if (cf) g.attributes.color.needsUpdate = true; g.computeVertexNormals(); w.geometry.dispose(); w.geometry = new T.WireframeGeometry(g); };
    return m;
  };
  K.floor = function (size = 10, div = 20, y = 0) { const g = new T.GridHelper(size, div, 0x39424f, 0x222932); g.position.y = y; g.material.transparent = true; g.material.opacity = 0.7; return this.add(g); };
  K.board = function (w = 10, h = 7, div = 1, z = -0.05) {
    const pts = []; for (let x = -w / 2; x <= w / 2 + 1e-6; x += div) pts.push([[x, -h / 2, z], [x, h / 2, z]]); for (let y = -h / 2; y <= h / 2 + 1e-6; y += div) pts.push([[-w / 2, y, z], [w / 2, y, z]]);
    const l = this.segs(0x2a323d, 0.8); this.setSegs(l, pts); return l;
  };
  K.axes2 = function (x0, x1, y0, y1, lx, ly, c = 0x8893a3) { this.rod([x0, y0, 0], [x1, y0, 0], c, 0.015); this.rod([x0, y0, 0], [x0, y1, 0], c, 0.015); if (lx) this.label(lx, [x1, y0 - 0.35, 0], 'ax'); if (ly) this.label(ly, [x0, y1 + 0.3, 0], 'ax'); };
  K.axes3 = function (L = 3, names = ['x', 'y', 'z']) { const c = 0x8893a3; this.arrow([0, 0, 0], [L, 0, 0], c, 0.015); this.arrow([0, 0, 0], [0, L, 0], c, 0.015); this.arrow([0, 0, 0], [0, 0, L], c, 0.015); this.label(names[0], [L + 0.3, 0, 0], 'ax'); this.label(names[1], [0, L + 0.3, 0], 'ax'); this.label(names[2], [0, 0, L + 0.3], 'ax'); };
  K.label = function (text, p, cls = '') { const el = document.createElement('div'); el.className = 'vl ' + cls; el.textContent = text; this.ov.appendChild(el); const L = { el, p: this.v(p), set: (t) => { if (el.textContent !== t) el.textContent = t; }, at: (q) => L.p.set(q[0], q[1], q[2]), show: (b) => { L.hidden = !b; } }; this.labs.push(L); return L; };
  K.fade = function (o, op) { o.traverse((m) => { if (m.material) { if (m.material.userData.shared) { m.material = m.material.clone(); m.material.userData = {}; } m.material.transparent = true; m.material.opacity = op; } }); o.visible = op > 0.01; };
  K.color = function (o, c) { if (o.material.userData.shared) { o.material = mat(c); } else { o.material.color.setHex(c); if (o.material.emissive) o.material.emissive.setHex(c); } };

  // ---------- renderer / mount ----------
  let R = null, ok = true;
  function getR() {
    if (R || !ok) return R;
    try {
      R = new T.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
      R.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      SG = new T.SphereGeometry(1, 18, 12); BG = new T.BoxGeometry(1, 1, 1); CG = new T.CylinderGeometry(1, 1, 1, 10);
      DT = dotTex();
    } catch (e) { ok = false; R = null; }
    return R;
  }

  function build(name, params, overlay) {
    const scene = new T.Scene();
    scene.add(new T.HemisphereLight(0xdfe8ff, 0x1a1f27, 1.1));
    const dl = new T.DirectionalLight(0xffffff, 1.6); dl.position.set(4, 8, 6); scene.add(dl);
    const kit = new Kit(scene, overlay);
    const fn = V[name] || V.hero;
    const spec = fn(kit, params || {}) || {};
    const cam = new T.PerspectiveCamera(spec.fov || 42, 1, 0.05, 200);
    const look = new T.Vector3(...(spec.look || [0, 0, 0]));
    const c0 = new T.Vector3(...(spec.cam || [6, 5, 8])).sub(look);
    const orb = { r: c0.length(), th: Math.atan2(c0.x, c0.z), ph: Math.acos(clamp(c0.y / c0.length(), -1, 1)), th0: 0, look };
    orb.th0 = orb.th;
    return { scene, kit, spec, cam, orb };
  }
  function place(B, t, dragging) {
    const o = B.orb, s = B.spec;
    let th = o.th;
    if (!dragging) th = s.spin ? o.th + t * s.spin : o.th + (s.sway === 0 ? 0 : (s.sway || 0.18) * Math.sin(t * 0.35));
    const ph = o.ph, R = o.r * Math.max(1, Math.pow((s.aspect || 1.45) / (B.cam.aspect || 1.45), 0.85)) * (s.zoom || 1);
    B.cam.position.set(o.look.x + R * Math.sin(ph) * Math.sin(th), o.look.y + R * Math.cos(ph), o.look.z + R * Math.sin(ph) * Math.cos(th));
    B.cam.lookAt(o.look);
  }
  function projectLabels(B, w, h) {
    B.kit.labs.forEach((L) => {
      const v = L.p.clone().project(B.cam);
      const vis = !L.hidden && v.z < 1 && Math.abs(v.x) < 1.15 && Math.abs(v.y) < 1.15;
      L.el.style.display = vis ? '' : 'none';
      L.el.style.left = ((v.x + 1) / 2) * 100 + '%'; L.el.style.top = ((1 - v.y) / 2) * 100 + '%';
    });
  }
  function disposeScene(scene) {
    scene.traverse((o) => {
      if (o.geometry && o.geometry !== SG && o.geometry !== BG && o.geometry !== CG) o.geometry.dispose();
      if (o.material) { const ms = Array.isArray(o.material) ? o.material : [o.material]; ms.forEach((m) => { if (!m.userData.shared) m.dispose(); }); }
    });
  }

  let active = null;
  function mount(el, name, params) {
    unmount();
    const r = getR();
    el.innerHTML = '';
    if (!r) { el.innerHTML = '<div class="vfail">3D view needs WebGL, which this browser has turned off.</div>'; return null; }
    const ov = document.createElement('div'); ov.className = 'vov';
    el.appendChild(r.domElement); el.appendChild(ov);
    const B = build(name, params, ov);
    const st = { el, B, t0: performance.now(), paused: false, tp: 0, drag: null, userTh: null, raf: 0 };
    const cv = r.domElement;
    cv.style.touchAction = 'pan-y';
    cv.onpointerdown = (e) => { st.drag = { x: e.clientX, y: e.clientY, th: B.orb.th, ph: B.orb.ph }; cv.setPointerCapture(e.pointerId); };
    cv.onpointermove = (e) => { if (!st.drag) return; B.orb.th = st.drag.th - (e.clientX - st.drag.x) * 0.008; B.orb.ph = clamp(st.drag.ph - (e.clientY - st.drag.y) * 0.006, 0.12, 3.0); st.userTh = true; };
    cv.onpointerup = () => { st.drag = null; };
    function frame() {
      const w = el.clientWidth, h = el.clientHeight;
      if (w && h) {
        if (cv.width !== Math.floor(w * r.getPixelRatio()) || cv.height !== Math.floor(h * r.getPixelRatio())) { r.setSize(w, h, false); cv.style.width = '100%'; cv.style.height = '100%'; }
        B.cam.aspect = w / h; B.cam.updateProjectionMatrix();
        const t = st.paused ? st.tp : (performance.now() - st.t0) / 1000;
        try { B.spec.up && B.spec.up(t); } catch (err) { console.error(err); }
        place(B, st.userTh ? 0 : t, !!st.userTh);
        r.render(B.scene, B.cam);
        projectLabels(B, w, h);
      }
      st.raf = requestAnimationFrame(frame);
    }
    frame();
    active = st;
    return {
      pause(b) { if (b) { st.tp = (performance.now() - st.t0) / 1000; st.paused = true; } else { st.t0 = performance.now() - st.tp * 1000; st.paused = false; } },
      restart() { st.t0 = performance.now(); st.paused = false; },
      get paused() { return st.paused; },
    };
  }
  function unmount() {
    if (!active) return;
    cancelAnimationFrame(active.raf);
    disposeScene(active.B.scene);
    active.el.innerHTML = '';
    active = null;
  }
  // Render one frame at time t into an image + label list (for print/PDF)
  function snapshot(name, params, t, w, h, pr = 2) {
    const r = getR(); if (!r) return null;
    const ov = document.createElement('div');
    const B = build(name, params, ov);
    r.setPixelRatio(pr); r.setSize(w, h, false);
    B.cam.aspect = w / h; B.cam.updateProjectionMatrix();
    if (t == null) t = B.spec.snap != null ? B.spec.snap : 3;
    B.spec.up && B.spec.up(t);
    place(B, t, false);
    r.render(B.scene, B.cam);
    const img = r.domElement.toDataURL('image/jpeg', 0.86);
    const labels = B.kit.labs.map((L) => { const v = L.p.clone().project(B.cam); return { text: L.el.textContent, cls: L.el.className, x: ((v.x + 1) / 2) * 100, y: ((1 - v.y) / 2) * 100, vis: !L.hidden && v.z < 1 && Math.abs(v.x) < 1.15 && Math.abs(v.y) < 1.15 }; });
    disposeScene(B.scene);
    return { img, labels, period: B.spec.period || 6, snapAt: B.spec.snap };
  }

  window.VIZ = { V, P, CL, rng, gs, clamp, lerp, ease, seg, sig, lerp3, solve, polyfit, peval, rtree, mount, unmount, snapshot, T };
})();
