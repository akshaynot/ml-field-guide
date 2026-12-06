/* Visuals part B: regression, optimisation, classifiers, trees, ensembles, clustering */
(function () {
  const { V, P, CL, rng, gs, clamp, lerp, ease, seg, sig, lerp3, polyfit, peval, rtree } = window.VIZ;
  const mod = (t, p) => ((t % p) + p) % p;

  // ---------- linear regression ----------
  V.fitline = (k, p) => {
    const r = rng(41), xs = [], ys = [];
    for (let i = 0; i < 26; i++) { const x = -4 + 8 * r(); xs.push(x); ys.push(0.5 * x + 0.3 + gs(r) * 0.7); }
    k.board(10, 7); k.axes2(-4.8, 4.8, -3.2, 3.2, p.x || 'cgpa', p.y || 'package');
    xs.forEach((x, i) => k.dot([x, ys[i], 0], P.blue, 0.11));
    const n = xs.length, mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
    const m = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0) / xs.reduce((s, x) => s + (x - mx) ** 2, 0), b = my - m * mx;
    const ln = k.rod([-4.5, 0, 0], [4.5, 0, 0], P.amber, 0.04);
    const res = xs.map((x, i) => k.rod([x, ys[i], 0], [x, ys[i], 0], P.red, 0.018));
    const L = k.label('', [1.5, 3.4, 0], 'big');
    const sst = ys.reduce((s, y) => s + (y - my) ** 2, 0);
    return { cam: [0, 0.4, 11], sway: 0.25, period: 8, snap: 6.5, up(t) {
      const u = ease(seg(mod(t, 8), 0.5, 3.5)), mm = lerp(0, m, u), bb = lerp(my, b, u);
      k.setRod(ln, [-4.5, mm * -4.5 + bb, 0], [4.5, mm * 4.5 + bb, 0]);
      let sse = 0; xs.forEach((x, i) => { const yh = mm * x + bb; sse += (ys[i] - yh) ** 2; k.setRod(res[i], [x, ys[i], 0], [x, yh, 0]); res[i].visible = p.res !== false; });
      L.set(p.metric ? `MSE ${(sse / n).toFixed(2)} · R² ${(1 - sse / sst).toFixed(2)}` : `m = ${mm.toFixed(2)}, b = ${bb.toFixed(2)} · SSE ${sse.toFixed(1)}`);
    } };
  };

  V.plane = (k) => {
    const r = rng(43), X = [];
    for (let i = 0; i < 70; i++) { const a = (r() - 0.5) * 6, c = (r() - 0.5) * 6; X.push([a, 1.6 + 0.35 * a + 0.25 * c + gs(r) * 0.35, c]); }
    X.forEach((q) => k.dot(q, P.blue, 0.1));
    const pl = k.plane([0, 1.6, 0], 7, 7, P.amber, 0.35, [-Math.PI / 2, 0, 0]);
    const res = X.map((q) => k.rod(q, q, P.red, 0.015));
    k.axes3(3.6, ['x₁', 'y', 'x₂']); k.floor(10, 20);
    k.label('ŷ = β₀ + β₁x₁ + β₂x₂  (a plane)', [0, 4.6, 0], 'big');
    return { cam: [7, 5, 8], look: [0, 1.4, 0], spin: 0.12, period: 8, snap: 5, up(t) {
      const u = ease(seg(mod(t, 8), 0.5, 3.5)), b1 = lerp(-0.2, 0.35, u), b2 = lerp(0.3, 0.25, u);
      pl.rotation.set(-Math.PI / 2 + Math.atan(b2), Math.atan(b1), 0, 'XYZ');
      pl.rotation.set(0, 0, 0); pl.lookAt(new window.THREE.Vector3(-b1, 1, -b2).add(pl.position));
      X.forEach((q, i) => k.setRod(res[i], q, [q[0], 1.6 + b1 * q[0] + b2 * q[2], q[2]]));
    } };
  };

  // ---------- gradient descent on a loss bowl ----------
  V.gd = (k, p) => {
    const mode = p.mode || 'batch';
    const f = (x, z) => 0.18 * x * x + 0.5 * z * z, S = 0.55;
    k.surface((x, z) => f(x, z) * S, -4, 4, -3, 3, 48, (y) => (y < 0.4 ? 0x1f6fff : y < 1.4 ? 0x2fb5d3 : y < 2.6 ? 0x1fc46f : 0xffb400), 0.82);
    const runs = mode === 'compare' ? [['batch', P.white], ['sgd', P.red], ['mini', P.amber]] : mode === 'lr' ? [['small', P.white], ['large', P.red]] : [[mode, P.white]];
    const paths = runs.map(([m], ri) => { const r = rng(50 + ri); let x = -3.6, z = 2.4; const out = [[x, z]]; const lr = m === 'large' ? 2.6 : m === 'small' ? 0.35 : 1.2; for (let s = 0; s < 60; s++) { let gx = 0.36 * x, gz = 1.0 * z; const noise = m === 'sgd' ? 1.1 : m === 'mini' ? 0.35 : 0; gx += gs(r) * noise; gz += gs(r) * noise; x -= lr * 0.5 * gx; z -= lr * 0.5 * gz; out.push([x, z]); } return out; });
    const balls = runs.map(([, c]) => k.dot([0, 0, 0], c, 0.17));
    const trails = runs.map(([, c]) => k.line([[0, 0, 0], [0, 0, 0]], c, 0.95));
    const names = { batch: 'Batch GD: smooth, uses all rows per step', sgd: 'Stochastic GD: one row per step, noisy', mini: 'Mini-batch GD: small batches, a balance', compare: 'white batch · red SGD · amber mini-batch', lr: 'white: small learning rate · red: too large' };
    k.label(names[mode] || names.batch, [0, 5.4, 0], 'big');
    k.label('m', [4.4, 0, 0], 'ax'); k.label('b', [0, 0, 3.4], 'ax'); k.label('loss', [-4.2, 3.4, -3], 'ax');
    return { cam: [6, 7, 8], look: [0, 1, 0], sway: 0.35, period: 9, snap: 5, up(t) {
      const s = seg(mod(t, 9), 0.5, 7) * 60;
      paths.forEach((pa, i) => { const n = Math.floor(s), fr = s - n, A = pa[Math.min(n, 60)], B = pa[Math.min(n + 1, 60)]; const x = lerp(A[0], B[0], fr), z = lerp(A[1], B[1], fr); const cx = clamp(x, -4.5, 4.5), cz = clamp(z, -3.5, 3.5); balls[i].position.set(cx, f(cx, cz) * S + 0.17, cz); k.setLine(trails[i], pa.slice(0, n + 1).map(([a, c]) => { const ca = clamp(a, -4.5, 4.5), cc = clamp(c, -3.5, 3.5); return [ca, f(ca, cc) * S + 0.06, cc]; }).concat([[cx, f(cx, cz) * S + 0.06, cz]])); });
    } };
  };

  // ---------- polynomial / bias-variance ----------
  V.poly = (k, p) => {
    const r = rng(47), tf = (x) => Math.sin(x * 1.1) * 1.6 + 0.15 * x, xs = [], ys = [];
    for (let i = 0; i < 16; i++) { const x = -3.6 + (7.2 * i) / 15 + (r() - 0.5) * 0.3; xs.push(x); ys.push(tf(x) + gs(r) * 0.45); }
    k.board(10, 7); xs.forEach((x, i) => k.dot([x, ys[i], 0], P.blue, 0.11));
    const tr = []; for (let x = -4; x <= 4; x += 0.1) tr.push([x, tf(x), -0.02]); k.ribbon(0x5b6573, 0.02).set(tr);
    const degs = p.mode === 'fixed' ? [2, 2, 2] : [1, 3, 13], names = ['degree 1 → underfit (high bias)', 'degree 3 → good fit', 'degree 13 → overfit (high variance)'];
    if (p.mode === 'fixed') names.fill('PolynomialFeatures(degree=2) + LinearRegression');
    const fits = degs.map((d) => polyfit(xs.map((x) => x / 4), ys, d, d > 8 ? 1e-10 : 1e-8));
    const curve = k.ribbon(P.amber, 0.045); const L = k.label('', [0, 3.3, 0], 'big');
    const gx = []; for (let x = -3.8; x <= 3.8; x += 0.04) gx.push(x);
    return { cam: [0, 0.3, 11], sway: 0.2, period: 12, snap: 9.5, up(t) { const tt = mod(t, 12), st = Math.min(2, Math.floor(tt / 4)), nx = Math.min(2, st + 1), u = ease(seg(tt - st * 4, 3, 4)); curve.set(gx.map((x) => [x, clamp(lerp(peval(fits[st], x / 4), peval(fits[st === 2 ? 2 : nx], x / 4), st === 2 ? 0 : u), -3.4, 3.4), 0.02])); L.set(names[st]); } };
  };

  // ---------- regularisation ----------
  V.regpath = (k, p) => {
    const mode = p.mode || 'ridge', beta = [2.2, -1.6, 1.1, 0.6, -0.4, 0.25];
    const bars = beta.map((b, i) => k.ownBox([-3 + i * 1.2, 0, 0], [0.8, 1, 0.8], b > 0 ? P.blue : P.red, 0.92));
    beta.forEach((_, i) => k.label('β' + (i + 1), [-3 + i * 1.2, -0.4, 0.6], 'ax'));
    k.floor(10, 20); const L = k.label('', [0, 3.6, 0], 'big');
    const shrink = (b, l) => mode === 'ridge' ? b / (1 + l * 1.2) : mode === 'lasso' ? Math.sign(b) * Math.max(Math.abs(b) - l * 0.9, 0) : (Math.sign(b) * Math.max(Math.abs(b) - l * 0.5, 0)) / (1 + l * 0.6);
    return { cam: [2, 4, 9], look: [0, 0.5, 0], sway: 0.3, period: 9, snap: 2.6, up(t) { const l = ease(seg(mod(t, 9), 0.5, 7)) * 3; let z = 0; bars.forEach((b, i) => { const v = shrink(beta[i], l); if (v === 0) z++; const h = Math.abs(v) * 1.3 + 0.005; b.scale.y = h; b.position.y = Math.sign(v || 1) * h / 2; }); L.set(`${mode === 'ridge' ? 'Ridge (L2)' : mode === 'lasso' ? 'Lasso (L1)' : 'ElasticNet'} · λ = ${l.toFixed(2)} · zero coefs: ${z}`); } };
  };

  V.constraint = (k, p) => {
    const lasso = p.mode === 'lasso', c = [2.3, 1.2], th = 0.5, a = 1, b = 4;
    const L = (x, z) => { const dx = x - c[0], dz = z - c[1], u = dx * Math.cos(th) + dz * Math.sin(th), v = -dx * Math.sin(th) + dz * Math.cos(th); return a * u * u + b * v * v; };
    let best = null; for (let i = 0; i < 2000; i++) { const g = (i / 2000) * Math.PI * 2; let x = Math.cos(g), z = Math.sin(g); if (lasso) { const s = Math.abs(x) + Math.abs(z); x /= s; z /= s; } const l = L(x, z); if (!best || l < best.l) best = { l, x, z }; }
    if (lasso) { const sh = new window.THREE.Shape([[1, 0], [0, 1], [-1, 0], [0, -1]].map(([x, y]) => new window.THREE.Vector2(x, y))); const m = k.add(new window.THREE.Mesh(new window.THREE.ShapeGeometry(sh), new window.THREE.MeshBasicMaterial({ color: P.blue, transparent: true, opacity: 0.45, side: 2 }))); m.rotation.x = -Math.PI / 2; m.position.y = 0.01; }
    else k.disc([0, 0.01, 0], 1, P.blue, 0.45);
    const ell = (lv) => { const pts = []; for (let i = 0; i <= 80; i++) { const g = (i / 80) * Math.PI * 2, u = Math.sqrt(lv / a) * Math.cos(g), v = Math.sqrt(lv / b) * Math.sin(g); pts.push([c[0] + u * Math.cos(th) - v * Math.sin(th), 0.02, c[1] + u * Math.sin(th) + v * Math.cos(th)]); } return pts; };
    const rings = [0.2, 0.4, 0.6, 0.8, 1].map(() => k.line(ell(0.01), P.amber, 0.9));
    k.dot([c[0], 0.05, c[1]], P.amber, 0.1); k.label('OLS solution', [c[0], 0.5, c[1]], 'chip');
    const sol = k.dot([best.x, 0.05, best.z], P.red, 0.0001); const SL = k.label(lasso ? 'lands on a corner → w₂ = 0' : 'touches the circle: both weights shrink', [best.x - 0.4, 0.7, best.z + 0.3], 'chip');
    k.rod([-3, 0, 0], [4, 0, 0], 0x8893a3, 0.012); k.rod([0, 0, -2.5], [0, 0, 3], 0x8893a3, 0.012); k.label('w₁', [4.2, 0, 0], 'ax'); k.label('w₂', [0, 0, 3.2], 'ax');
    k.label(lasso ? 'L1 constraint |w₁| + |w₂| ≤ t (diamond)' : 'L2 constraint w₁² + w₂² ≤ t (circle)', [0.5, 2.2, -2], 'big');
    return { cam: [1, 7, 5], look: [0.8, 0, 0.4], sway: 0.2, period: 7, snap: 5.5, up(t) { const u = ease(seg(mod(t, 7), 0.5, 4.5)); rings.forEach((rg, i) => k.setLine(rg, ell(Math.max(0.005, best.l * u * (i + 1) / 5)))); sol.scale.setScalar(u > 0.98 ? 0.13 : 0.0001); SL.show(u > 0.98); } };
  };

  // ---------- logistic regression family ----------
  function twoClass(seed, n = 60, gap = 1.2) { const r = rng(seed), pts = []; for (let i = 0; i < n; i++) { const c = i % 2; pts.push({ x: (c ? 1 : -1) * gap + gs(r) * 1.1, y: (c ? 0.6 : -0.6) + gs(r) * 1.1, c }); } return pts; }
  V.perceptron = (k) => {
    const D = twoClass(53, 50, 1.7); k.board(10, 7);
    D.forEach((d) => k.dot([d.x, d.y, 0], CL[d.c], 0.11));
    const r = rng(54); let w = [0.3, -1, 0.2]; const seq = [w.slice()], pick = [];
    for (let s = 0; s < 400; s++) { const d = D[Math.floor(r() * D.length)]; const pr = w[0] * d.x + w[1] * d.y + w[2] >= 0 ? 1 : 0; const e = d.c - pr; w = [w[0] + 0.08 * e * d.x, w[1] + 0.08 * e * d.y, w[2] + 0.08 * e]; if (e !== 0) { seq.push(w.slice()); pick.push(d); } }
    const ln = k.rod([0, 0, 0], [1, 1, 0], P.amber, 0.04), ring = k.ring([0, 0, 0.05], 0.25, P.white, 0.03, false), L = k.label('', [0, 3.3, 0], 'big');
    const lineAt = (w) => { const pts = []; if (Math.abs(w[1]) > 1e-3) { [-5, 5].forEach((x) => pts.push([x, clamp(-(w[0] * x + w[2]) / w[1], -6, 6), 0.02])); } else pts.push([-w[2] / w[0], -4, 0], [-w[2] / w[0], 4, 0]); return pts; };
    return { cam: [0, 0.3, 11], sway: 0.2, period: 10, snap: 8, up(t) { const i = Math.min(seq.length - 1, Math.floor(seg(mod(t, 10), 0.3, 7.5) * (seq.length - 1))); const [a, b] = lineAt(seq[i]); k.setRod(ln, a, b); const d = pick[Math.max(0, i - 1)]; if (d) ring.position.set(d.x, d.y, 0.05); ring.visible = i < seq.length - 1; L.set(`perceptron trick · update ${i} of ${seq.length - 1}`); } };
  };

  V.sigmoid = (k, p) => {
    if (p.mode === 'curve' || p.mode === 'dsig') {
      k.board(10, 7); k.axes2(-4.8, 4.8, -0.2, 3, 'z', p.mode === 'dsig' ? "σ(z), σ'(z)" : 'σ(z)');
      const c = [], d = []; for (let z = -4.6; z <= 4.6; z += 0.05) { c.push([z, sig(z * 1.4) * 2.6, 0]); d.push([z, sig(z * 1.4) * (1 - sig(z * 1.4)) * 2.6 * 4 * 0.6, 0]); }
      k.ribbon(P.blue, 0.04).set(c); if (p.mode === 'dsig') { k.ribbon(P.red, 0.035).set(d); k.label("σ'(z) = σ(z)(1 − σ(z)), max 0.25 at z = 0", [0, 3.4, 0], 'big'); }
      k.rod([-4.8, 1.3, 0], [4.8, 1.3, 0], 0x5b6573, 0.01); k.label('0.5', [-5.2, 1.3, 0], 'ax');
      const m = k.dot([0, 0, 0.05], P.amber, 0.15), L = p.mode === 'dsig' ? null : k.label('', [0, 3.4, 0], 'big');
      return { cam: [0, 1.2, 10], look: [0, 1.3, 0], sway: 0.15, period: 8, snap: 5, up(t) { const z = Math.sin(t * 0.8) * 4.2; m.position.set(z, sig(z * 1.4) * 2.6, 0.05); if (L) L.set(`z = ${(z * 1.4).toFixed(2)} → σ(z) = ${sig(z * 1.4).toFixed(3)}`); } };
    }
    if (p.mode === 'ring') { // polynomial features → circular boundary
      const r = rng(57); const D = []; for (let i = 0; i < 160; i++) { const inner = i % 2 === 0, rr = inner ? r() * 1.4 : 2 + r() * 1.3, a = r() * 7; D.push([Math.cos(a) * rr, Math.sin(a) * rr, inner]); }
      D.forEach(([x, z, inn]) => k.dot([x, inn ? 2.5 : 0.05, z], inn ? P.blue : P.red, 0.09));
      k.surface((x, z) => sig(3 * (2.9 - x * x - z * z)) * 2.5, -3.5, 3.5, -3.5, 3.5, 50, (y) => (y > 1.25 ? 0x2f6fe0 : 0xc8443e), 0.6);
      k.ring([0, 0.02, 0], 1.7, P.amber, 0.04); k.label('x₁² + x₂² features → circular boundary', [0, 3.6, 0], 'big');
      return { cam: [6, 5, 6], look: [0, 1, 0], spin: 0.15, period: 10, snap: 2, up() {} };
    }
    // 3D sigmoid surface over two features
    const D = twoClass(55, 70, 1.5);
    D.forEach((d) => k.dot([d.x, d.c ? 2.5 : 0.05, d.y], CL[d.c], 0.1));
    const S = k.surface((x, z) => sig(1.6 * (x + 0.5 * z)) * 2.5, -4, 4, -4, 4, 40, (y) => (y > 1.25 ? 0xc8443e : 0x2f6fe0), 0.62);
    k.label(p.mode === 'toy' ? 'P(placed | cgpa, iq) = σ(w·x + b)' : 'P(y = 1 | x) = σ(w·x + b)', [0, 3.8, 0], 'big'); k.label('x₁', [4.4, 0, 0], 'ax'); k.label('x₂', [0, 0, 4.4], 'ax');
    return { cam: [7, 5, 6], look: [0, 1, 0], spin: 0.12, period: 8, snap: 3, up(t) { const s = 0.4 + ease(seg(mod(t, 8), 0, 3)) * 1.2; S.refresh((x, z) => sig(s * (x + 0.5 * z)) * 2.5, (y) => (y > 1.25 ? 0xc8443e : 0x2f6fe0)); } };
  };

  V.losscurve = (k) => {
    k.board(10, 7); k.axes2(-4, 4, -2.5, 3.5, 'p̂ (predicted probability)', 'loss');
    const a = [], b = []; for (let q = 0.02; q <= 0.985; q += 0.01) { const x = -4 + q * 8; a.push([x, Math.min(-Math.log(q) * 1.3 - 2.5, 3.3), 0]); b.push([x, Math.min(-Math.log(1 - q) * 1.3 - 2.5, 3.3), 0]); }
    k.ribbon(P.blue, 0.04).set(a); k.ribbon(P.red, 0.04).set(b);
    k.label('y = 1: −log(p̂)', [-2.8, 2.2, 0], 'chip'); k.label('y = 0: −log(1 − p̂)', [2.6, 2.2, 0], 'chip');
    const m = k.dot([0, 0, 0.05], P.amber, 0.14), L = k.label('', [0, 3.9, 0], 'big');
    return { cam: [0, 0.6, 10.5], sway: 0.15, period: 8, snap: 6, up(t) { const q = 0.5 + 0.45 * Math.sin(t * 0.7); m.position.set(-4 + q * 8, -Math.log(q) * 1.3 - 2.5, 0.05); L.set(`true y = 1, p̂ = ${q.toFixed(2)} → loss ${(-Math.log(q)).toFixed(2)}`); } };
  };

  V.confusion = (k, p) => {
    const r = rng(59), pos = [...Array(150)].map(() => gs(r) * 0.9 + 0.9), neg = [...Array(250)].map(() => gs(r) * 0.9 - 0.9);
    const cells = [['TP', -1.3, -1.3, P.green], ['FN', 1.3, -1.3, P.amber], ['FP', -1.3, 1.3, P.red], ['TN', 1.3, 1.3, P.blue]].map(([n, x, z, c]) => ({ n, b: k.ownBox([x, 0, z], [1.9, 1, 1.9], c, 0.9), L: k.label('', [x, 0, z], 'chip'), x, z }));
    k.label('predicted +', [-1.3, 0, -2.8], 'ax'); k.label('predicted −', [1.3, 0, -2.8], 'ax'); k.label('actual +', [-3.4, 0, -1.3], 'ax'); k.label('actual −', [-3.4, 0, 1.3], 'ax');
    const L = k.label('', [0, 4.4, 0], 'big'); k.floor(8, 16);
    return { cam: [0.5, 11, 5.5], look: [0, 0.4, 0], sway: 0.2, period: 10, snap: 1.2, up(t) {
      const th = Math.sin(t * 0.5) * 1.3;
      const TP = pos.filter((s) => s > th).length, FN = pos.length - TP, FP = neg.filter((s) => s > th).length, TN = neg.length - FP;
      const v = { TP, FN, FP, TN }; cells.forEach((c) => { const h = v[c.n] / 120 + 0.02; c.b.scale.y = h; c.b.position.y = h / 2; c.L.set(`${c.n} ${v[c.n]}`); c.L.at([c.x, h + 0.35, c.z]); });
      const prec = TP / Math.max(1, TP + FP), rec = TP / (TP + FN);
      L.set(p.mode === 'pr' ? `threshold ${th.toFixed(2)} · precision ${prec.toFixed(2)} · recall ${rec.toFixed(2)} · F1 ${(2 * prec * rec / Math.max(1e-9, prec + rec)).toFixed(2)}` : `threshold ${th.toFixed(2)} · accuracy ${((TP + TN) / 400).toFixed(2)}`);
    } };
  };

  V.roc = (k) => {
    const gpdf = (x, m) => Math.exp(-((x - m) ** 2) / 2) / 2.5;
    const nc = [], pc = []; for (let x = -4.5; x <= 4.5; x += 0.06) { nc.push([x * 0.6 - 2.9, gpdf(x, -1) * 4 + 0.3, 0]); pc.push([x * 0.6 - 2.9, gpdf(x, 1) * 4 + 0.3, 0]); }
    k.ribbon(P.blue, 0.035).set(nc); k.ribbon(P.red, 0.035).set(pc);
    k.label('negatives', [-4.3, 2.2, 0], 'chip'); k.label('positives', [-1.5, 2.2, 0], 'chip');
    const th = k.rod([0, 0, 0], [0, 2.6, 0], P.amber, 0.025);
    k.axes2(1, 5, 0, 4, 'FPR', 'TPR'); k.line([[1, 0, 0], [5, 4, 0]], 0x5b6573);
    const Phi = (z) => 0.5 * (1 + Math.tanh(0.7978845608 * (z + 0.044715 * z ** 3)));
    const curve = k.ribbon(P.green, 0.04), dot = k.dot([0, 0, 0.05], P.amber, 0.13);
    k.label('AUC ≈ 0.92', [3.4, 1.2, 0], 'big');
    return { cam: [0, 1.8, 11], look: [0, 1.8, 0], sway: 0.2, period: 8, snap: 6, up(t) {
      const tt = seg(mod(t, 8), 0.3, 7), thv = lerp(4.2, -4.2, tt);
      k.setRod(th, [thv * 0.6 - 2.9, 0.2, 0.02], [thv * 0.6 - 2.9, 2.5, 0.02]);
      const pts = []; for (let s = 4.2; s >= thv; s -= 0.05) pts.push([1 + (1 - Phi(s + 1)) * 4, (1 - Phi(s - 1)) * 4, 0]);
      if (pts.length > 1) curve.set(pts); const last = pts[pts.length - 1] || [1, 0, 0]; dot.position.set(last[0], last[1], 0.05);
    } };
  };

  V.softmax = (k) => {
    const W = [[1.4, 0.2], [-0.8, 1.3], [-0.6, -1.4]];
    const pr = (x, z, c) => { const s = W.map((w) => Math.exp(w[0] * x + w[1] * z)); return s[c] / s.reduce((a, b) => a + b); };
    const cols = [P.blue, P.red, P.amber];
    const surf = cols.map((c, i) => k.surface((x, z) => pr(x, z, i) * 2.8, -4, 4, -4, 4, 44, () => c, 0.5));
    const r = rng(61); for (let i = 0; i < 90; i++) { const c = i % 3, a = Math.atan2(W[c][1], W[c][0]); const rr = 1 + r() * 2.2, aa = a + (r() - 0.5) * 1.2; k.dot([Math.cos(aa) * rr, 0.05, Math.sin(aa) * rr], cols[c], 0.09); }
    k.label('softmax: P(class k) = e^{z_k} / Σ e^{z_j}', [0, 3.8, 0], 'big');
    return { cam: [6, 6, 7], look: [0, 0.8, 0], spin: 0.12, period: 10, snap: 2, up(t) { surf.forEach((s, i) => { s.material.opacity = 0.35 + 0.3 * (0.5 + 0.5 * Math.sin(t * 1.2 + i * 2.1)); }); } };
  };

  // ---------- probability & naive Bayes ----------
  V.prob = (k, p) => {
    const mode = p.mode || 'cond';
    k.plane([0, 0, 0], 9, 6, 0x1b2230, 0.9, [-Math.PI / 2, 0, 0]); k.label('Ω (all outcomes)', [-3.6, 0.2, -2.6], 'ax');
    const A = k.disc([-1, 0.05, 0], 1.8, P.blue, 0.45), B = k.disc([1, 0.1, 0], 1.6, P.red, 0.45);
    const LA = k.label('A', [-1, 0.4, 0], 'big'), LB = k.label('B', [1, 0.4, 0], 'big');
    const L = k.label({ cond: 'P(A | B) = P(A ∩ B) / P(B): zoom into B', indep: 'independent: P(A ∩ B) = P(A)·P(B)', mutex: 'mutually exclusive: P(A ∩ B) = 0', bayes: 'Bayes: P(A | B) = P(B | A)·P(A) / P(B)', intuition: 'naive Bayes: pick the class with the larger posterior' }[mode], [0, 2.6, -1.8], 'big');
    void L;
    return { cam: [0, 7, 6], sway: 0.25, period: 8, snap: 5, up(t) {
      const tt = mod(t, 8);
      if (mode === 'mutex') { const u = ease(seg(tt, 1, 3)); A.position.x = -1 - u * 1.5; B.position.x = 1 + u * 1.5; }
      else if (mode === 'cond' || mode === 'bayes') { const u = ease(seg(tt, 2, 4)) * (1 - ease(seg(tt, 7, 7.9))); A.material.opacity = 0.45 - 0.25 * u; B.position.y = 0.1 + u * 0.6; B.material.opacity = 0.45 + 0.3 * u; }
      else { A.position.x = -1 + Math.sin(t * 0.8) * 0.6; B.position.x = 1 - Math.sin(t * 0.8) * 0.6; }
      LA.at([A.position.x, 0.4, 0]); LB.at([B.position.x, B.position.y + 0.3, 0]);
    } };
  };

  V.nb = (k, p) => {
    if (p.mode === 'bars') {
      const feats = ['Outlook = Sunny', 'Temp = Cool', 'Humidity = High', 'Wind = Strong'], yes = [2 / 9, 3 / 9, 3 / 9, 3 / 9], no = [3 / 5, 1 / 5, 4 / 5, 3 / 5];
      const bars = [];
      feats.forEach((f, i) => { k.label(f, [-3 + i * 2, -0.3, 1.2], 'ax'); bars.push({ b: k.ownBox([-3.35 + i * 2, 0, 0], [0.6, 1, 0.6], P.blue, 0.9), h: yes[i] * 4 }, { b: k.ownBox([-2.65 + i * 2, 0, 0], [0.6, 1, 0.6], P.red, 0.9), h: no[i] * 4 }); });
      k.floor(10, 20); k.label('blue: P(feature | Yes) · red: P(feature | No)', [0, 4, 0], 'big');
      const py = (9 / 14) * yes.reduce((a, b) => a * b), pn = (5 / 14) * no.reduce((a, b) => a * b);
      k.label(`Yes ∝ ${py.toFixed(4)} · No ∝ ${pn.toFixed(4)} → predict No`, [0, 3.3, 0], 'chip');
      return { cam: [2, 4, 9], look: [0, 1, 0], sway: 0.3, period: 7, snap: 5, up(t) { bars.forEach((x, i) => { const u = ease(seg(mod(t, 7), 0.3 + i * 0.12, 1.3 + i * 0.12)); const h = x.h * u + 0.01; x.b.scale.y = h; x.b.position.y = h / 2; }); } };
    }
    const g = (x, z, mx, mz, s) => Math.exp(-(((x - mx) ** 2) + ((z - mz) ** 2)) / (2 * s * s)) * 2.4;
    k.surface((x, z) => Math.max(g(x, z, -1.4, -0.8, 0.9), 0), -4, 4, -4, 4, 50, () => P.blue, 0.55);
    k.surface((x, z) => g(x, z, 1.5, 1, 1.1), -4, 4, -4, 4, 50, () => P.red, 0.45);
    const r = rng(63); for (let i = 0; i < 80; i++) { const c = i % 2; k.dot([c ? 1.5 + gs(r) * 1.1 : -1.4 + gs(r) * 0.9, 0.05, c ? 1 + gs(r) * 1.1 : -0.8 + gs(r) * 0.9], CL[c], 0.08); }
    const q = k.dot([0, 0.1, 0], P.amber, 0.16), L = k.label('', [0, 3.6, 0], 'big');
    return { cam: [6, 6, 7], look: [0, 0.8, 0], spin: 0.1, period: 10, snap: 3, up(t) { const x = Math.sin(t * 0.6) * 2.5, z = Math.sin(t * 0.6) * 1.6; q.position.set(x, 0.12, z); const a = g(x, z, -1.4, -0.8, 0.9) / 0.81, b = g(x, z, 1.5, 1, 1.1) / 1.21; L.set(`Gaussian likelihoods · query → ${a > b ? 'blue' : 'red'} class`); } };
  };

  // ---------- KNN ----------
  V.knn = (k, p) => {
    const r = rng(67), D = [];
    for (let i = 0; i < 90; i++) { const c = i % 3, C = [[-2, -1.2], [2, -0.8], [0, 2]][c]; D.push({ x: C[0] + gs(r) * 1.1, z: C[1] + gs(r) * 1.1, c }); }
    D.forEach((d) => k.dot([d.x, 0.1, d.z], CL[d.c], 0.1)); k.floor(10, 20);
    const q = k.ownDot([0, 0.2, 0], P.white, 0.2), sp = k.add(new window.THREE.Mesh(new window.THREE.SphereGeometry(1, 32, 16), new window.THREE.MeshBasicMaterial({ color: P.white, transparent: true, opacity: 0.08, depthWrite: false })));
    const ls = k.segs(P.white, 0.7), K5 = p.k || 5, L = k.label('', [0, 3, 0], 'big');
    return { cam: [0, 8, 7], sway: 0.3, period: 12, snap: 4, up(t) {
      const a = t * 0.35, x = Math.cos(a) * 1.8, z = Math.sin(a * 1.3) * 1.6;
      const nn = D.map((d) => ({ d, dist: Math.hypot(d.x - x, d.z - z) })).sort((u, v) => u.dist - v.dist).slice(0, K5);
      const votes = [0, 0, 0]; nn.forEach((n) => votes[n.d.c]++); const win = votes.indexOf(Math.max(...votes));
      q.position.set(x, 0.2, z); k.color(q, CL[win]); sp.position.set(x, 0.1, z); sp.scale.setScalar(nn[K5 - 1].dist);
      k.setSegs(ls, nn.map((n) => [[x, 0.2, z], [n.d.x, 0.1, n.d.z]]));
      L.set(`k = ${K5} · votes ${votes.join(' / ')} → class ${win + 1}`);
    } };
  };

  // ---------- SVM ----------
  V.svm = (k, p) => {
    const mode = p.mode || 'hard', r = rng(71), w = [0.8, 0.6];
    const D = [];
    for (let i = 0; i < 60; i++) { const c = i % 2 ? 1 : -1; const s = 1 + r() * 2.2; const tng = (r() - 0.5) * 7; D.push({ x: w[0] * s * c - w[1] * tng, z: w[1] * s * c + w[0] * tng, c, sv: false }); }
    [[1, 0.6], [-1, -1.2], [1, -2]].forEach(([c, tg]) => D.push({ x: w[0] * c - w[1] * tg, z: w[1] * c + w[0] * tg, c, sv: true }));
    if (mode === 'soft') [[1, -0.4, 1.5], [-1, 0.3, -0.5], [1, 0.5, -1.8]].forEach(([c, s, tg]) => D.push({ x: w[0] * s * c - w[1] * tg, z: w[1] * s * c + w[0] * tg, c, slack: true }));
    D.forEach((d) => { d.m = k.dot([d.x, 0.1, d.z], d.c > 0 ? P.red : P.blue, d.sv || d.slack ? 0.15 : 0.1); if (d.sv) k.ring([d.x, 0.03, d.z], 0.28, P.white, 0.03); if (d.slack) { const s = d.c * (w[0] * d.x + w[1] * d.z); k.rod([d.x, 0.1, d.z], [d.x + d.c * w[0] * (1 - s), 0.1, d.z + d.c * w[1] * (1 - s)], P.amber, 0.025); } });
    const ang = Math.atan2(-w[0], w[1]);
    const mk = (off, c, op) => { const m = k.plane([w[0] * off, 0.6, w[1] * off], 9, 1.2, c, op, [0, 0, 0]); m.rotation.y = Math.atan2(-w[0], -w[1]); void ang; return m; };
    const H = mk(0, P.amber, 0.45), M1 = mk(1, P.white, 0.12), M2 = mk(-1, P.white, 0.12);
    k.floor(10, 20);
    k.label({ hard: 'hard margin: widest street, nothing inside', soft: 'soft margin: slack ξᵢ (amber), traded off by C', intuition: 'widest street between the classes' }[mode], [0, 2.4, -3], 'big');
    k.label('support vectors (ringed)', [D[60].x + 0.5, 0.8, D[60].z], 'chip');
    return { cam: [0, 8, 7], sway: 0.3, period: 7, snap: 5, up(t) { const u = ease(seg(mod(t, 7), 0.5, 3)); [M1, M2].forEach((m, i) => { const s = (i ? -1 : 1) * u; m.position.set(w[0] * s, 0.6, w[1] * s); }); } };
  };

  V.kernel = (k, p) => {
    const r = rng(73), D = [];
    for (let i = 0; i < 180; i++) { const inner = i % 2 === 0, rr = inner ? r() * 1.3 : 2 + r() * 1.2, a = r() * 7; D.push({ x: Math.cos(a) * rr, z: Math.sin(a) * rr, inner, m: null }); }
    D.forEach((d) => (d.m = k.dot([d.x, 0, d.z], d.inner ? P.blue : P.red, 0.09)));
    const pl = k.plane([0, 1.35, 0], 8, 8, P.amber, 0.0, [-Math.PI / 2, 0, 0]); k.floor(10, 20, -0.02);
    const L = k.label('', [0, 4.4, 0], 'big');
    return { cam: [6, 4, 7], look: [0, 1.2, 0], spin: 0.12, period: 9, snap: 5.5, up(t) { const tt = mod(t, 9), u = ease(seg(tt, 1, 3.5)) * (1 - ease(seg(tt, 8, 8.9))); D.forEach((d) => (d.m.position.y = u * 0.45 * (d.x * d.x + d.z * d.z))); pl.material.opacity = 0.35 * ease(seg(tt, 4, 5)) * (1 - ease(seg(tt, 7.5, 8))); L.set(u < 0.2 ? 'not linearly separable in 2D' : p.mode === 'code' ? "SVC(kernel='rbf', C=1, gamma='scale')" : 'lift with φ(x) = (x₁, x₂, x₁² + x₂²) → a flat plane separates'); } };
  };

  // ---------- trees ----------
  V.tree = (k, p) => {
    if (p.mode === 'reg') {
      const r = rng(79), xs = [], ys = []; for (let i = 0; i < 50; i++) { const x = -4 + 8 * r(); xs.push(x); ys.push(Math.sin(x) * 1.5 + gs(r) * 0.3); }
      k.board(10, 7); xs.forEach((x, i) => k.dot([x, ys[i], 0], P.blue, 0.09));
      const depths = [1, 2, 3, 6], fs = depths.map((d) => rtree(xs, ys, d, 2)), st = k.ribbon(P.amber, 0.04), L = k.label('', [0, 3.2, 0], 'big');
      const gx = []; for (let x = -4; x <= 4; x += 0.01) gx.push(x);
      return { cam: [0, 0.3, 11], sway: 0.2, period: 12, snap: 7, up(t) { const i = Math.floor(mod(t, 12) / 3); st.set(gx.map((x) => [x, fs[i](x), 0.02])); L.set(`DecisionTreeRegressor(max_depth=${depths[i]}): predicts leaf means`); } };
    }
    const r = rng(83), D = [];
    const rule = (x, z) => (x < 0 ? (z < 0.5 ? 0 : 1) : (z < -0.8 ? 1 : (x < 2 ? 0 : 1)));
    for (let i = 0; i < 160; i++) { const x = (r() - 0.5) * 8, z = (r() - 0.5) * 7; let c = rule(x, z); if (r() < 0.05) c = 1 - c; D.push({ x, z, c }); }
    D.forEach((d) => k.dot([d.x, 0.1, d.z], CL[d.c], 0.08));
    const walls = [[[0, -3.5], [0, 3.5], 'x₁ ≤ 0'], [[-4, 0.5], [0, 0.5], 'x₂ ≤ 0.5'], [[0, -0.8], [4, -0.8], 'x₂ ≤ −0.8'], [[2, -0.8], [2, 3.5], 'x₁ ≤ 2']].map(([a, b, s]) => { const m = k.plane([(a[0] + b[0]) / 2, 0.6, (a[1] + b[1]) / 2], Math.hypot(b[0] - a[0], b[1] - a[1]), 1.2, P.amber, 0.0); m.rotation.y = -Math.atan2(b[1] - a[1], b[0] - a[0]); const L = k.label(s, [(a[0] + b[0]) / 2, 1.5, (a[1] + b[1]) / 2], 'chip'); return { m, L }; });
    k.floor(9, 18); const L = k.label(p.mode === 'hyper' ? 'max_depth / min_samples_leaf limit these splits' : 'each split = one axis-parallel cut', [0, 3, -3.6], 'big');
    void L;
    return { cam: [5, 8, 7], sway: 0.25, period: 9, snap: 7.5, up(t) { const tt = mod(t, 9); walls.forEach((w, i) => { const u = ease(seg(tt, 0.8 + i * 1.4, 1.6 + i * 1.4)); w.m.material.opacity = 0.4 * u; w.m.scale.y = u + 0.001; w.L.show(u > 0.5); }); } };
  };

  V.impurity = (k) => {
    k.board(10, 7); k.axes2(-4, 4, -2, 2.6, 'p (share of class 1)', 'impurity');
    const H = [], G = []; for (let q = 0.001; q <= 0.999; q += 0.01) { const x = -4 + q * 8, h = -(q * Math.log2(q) + (1 - q) * Math.log2(1 - q)), g = 1 - q * q - (1 - q) * (1 - q); H.push([x, -2 + h * 4, 0]); G.push([x, -2 + g * 4, 0]); }
    k.ribbon(P.blue, 0.04).set(H); k.ribbon(P.red, 0.04).set(G); k.label('entropy (max 1)', [0, 2.3, 0], 'chip'); k.label('Gini (max 0.5)', [0, 0.3, 0], 'chip');
    const m = k.dot([0, 0, 0.05], P.amber, 0.13), node = [...Array(10)].map((_, i) => k.ownDot([-1.8 + i * 0.4, 3.3, 0], P.blue, 0.15)), L = k.label('', [3.2, 3.3, 0], 'chip');
    return { cam: [0, 0.9, 11], sway: 0.15, period: 10, snap: 4, up(t) { const q = 0.5 + 0.5 * Math.sin(t * 0.6) * 0.98; const h = -(q * Math.log2(q + 1e-9) + (1 - q) * Math.log2(1 - q + 1e-9)); m.position.set(-4 + q * 8, -2 + h * 4, 0.05); const n1 = Math.round(q * 10); node.forEach((d, i) => k.color(d, i < n1 ? P.red : P.blue)); L.set(`H = ${h.toFixed(2)} bits`); } };
  };

  // ---------- ensembles ----------
  V.bootstrap = (k, p) => {
    const N = 10, r = rng(89), bags = [0, 1, 2].map(() => [...Array(N)].map(() => Math.floor(r() * N)));
    const top = [...Array(N)].map((_, i) => { const b = k.ownBox([-3.6 + i * 0.8, 3, 0], [0.6, 0.6, 0.6], CL[i % 4], 0.95); k.label(String(i + 1), [-3.6 + i * 0.8, 3.6, 0], 'ax'); return b; });
    const fly = []; bags.forEach((bag, bi) => bag.forEach((src, j) => fly.push({ m: k.ownBox([0, 0, 0], [0.5, 0.5, 0.5], CL[src % 4], 0.95), src, to: [-3.6 + j * 0.8, 1.2 - bi * 1.2, 0], d: bi * 1.6 + j * 0.12 })));
    bags.forEach((_, bi) => k.label(`bag ${bi + 1}`, [-4.8, 1.2 - bi * 1.2, 0], 'chip'));
    const oob = [...Array(N)].map((_, i) => !bags[0].includes(i));
    const L = k.label(p.mode === 'oob' ? `bag 1 never drew rows ${oob.map((o, i) => (o ? i + 1 : null)).filter(Boolean).join(', ')} → out-of-bag test set` : 'sampling rows with replacement', [0, 4.4, 0], 'big');
    void L;
    return { cam: [0, 1, 11], look: [0, 1, 0], sway: 0.25, period: 9, snap: 7.5, up(t) { const tt = mod(t, 9); fly.forEach((f) => { const u = ease(seg(tt, f.d, f.d + 0.6)); const s = [-3.6 + f.src * 0.8, 3, 0]; f.m.position.set(...lerp3(s, f.to, u)); f.m.visible = tt > f.d; }); if (p.mode === 'oob') top.forEach((b, i) => { b.material.opacity = oob[i] && tt > 6 ? 0.95 : 0.4; k.color(b, oob[i] && tt > 6 ? P.white : CL[i % 4]); }); } };
  };

  V.forest = (k, p) => {
    const r = rng(97), trees = [];
    for (let i = 0; i < 25; i++) { const x = (i % 5) * 1.6 - 3.2, z = Math.floor(i / 5) * 1.6 - 3.2, vote = r() < 0.72 ? 0 : 1; const g = new window.THREE.Group(); const trunk = new window.THREE.Mesh(new window.THREE.CylinderGeometry(0.07, 0.1, 0.6, 8), new window.THREE.MeshStandardMaterial({ color: 0x6b5a48 })); trunk.position.y = 0.3; const crown = new window.THREE.Mesh(new window.THREE.ConeGeometry(0.45, 1.1, 7), new window.THREE.MeshStandardMaterial({ color: CL[vote], emissive: CL[vote], emissiveIntensity: 0.2, flatShading: true })); crown.position.y = 1.1; g.add(trunk, crown); g.position.set(x + (r() - 0.5) * 0.3, 0, z + (r() - 0.5) * 0.3); k.add(g); trees.push({ g, d: i * 0.12, vote }); }
    k.floor(10, 20);
    const yes = trees.filter((t) => t.vote === 0).length;
    k.label(p.mode === 'bv' ? 'many deep, noisy trees → average cancels variance' : `${yes} trees vote blue, ${25 - yes} vote red → forest predicts blue`, [0, 3.2, 0], 'big');
    return { cam: [6, 6, 7], look: [0, 0.6, 0], spin: 0.1, period: 8, snap: 5, up(t) { const tt = mod(t, 8); trees.forEach((x) => x.g.scale.setScalar(ease(seg(tt, x.d, x.d + 0.8)) + 0.001)); } };
  };

  V.importance = (k, p) => {
    const names = p.mode === 'perm' ? ['petal width', 'petal length', 'sepal length', 'sepal width'] : ['petal width', 'petal length', 'sepal length', 'sepal width'], v = p.mode === 'perm' ? [0.38, 0.27, 0.02, 0.01] : [0.44, 0.42, 0.1, 0.04];
    const bars = v.map((x, i) => { k.label(names[i], [-2.4 + i * 1.6, -0.4, 0.8], 'ax'); return k.ownBox([-2.4 + i * 1.6, 0, 0], [1, 1, 1], CL[i], 0.92); });
    const lbs = v.map((x, i) => k.label(x.toFixed(2), [-2.4 + i * 1.6, x * 7 + 0.4, 0], 'chip'));
    k.floor(9, 18); k.label(p.mode === 'perm' ? 'permutation_importance: drop in score when a column is shuffled' : 'feature_importances_: total impurity decrease, normalised', [0, 4.2, 0], 'big');
    return { cam: [2, 4, 9], look: [0, 1.4, 0], sway: 0.3, period: 7, snap: 5, up(t) { bars.forEach((b, i) => { const u = ease(seg(mod(t, 7), 0.3 + i * 0.2, 1.5 + i * 0.2)); const h = v[i] * 7 * u + 0.01; b.scale.y = h; b.position.y = h / 2; lbs[i].show(u > 0.9); }); } };
  };

  V.search = (k, p) => {
    const mode = p.mode || 'grid', f = (x, z) => 2.4 * Math.exp(-((x - 1.2) ** 2 + (z + 0.8) ** 2) / 3) + 0.6 * Math.exp(-((x + 2) ** 2 + (z - 2) ** 2) / 1.5);
    k.surface(f, -4, 4, -4, 4, 50, (y) => (y < 0.6 ? 0x1f4fb8 : y < 1.4 ? 0x2fb5d3 : y < 2 ? 0x1fc46f : 0xffb400), 0.55);
    const r = rng(101), S = [];
    if (mode === 'grid') { for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) S.push([-3.5 + i * 1.4, -3.5 + j * 1.4]); }
    else if (mode === 'random') { for (let i = 0; i < 36; i++) S.push([(r() - 0.5) * 7.6, (r() - 0.5) * 7.6]); }
    else { let best = [0, 0], bv = -1; for (let i = 0; i < 36; i++) { let x, z; if (i < 8) { x = (r() - 0.5) * 7.6; z = (r() - 0.5) * 7.6; } else { const s = 2.5 * Math.exp(-i / 12); x = best[0] + gs(r) * s; z = best[1] + gs(r) * s; } x = clamp(x, -3.9, 3.9); z = clamp(z, -3.9, 3.9); S.push([x, z]); const v = f(x, z); if (v > bv) { bv = v; best = [x, z]; } } }
    const ms = S.map(([x, z]) => ({ x, z, y: f(x, z), rod: k.rod([x, 0, z], [x, f(x, z), z], P.white, 0.015, 0.6), d: k.ownDot([x, f(x, z), z], P.white, 0.09) }));
    const bestM = k.ring([0, 0, 0], 0.3, P.red, 0.05), L = k.label('', [0, 3.8, 0], 'big');
    k.label(mode === 'grid' ? 'n_estimators' : 'learning_rate', [4.4, 0, 0], 'ax'); k.label('max_depth', [0, 0, 4.4], 'ax');
    const nm = { grid: 'GridSearchCV', random: 'RandomizedSearchCV', bayes: 'Optuna (TPE)' }[mode];
    return { cam: [7, 6, 7], look: [0, 1, 0], spin: 0.1, period: 10, snap: 8, up(t) { const tt = mod(t, 10), n = Math.floor(seg(tt, 0.3, 7.5) * S.length); let b = null; ms.forEach((m, i) => { const vis = i < n; m.rod.visible = m.d.visible = vis; if (vis && (!b || m.y > b.y)) b = m; }); if (b) { bestM.position.set(b.x, b.y + 0.02, b.z); bestM.rotation.x = -Math.PI / 2; } bestM.visible = !!b; L.set(`${nm} · ${n} trials · best ${b ? (0.7 + b.y * 0.1).toFixed(3) : '—'}`); } };
  };

  // ---------- boosting ----------
  V.adaboost = (k) => {
    const pts = [[-2.5, 1.5, 0], [-1.5, -2, 0], [-2.8, -0.5, 1], [-0.5, 2.2, 0], [-0.8, -0.8, 1], [0.6, 1.4, 1], [1, -2.5, 0], [1.6, 0.4, 1], [2.6, 2, 0], [2.8, -1, 1], [0.2, -1.6, 0], [-1.6, 0.6, 1], [2, -2, 0], [-3, 2.6, 0], [1.4, 2.7, 1]];
    const D = pts.map(([x, z, c]) => ({ x, z, c: c ? 1 : -1, m: k.ownDot([x, 0.15, z], c ? P.red : P.blue, 0.12) }));
    let w = D.map(() => 1 / D.length); const rounds = [], stumps = [];
    for (let rd = 0; rd < 3; rd++) {
      let best = null;
      [0, 1].forEach((ax) => { const vs = D.map((d) => (ax ? d.z : d.x)).sort((a, b) => a - b); for (let i = 0; i < vs.length - 1; i++) { const th = (vs[i] + vs[i + 1]) / 2; [1, -1].forEach((sg) => { const e = D.reduce((acc, d, j) => acc + ((sg * ((ax ? d.z : d.x) - th) > 0 ? 1 : -1) !== d.c ? w[j] : 0), 0); if (!best || e < best.e) best = { ax, th, s: sg, e }; }); } });
      stumps.push(best);
      const pred = D.map((d) => (best.s * ((best.ax ? d.z : d.x) - best.th) > 0 ? 1 : -1)); const err = Math.max(1e-6, best.e); const a = 0.5 * Math.log((1 - err) / err);
      w = w.map((wi, i) => wi * Math.exp(-a * D[i].c * pred[i])); const Z = w.reduce((q, v) => q + v); w = w.map((v) => v / Z); rounds.push({ a, err, w: w.slice() });
    }
    const walls = stumps.map((st, i) => { const m = k.plane(st.ax ? [0, 0.6, st.th] : [st.th, 0.6, 0], 8, 1.2, CL[(i + 2) % 4], 0); if (!st.ax) m.rotation.y = Math.PI / 2; return m; });
    k.floor(9, 18); const L = k.label('', [0, 3, -3.6], 'big');
    return { cam: [5, 8, 7], sway: 0.25, period: 10, snap: 8.5, up(t) { const tt = mod(t, 10), rd = Math.min(3, Math.floor(seg(tt, 0.5, 8.5) * 4)); walls.forEach((m, i) => (m.material.opacity = i < rd ? 0.35 : 0)); const ww = rd ? rounds[rd - 1].w : D.map(() => 1 / D.length); D.forEach((d, i) => d.m.scale.setScalar(0.07 + Math.sqrt(ww[i]) * 0.55)); L.set(rd ? `round ${rd}: error ${rounds[rd - 1].err.toFixed(2)}, α = ${rounds[rd - 1].a.toFixed(2)}; mistakes grow` : 'every point starts with weight 1/n'); } };
  };

  V.boost = (k, p) => {
    const mode = p.mode || 'reg', r = rng(103), xs = [], ys = [];
    for (let i = 0; i < 40; i++) { const x = -4 + 8 * r(); xs.push(x); ys.push(mode === 'class' ? (Math.sin(x * 0.9) + gs(r) * 0.5 > 0 ? 1 : 0) : Math.sin(x * 0.9) * 1.6 + 0.25 * x + gs(r) * 0.25); }
    k.board(10, 7); const yv = (y) => (mode === 'class' ? y * 3 - 1.5 : y);
    xs.forEach((x, i) => k.dot([x, yv(ys[i]), 0], mode === 'class' ? CL[ys[i]] : P.blue, 0.1));
    const M = 10, lr = mode === 'xgb' ? 0.4 : 0.5, F = [];
    const mean = ys.reduce((a, b) => a + b) / ys.length; let cur = xs.map(() => (mode === 'class' ? Math.log(mean / (1 - mean)) : mean)); const fns = [];
    F.push(cur.slice());
    for (let m = 0; m < M; m++) { const res = ys.map((y, i) => (mode === 'class' ? y - sig(cur[i]) : y - cur[i])); const h = rtree(xs, res.map((v) => (mode === 'class' ? v * 4 : v)), 2, 3); fns.push(h); cur = cur.map((c, i) => c + lr * h(xs[i])); F.push(cur.slice()); }
    const predAt = (x, m) => { let v = mode === 'class' ? Math.log(mean / (1 - mean)) : mean; for (let j = 0; j < m; j++) v += lr * fns[j](x); return mode === 'class' ? sig(v) : v; };
    const curve = k.ribbon(P.amber, 0.04), res = xs.map(() => k.rod([0, 0, 0], [0, 1, 0], P.red, 0.015)), L = k.label('', [0, 3.3, 0], 'big');
    const gx = []; for (let x = -4; x <= 4; x += 0.02) gx.push(x);
    return { cam: [0, 0.3, 11], sway: 0.2, period: 11, snap: 9, up(t) { const m = Math.min(M, Math.floor(seg(mod(t, 11), 0.3, 9.5) * (M + 1))); curve.set(gx.map((x) => [x, yv(predAt(x, m)), 0.02])); xs.forEach((x, i) => { const pv = mode === 'class' ? sig(F[m][i]) : F[m][i]; k.setRod(res[i], [x, yv(ys[i]), 0], [x, yv(pv), 0]); }); const mse = ys.reduce((s, y, i) => s + (y - (mode === 'class' ? sig(F[m][i]) : F[m][i])) ** 2, 0) / ys.length; L.set(`${mode === 'xgb' ? 'XGBoost' : 'boosting'} stage ${m}${m === 0 ? (mode === 'class' ? ' (log-odds)' : ' (mean)') : ''} · error ${mse.toFixed(3)}`); } };
  };

  // ---------- clustering ----------
  V.kmeans = (k, p) => {
    const r = rng(107), C3 = [[-2.4, 1, -1], [2.2, 1.8, -0.5], [0, 0.8, 2.4]], pts = [];
    for (let i = 0; i < 300; i++) { const c = C3[i % 3]; pts.push([c[0] + gs(r) * 0.75, Math.max(0.1, c[1] + gs(r) * 0.6), c[2] + gs(r) * 0.75]); }
    const cl = k.cloud(pts, P.grey, 0.26);
    let cen = [[-0.5, 2.5, -2.5], [0.4, 2.4, -2.2], [0.2, 2.2, -1.8]]; const hist = [cen], asg = [];
    for (let it = 0; it < 8; it++) { const a = pts.map((q) => { let b = 0, bd = 1e9; cen.forEach((c, j) => { const d = (q[0] - c[0]) ** 2 + (q[1] - c[1]) ** 2 + (q[2] - c[2]) ** 2; if (d < bd) { bd = d; b = j; } }); return b; }); asg.push(a); cen = cen.map((c, j) => { const m = pts.filter((_, i) => a[i] === j); return m.length ? [0, 1, 2].map((d) => m.reduce((s, q) => s + q[d], 0) / m.length) : c; }); hist.push(cen); }
    const cm = [0, 1, 2].map((j) => k.ownDot(hist[0][j], CL[j], 0.26)); k.floor(10, 20);
    const L = k.label('', [0, 4.2, 0], 'big');
    return { cam: [7, 5, 7], look: [0, 1, 0], spin: 0.12, period: 11, snap: 9, up(t) { const s = seg(mod(t, 11), 0.5, 9) * 8, it = Math.min(7, Math.floor(s)), f = ease(s - it); cm.forEach((m, j) => m.position.set(...lerp3(hist[it][j], hist[it + 1][j], f))); cl.setC(asg[it].map((a) => CL[a])); L.set(`K-Means (k = 3) · iteration ${it + 1}: assign → move centroids`); } };
  };

  V.dendro = (k) => {
    const r = rng(109), pts = []; [[-3.2, 1.6], [-2.2, -1.2], [-1.2, 1.2]].forEach((c) => { for (let i = 0; i < 4; i++) pts.push([c[0] + gs(r) * 0.4, c[1] + gs(r) * 0.4]); });
    pts.forEach((q, i) => { k.dot([q[0], q[1], 0], CL[Math.floor(i / 4)], 0.1); k.label(String(i), [q[0] + 0.25, q[1] + 0.25, 0], 'ax'); });
    let cl = pts.map((q, i) => ({ ids: [i], c: q, x: 0.6 + i * 0.36, h: 0 })); const merges = [];
    const order = []; // leaf order via simple average linkage, recorded merges
    while (cl.length > 1) { let b = null; for (let i = 0; i < cl.length; i++) for (let j = i + 1; j < cl.length; j++) { let s = 0; cl[i].ids.forEach((a) => cl[j].ids.forEach((bb) => (s += Math.hypot(pts[a][0] - pts[bb][0], pts[a][1] - pts[bb][1])))); const d = s / (cl[i].ids.length * cl[j].ids.length); if (!b || d < b.d) b = { i, j, d }; } const A = cl[b.i], B = cl[b.j]; merges.push({ A, B, d: b.d }); const n = { ids: [...A.ids, ...B.ids], c: null, h: b.d, A, B }; cl = cl.filter((_, q) => q !== b.i && q !== b.j); cl.push(n); }
    const place = (n) => { if (!n.A) { order.push(n); return; } place(n.A); place(n.B); }; place(cl[0]);
    order.forEach((n, i) => { n.x = 0.6 + i * 0.36; });
    const xOf = (n) => (n.A ? (xOf(n.A) + xOf(n.B)) / 2 : n.x), H = (n) => -2.6 + n.h * 1.5;
    order.forEach((n) => k.label(String(n.ids[0]), [n.x, -2.9, 0], 'ax'));
    const segsM = merges.map((m) => { const nn = { A: m.A, B: m.B, h: m.d }; const pa = [[xOf(m.A), H(m.A), 0], [xOf(m.A), H(nn), 0], [xOf(m.B), H(nn), 0], [xOf(m.B), H(m.B), 0]]; return k.line(pa, P.amber, 0); });
    k.board(10, 7); k.rod([4.9, -2.6, 0], [4.9, 2.8, 0], 0x8893a3, 0.012); k.label('merge distance', [4.4, 3.1, 0], 'ax');
    const L = k.label('', [0, 3.6, 0], 'big');
    return { cam: [0, 0.4, 10.5], sway: 0.15, period: 10, snap: 8.5, up(t) { const n = Math.floor(seg(mod(t, 10), 0.4, 8) * merges.length); segsM.forEach((s, i) => (s.material.opacity = i < n ? 1 : 0)); L.set(`agglomerative (average linkage) · merges ${n} / ${merges.length}`); } };
  };

  V.dbscan = (k) => {
    const r = rng(113), pts = [];
    for (let i = 0; i < 110; i++) { const a = Math.PI * (i / 110); pts.push([Math.cos(a) * 2 - 1 + gs(r) * 0.12, Math.sin(a) * 2 - 0.5 + gs(r) * 0.12]); }
    for (let i = 0; i < 110; i++) { const a = Math.PI * (i / 110); pts.push([1 - Math.cos(a) * 2 + gs(r) * 0.12, 0.5 - Math.sin(a) * 2 + gs(r) * 0.12]); }
    for (let i = 0; i < 14; i++) pts.push([(r() - 0.5) * 8, (r() - 0.5) * 6]);
    const eps = 0.45, minPts = 4, nb = (i) => pts.map((_, j) => j).filter((j) => Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) <= eps);
    const lab = pts.map(() => -2), when = pts.map(() => 999); let c = -1, tick = 0;
    pts.forEach((_, i) => { if (lab[i] !== -2) return; const N = nb(i); if (N.length < minPts) { lab[i] = -1; return; } c++; lab[i] = c; when[i] = tick++; const q = [...N]; while (q.length) { const j = q.shift(); if (lab[j] === -1) { lab[j] = c; when[j] = tick++; } if (lab[j] !== -2) continue; lab[j] = c; when[j] = tick++; const N2 = nb(j); if (N2.length >= minPts) q.push(...N2); } });
    const ds = pts.map((q) => k.ownDot([q[0], 0.1, q[1]], P.grey, 0.09)); k.floor(10, 20);
    const ring = k.ring([0, 0.02, 0], eps, P.white, 0.02); const L = k.label('DBSCAN (eps = 0.45, min_samples = 4): grey = noise', [0, 2.4, -3], 'big');
    void L;
    return { cam: [0, 8, 6], sway: 0.25, period: 10, snap: 8.5, up(t) { const s = seg(mod(t, 10), 0.3, 8) * tick; ds.forEach((d, i) => k.color(d, lab[i] >= 0 && when[i] < s ? CL[lab[i] % 4] : P.grey)); const cur = when.findIndex((w) => Math.abs(w - Math.floor(s)) < 0.5); if (cur >= 0) ring.position.set(pts[cur][0], 0.03, pts[cur][1]); } };
  };

  // ---------- imbalanced data ----------
  V.smote = (k, p) => {
    const r = rng(127), maj = [], min = [];
    for (let i = 0; i < 140; i++) maj.push([gs(r) * 1.6 - 0.8, gs(r) * 1.4]);
    for (let i = 0; i < 12; i++) min.push([2.2 + gs(r) * 0.6, 1 + gs(r) * 0.6]);
    const mj = maj.map((q) => k.ownDot([q[0], q[1], 0], P.blue, 0.08)); min.forEach((q) => k.dot([q[0], q[1], 0], P.red, 0.12));
    const syn = []; for (let i = 0; i < 60; i++) { const a = min[i % 12], nn = min.map((q, j) => ({ j, d: Math.hypot(q[0] - a[0], q[1] - a[1]) })).sort((u, v) => u.d - v.d)[1 + Math.floor(r() * 3)]; const b = min[nn.j], g = r(); syn.push({ a, b, p: [a[0] + g * (b[0] - a[0]), a[1] + g * (b[1] - a[1])], m: k.ownDot([a[0], a[1], 0.02], P.amber, 0.08), d: i * 0.07 }); }
    k.board(10, 7); const L = k.label('', [0, 3.3, 0], 'big'), under = p.mode === 'under';
    return { cam: [0, 0.3, 10.5], sway: 0.2, period: 9, snap: 7, up(t) { const tt = mod(t, 9); if (under) { syn.forEach((s) => (s.m.visible = false)); const keep = ease(seg(tt, 1, 4)); mj.forEach((m, i) => (m.material.opacity = i % 11 < 1 ? 1 : 1 - keep * 0.95)); L.set(`RandomUnderSampler: majority ${Math.round(140 - keep * 127)} vs minority 12`); return; } let n = 0; syn.forEach((s) => { const u = ease(seg(tt, 1 + s.d, 1.6 + s.d)); s.m.position.set(lerp(s.a[0], s.p[0], u), lerp(s.a[1], s.p[1], u), 0.02); s.m.visible = tt > 1 + s.d; if (u > 0.9) n++; }); L.set(`SMOTE: minority 12 + ${n} synthetic (amber) vs majority 140`); } };
  };
})();
