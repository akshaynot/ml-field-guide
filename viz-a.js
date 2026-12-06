/* Visuals part A: foundations, data, EDA, feature engineering */
(function () {
  const { V, P, CL, rng, gs, clamp, lerp, ease, seg, lerp3 } = window.VIZ;
  const mod = (t, p) => ((t % p) + p) % p;

  // Cover: a galaxy of points condensing into three clusters
  V.hero = (k) => {
    const r = rng(7), N = 900, C = [[-2.2, 0.6, -1], [2.1, -0.4, 0.4], [0, 1.6, 2]];
    const lab = [], a = [], b = [];
    for (let i = 0; i < N; i++) { const c = i % 3; lab.push(CL[c]); a.push([gs(r) * 4, gs(r) * 2.5, gs(r) * 4]); b.push([C[c][0] + gs(r) * 0.55, C[c][1] + gs(r) * 0.55, C[c][2] + gs(r) * 0.55]); }
    const cl = k.cloud(a, lab, 0.17);
    k.floor(14, 28, -2.6);
    return { cam: [7, 4, 9], spin: 0.12, period: 10, snap: 4.5, up(t) { const u = ease(seg(mod(t, 10), 1, 4)) * (1 - ease(seg(mod(t, 10), 8, 9.8))); cl.setP(a.map((p, i) => lerp3(p, b[i], u))); } };
  };

  // Learning from data: points + a line that learns
  V.learn = (k) => {
    const r = rng(3), xs = [], ys = [];
    for (let i = 0; i < 28; i++) { const x = -4 + 8 * r(); xs.push(x); ys.push(0.55 * x + 0.4 + gs(r) * 0.55); }
    k.board(10, 7);
    xs.forEach((x, i) => k.dot([x, ys[i], 0], P.blue, 0.11));
    const ln = k.rod([-4.5, 0, 0], [4.5, 0, 0], P.amber, 0.04);
    const L = k.label('', [2.6, 3, 0], 'big');
    k.label('data (experience)', [-3.2, 3, 0], 'ax');
    // gradient descent path on (m, b)
    let m = -0.6, b = 2, path = [];
    for (let s = 0; s < 120; s++) { let gm = 0, gb = 0; xs.forEach((x, i) => { const e = m * x + b - ys[i]; gm += e * x; gb += e; }); m -= 0.004 * gm; b -= 0.02 * gb; path.push([m, b]); }
    return { cam: [0, 0.6, 11], sway: 0.25, period: 8, snap: 6, up(t) { const i = Math.min(119, Math.floor(seg(mod(t, 8), 0.5, 5.5) * 119)); const [mm, bb] = path[i]; k.setRod(ln, [-4.5, mm * -4.5 + bb, 0], [4.5, mm * 4.5 + bb, 0]); L.set(`rule learned: y = ${mm.toFixed(2)}x + ${bb.toFixed(2)}`); } };
  };

  // AI ⊃ ML ⊃ DL nested discs (exploded)
  V.venn = (k) => {
    const d = [k.disc([0, 0, 0], 3.2, P.blue, 0.35), k.disc([0.4, 0, 0.3], 2.2, P.amber, 0.45), k.disc([0.7, 0, 0.5], 1.2, P.red, 0.6)];
    const L = [k.label('Artificial Intelligence', [-2.2, 0, 2.2], 'big'), k.label('Machine Learning', [-0.9, 0, 1.9], 'big'), k.label('Deep Learning', [0.6, 0, 1.5], 'big')];
    const LP = [[2.6, 2.2], [1.9, 1.5], [1.3, 0.9]];
    const r1 = d.map((x) => k.ring([0, 0, 0], 1, P.white, 0.01));
    return { cam: [8, 3.4, 8], look: [0, 1.1, 0], sway: 0.3, period: 8, snap: 3.6, up(t) { const u = 0.5 - 0.5 * Math.cos(t * 0.8); d.forEach((m, i) => { m.position.y = i * u * 1.3; }); L.forEach((l, i) => { l.at([LP[i][0], i * u * 1.3 + 0.15, LP[i][1]]); }); r1.forEach((x) => (x.visible = false)); } };
  };

  // Four kinds of learning
  V.types = (k) => {
    const r = rng(11), off = [[-3, 0, -2.4], [3, 0, -2.4], [-3, 0, 2.4], [3, 0, 2.4]];
    const names = ['Supervised', 'Unsupervised', 'Semi-supervised', 'Reinforcement'];
    off.forEach((o, i) => { k.plane([o[0], 0, o[2]], 5, 4.2, 0x1b2230, 0.9, [-Math.PI / 2, 0, 0]); k.label(names[i], [o[0], 0.2, o[2] - 2.4], 'big'); });
    const pts = [];
    for (let q = 0; q < 3; q++) { const arr = []; for (let i = 0; i < 40; i++) { const c = i % 2; arr.push({ p: [off[q][0] + (c ? 1 : -1) * (0.9 + r() * 0.9) * (q === 1 ? 1 : 0.9), 0.15, off[q][2] + (r() - 0.5) * 3], c }); } pts.push(arr.map((x) => ({ ...x, m: k.ownDot(x.p, P.grey, 0.11) }))); }
    pts[0].forEach((x) => k.color(x.m, CL[x.c]));
    k.rod([off[0][0], 0.15, off[0][2] - 1.8], [off[0][0], 0.15, off[0][2] + 1.8], P.amber, 0.03);
    const known = pts[2].map((_, i) => i % 8 === 0);
    // RL grid
    const o = off[3]; for (let i = -2; i <= 2; i++) for (let j = -1; j <= 1; j++) k.box([o[0] + i * 0.8, 0.02, o[2] + j * 0.9], [0.7, 0.04, 0.8], 0x2a3341);
    k.box([o[0] + 1.6, 0.3, o[2] - 0.9], [0.35, 0.5, 0.35], P.green); const ag = k.dot([o[0] - 1.6, 0.3, o[2] + 0.9], P.amber, 0.22);
    const route = [[-1.6, 0.9], [-0.8, 0.9], [0, 0.9], [0, 0], [0.8, 0], [0.8, -0.9], [1.6, -0.9]];
    return { cam: [0, 9, 8.5], sway: 0.15, period: 8, snap: 6, up(t) {
      const u = seg(mod(t, 8), 1, 4);
      pts[1].forEach((x) => k.color(x.m, u > 0.5 ? CL[x.c] : P.grey));
      pts[2].forEach((x, i) => k.color(x.m, known[i] ? CL[x.c] : (u > (i % 10) / 10 ? CL[x.c] : P.grey)));
      const s = seg(mod(t, 8), 0.5, 6.5) * (route.length - 1), a = Math.floor(s), f = s - a, A = route[a], B = route[Math.min(a + 1, route.length - 1)];
      ag.position.set(o[0] + lerp(A[0], B[0], f), 0.3, o[2] + lerp(A[1], B[1], f));
    } };
  };

  // Batch vs online learning stream
  V.stream = (k, p) => {
    const online = p.mode === 'online';
    const model = k.ownBox([2.5, 0.8, 0], [1.6, 1.6, 1.6], P.blue, 0.85);
    k.label(online ? 'updates on every new point' : 'retrained on the full batch', [1.5, 2.6, 0], 'big');
    k.label('incoming data', [-3.5, 1.8, 0], 'ax');
    k.floor(12, 24, -0.2);
    const r = rng(5), dots = [];
    for (let i = 0; i < 40; i++) dots.push({ m: k.dot([-5, 0.8, 0], CL[i % 4], 0.1), y: (r() - 0.5) * 1.2, z: (r() - 0.5) * 1.6, d: online ? i * 0.22 : (i % 40) * 0.02 });
    const srv = k.box([5, 0.5, 0], [0.8, 1.2, 0.8], P.grey); k.label('server', [5, 1.5, 0], 'ax');
    return { cam: [0, 4.5, 13], sway: 0.2, period: 10, snap: 3, up(t) {
      const tt = mod(t, 10);
      let glow = 0;
      dots.forEach((d, i) => { const st = online ? d.d : 1 + d.d; const u = seg(tt, st, st + 1.2); d.m.position.set(lerp(-5, 2.5, ease(u)), 0.8 + d.y * (1 - u), d.z * (1 - u)); d.m.visible = u < 1 && tt > st - 0.01; if (u > 0.85 && u < 1) glow = 1; });
      if (!online && tt > 2.4 && tt < 4) glow = 1;
      model.material.emissiveIntensity = 0.15 + glow * 0.9;
      model.rotation.y = t * 0.3;
    } };
  };

  // Ring of labelled stages / items with a travelling pulse
  const RINGS = {
    mldlc: ['Frame the problem', 'Gather data', 'Preprocess', 'EDA', 'Feature engineering', 'Train & select', 'Evaluate', 'Deploy', 'Test & monitor', 'Optimise'],
    apps: ['Retail', 'Banking & fintech', 'Transport', 'Manufacturing', 'Healthcare', 'Consumer internet', 'Agriculture', 'Search & ads'],
    roles: ['Data engineer', 'Data analyst', 'Data scientist', 'ML engineer'],
    challenges: ['Too little data', 'Poor quality', 'Unrepresentative', 'Irrelevant features', 'Overfitting', 'Underfitting', 'Deployment', 'Cost'],
    tools: ['Python 3.12+', 'uv / conda env', 'Jupyter / VS Code', 'Google Colab', 'pandas 3', 'scikit-learn 1.9'],
    frame: ['Business goal', 'Type of ML problem', 'Current solution', 'Data available', 'Metrics', 'Batch or online', 'Check assumptions'],
    profile: ['Overview', 'Variables', 'Interactions', 'Correlations', 'Missing values', 'Duplicates', 'Alerts'],
  };
  V.cycle = (k, p) => {
    const items = RINGS[p.mode] || RINGS.mldlc, n = items.length, R = n > 6 ? 3.6 : 3;
    const nodes = items.map((s, i) => { const a = (i / n) * Math.PI * 2; const pos = [Math.sin(a) * R, 0, Math.cos(a) * R]; const m = k.ownDot(pos, CL[i % 4], 0.28); k.label(s, [pos[0] * 1.22, 0.55, pos[2] * 1.22], 'chip'); return { m, pos }; });
    const pts = []; for (let i = 0; i <= 96; i++) { const a = (i / 96) * Math.PI * 2; pts.push([Math.sin(a) * R, 0, Math.cos(a) * R]); }
    k.tube(pts, 0x3a4555, 0.025);
    const pulse = k.dot([0, 0, 0], P.white, 0.14);
    const core = k.ownDot([0, 0.2, 0], P.blue, 0.55);
    if (p.center) k.label(p.center, [0, 1.2, 0], 'big');
    return { cam: [0, 7, 8], spin: 0.05, period: n * 1.2, snap: 2.2, up(t) {
      const f = (t * 0.12) % 1, a = f * Math.PI * 2; pulse.position.set(Math.sin(a) * R, 0, Math.cos(a) * R);
      const cur = Math.floor(f * n + 0.5) % n; nodes.forEach((nd, i) => nd.m.scale.setScalar(i === cur ? 0.42 : 0.26));
      core.position.y = 0.2 + Math.sin(t) * 0.15;
    } };
  };

  // Generic flow graph with packets: pipelines, column transformer, ensembles
  const FLOWS = {
    pipe: { n: [['raw X', -5, 0], ['impute', -2.5, 0], ['encode', 0, 0], ['scale', 2.5, 0], ['model', 5, 0]], e: [[0, 1], [1, 2], [2, 3], [3, 4]] },
    ct: { n: [['DataFrame', -5, 0], ['num → SimpleImputer', -1.2, 2], ['cat → OneHotEncoder', -1.2, 0], ['ord → OrdinalEncoder', -1.2, -2], ['concat', 2.2, 0], ['model', 5, 0]], e: [[0, 1], [0, 2], [0, 3], [1, 4], [2, 4], [3, 4], [4, 5]] },
    ft: { n: [['x', -4, 0], ['f(x) = log1p(x)', 0, 0], ['f(x)', 4, 0]], e: [[0, 1], [1, 2]] },
    frame: { n: [['Business problem', -5, 1.5], ['ML problem', -2, 1.5], ['Data', 1, 1.5], ['Metric', 4, 1.5], ['Model', 4, -1.5], ['Online/Batch?', 1, -1.5], ['Ship', -2, -1.5]], e: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]] },
    toy: { n: [['placement.csv', -5, 0], ['clean + EDA', -2.5, 0], ['scale', 0, 0], ['LogisticRegression', 2.5, 0], ['pickle / joblib', 5, 0]], e: [[0, 1], [1, 2], [2, 3], [3, 4]] },
    ensemble: { n: [['data', -5, 0], ['model 1', -1, 2.2], ['model 2', -1, 0.7], ['model 3', -1, -0.8], ['model 4', -1, -2.3], ['combine', 3, 0], ['ŷ', 5.5, 0]], e: [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5], [2, 5], [3, 5], [4, 5], [5, 6]] },
    voting: { n: [['data', -5, 0], ['LogisticRegression', -1, 2], ['SVC', -1, 0], ['DecisionTree', -1, -2], ['vote', 3, 0], ['ŷ', 5.5, 0]], e: [[0, 1], [0, 2], [0, 3], [1, 4], [2, 4], [3, 4], [4, 5]] },
    bagging: { n: [['data', -5.5, 0], ['bootstrap 1', -2.5, 2], ['bootstrap 2', -2.5, 0], ['bootstrap 3', -2.5, -2], ['tree 1', 0.5, 2], ['tree 2', 0.5, 0], ['tree 3', 0.5, -2], ['mean / vote', 3.5, 0], ['ŷ', 5.8, 0]], e: [[0, 1], [0, 2], [0, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 7], [6, 7], [7, 8]] },
    boosting: { n: [['data', -5.5, 0], ['weak 1', -3, 0], ['weak 2', -0.5, 0], ['weak 3', 2, 0], ['weighted sum', 4.8, 0]], e: [[0, 1], [1, 2], [2, 3], [3, 4]] },
    cv: { n: [['train set', -5.5, 0], ['fold 1 · val', -2, 2.4], ['fold 2 · val', -2, 1.2], ['fold 3 · val', -2, 0], ['fold 4 · val', -2, -1.2], ['fold 5 · val', -2, -2.4], ['mean ± std', 2.2, 0], ['final test', 5.4, 0]], e: [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [1, 6], [2, 6], [3, 6], [4, 6], [5, 6], [6, 7]] },
    deploy: { n: [['pipeline.joblib', -5.5, 0], ['FastAPI service', -2.5, 1.6], ['Docker image', 0.5, 1.6], ['cloud / server', 3.5, 1.6], ['monitoring', 3.5, -1.6], ['retrain', 0.5, -1.6], ['registry', -2.5, -1.6]], e: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 0]] },
    stacking: { n: [['data', -5.5, 0], ['KNN', -2.5, 2], ['RandomForest', -2.5, 0], ['SVC', -2.5, -2], ['OOF preds', 0.6, 0], ['meta-model', 3.4, 0], ['ŷ', 5.8, 0]], e: [[0, 1], [0, 2], [0, 3], [1, 4], [2, 4], [3, 4], [4, 5], [5, 6]] },
  };
  V.flow = (k, p) => {
    const F = FLOWS[p.mode] || FLOWS.pipe;
    const N = F.n.map(([s, x, y], i) => { const b = k.ownBox([x, y, 0], [0.5, 0.5, 0.5], CL[i % 4], 0.95); k.label(s, [x, y + 0.7, 0], 'chip'); return { b, pos: [x, y, 0] }; });
    F.e.forEach(([a, b]) => k.rod(N[a].pos, N[b].pos, 0x3a4555, 0.02));
    const pk = []; F.e.forEach(([a, b], j) => { for (let q = 0; q < 3; q++) pk.push({ m: k.dot(N[a].pos, P.white, 0.09), a: N[a].pos, b: N[b].pos, o: q / 3 + j * 0.13 }); });
    k.board(13, 7);
    return { cam: [0, 1.2, 12], sway: 0.25, period: 6, snap: 1.3, up(t) { pk.forEach((x) => { const u = (t * 0.35 + x.o) % 1; x.m.position.set(...lerp3(x.a, x.b, u)); }); N.forEach((n, i) => (n.b.rotation.y = t * 0.6 + i)); } };
  };

  // Tensors: 0D → 3D
  V.tensor = (k) => {
    const groups = [];
    const mk = (dims, x0, name) => { const g = []; const [a, b, c] = dims; for (let i = 0; i < a; i++) for (let j = 0; j < b; j++) for (let l = 0; l < c; l++) g.push(k.ownBox([x0 + i * 0.42 - (a - 1) * 0.21, j * 0.42 + 0.2, l * 0.42 - (c - 1) * 0.21], [0.36, 0.36, 0.36], CL[groups.length % 4], 0.9)); groups.push(g); k.label(name, [x0, -0.6, 0], 'chip'); };
    mk([1, 1, 1], -5, '0D · ()');
    mk([4, 1, 1], -2.3, '1D · (4,)');
    mk([4, 4, 1], 1.1, '2D · (4, 4)');
    mk([4, 4, 4], 4.6, '3D · (4, 4, 4)');
    return { cam: [0.5, 5, 13.5], look: [0, 0.6, 0], sway: 0.25, period: 8, snap: 7, up(t) { const tt = mod(t, 8); groups.forEach((g, gi) => g.forEach((b, i) => { const u = ease(seg(tt, gi * 1.4 + i * 0.012, gi * 1.4 + 0.5 + i * 0.012)); b.scale.setScalar(0.36 * u + 0.001); })); } };
  };

  // Data acquisition: rows of cells flying from a source into a table
  V.table = (k, p) => {
    const src = { csv: 'data.csv', json: 'data.json / SQL', api: 'REST API → JSON', scrape: '<html> page', understand: 'df.info() · df.describe()' }[p.mode] || 'data source';
    const R = 7, C = 6, cells = [];
    k.ownBox([-5, 1.5, 0], [1.2, 1.5, 0.3], P.amber, 0.9); k.label(src, [-5, 2.7, 0], 'chip');
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) cells.push({ m: k.ownBox([-5, 1.5, 0], [0.62, 0.36, 0.1], j === 0 ? P.blue : (i === 0 ? P.amber : 0x8fa2bc), 0.9), to: [-0.5 + j * 0.72, 3 - i * 0.46, 0], d: i * 0.25 + j * 0.05 });
    k.label(`df.shape → (${R - 1}, ${C})`, [1.3, -0.6, 0], 'big');
    return { cam: [0, 1.5, 10], sway: 0.3, period: 7, snap: 5, up(t) { const tt = mod(t, 7); cells.forEach((c) => { const u = ease(seg(tt, c.d, c.d + 0.9)); c.m.position.set(...lerp3([-5, 1.5, 0], c.to, u)); c.m.rotation.x = (1 - u) * 3; }); } };
  };

  // Histograms (univariate) incl. small-multiple profile grid
  function distSample(kind, r) { if (kind === 'skew') return Math.exp(gs(r) * 0.6) * 1.2 - 2.4; if (kind === 'bimodal') return (r() < 0.5 ? -1.6 : 1.4) + gs(r) * 0.6; if (kind === 'uniform') return -3 + 6 * r(); return gs(r) * 1.1; }
  function bins(vals, n, lo, hi) { const b = Array(n).fill(0); vals.forEach((v) => { const i = Math.floor(((v - lo) / (hi - lo)) * n); if (i >= 0 && i < n) b[i]++; }); return b; }
  V.hist = (k, p) => {
    const r = rng(9), kinds = p.mode === 'grid' ? ['normal', 'skew', 'bimodal', 'uniform'] : [p.mode || 'normal'];
    const all = [];
    kinds.forEach((kind, gi) => {
      const vals = [...Array(700)].map(() => distSample(kind, r)), b = bins(vals, 18, -3.6, 3.6), mx = Math.max(...b);
      const ox = kinds.length > 1 ? (gi % 2 ? 3.3 : -3.3) : 0, oz = kinds.length > 1 ? (gi < 2 ? -2.6 : 2.6) : 0, sc = kinds.length > 1 ? 0.75 : 1;
      b.forEach((c, i) => { const h = (c / mx) * 3.2 * sc; all.push({ m: k.ownBox([ox + (-3.6 + (i + 0.5) * 0.4) * sc, h / 2, oz], [0.34 * sc, h, 0.6 * sc], CL[gi % 4], 0.9), h, d: i * 0.06 }); });
      k.label(kind === 'skew' ? 'right-skewed' : kind, [ox, 3.6 * sc + 0.3, oz], 'chip');
    });
    k.floor(14, 28);
    return { cam: kinds.length > 1 ? [0, 9, 9] : [3, 4, 8], look: [0, 1, 0], sway: 0.3, period: 8, snap: 5, up(t) { const tt = mod(t, 8); all.forEach((b) => { const u = ease(seg(tt, b.d, b.d + 1)); b.m.scale.y = Math.max(0.001, b.h * u); b.m.position.y = (b.h * u) / 2; }); } };
  };

  // 3D scatter for bivariate / multivariate EDA
  V.scatter3 = (k, p) => {
    const r = rng(21), pts = [], cols = [];
    const corr = p.mode === 'corr';
    for (let i = 0; i < 450; i++) { const c = i % 3; let x, y, z; if (corr) { x = gs(r) * 1.3; y = 0.8 * x + gs(r) * 0.45 + 1.5; z = gs(r) * 1.2; } else { const C = [[-1.4, 1.2, -1], [1.3, 2.2, 0.8], [0.2, 0.8, 1.8]][c]; x = C[0] + gs(r) * 0.6; y = C[1] + gs(r) * 0.5; z = C[2] + gs(r) * 0.6; } pts.push([x, Math.max(0.05, y), z]); cols.push(corr ? P.blue : CL[c]); }
    const cl = k.cloud(pts, cols, 0.26);
    k.axes3(3.2, corr ? ['feature x', 'target y', 'feature z'] : ['sepal length', 'petal width', 'petal length']);
    k.floor(8, 16);
    if (corr) k.label('r ≈ 0.9 (strong positive)', [2, 3.6, 0], 'big');
    return { cam: [6, 4.5, 6.5], look: [0, 1.2, 0], spin: 0.15, period: 10, snap: 2, up(t) { cl.material.size = 0.24 + 0.03 * Math.sin(t * 2); } };
  };

  // Feature scaling: raw cloud → scaled cloud
  V.scale = (k, p) => {
    const mode = p.mode || 'std', r = rng(4), raw = [];
    for (let i = 0; i < 160; i++) raw.push([2.2 + gs(r) * 1.5, 1.4 + gs(r) * 0.35]);
    if (mode === 'robust') for (let i = 0; i < 6; i++) raw.push([7 + r(), 1.4 + gs(r) * 0.3]);
    const xs = raw.map((q) => q[0]), ys = raw.map((q) => q[1]);
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length, sd = (a) => Math.sqrt(mean(a.map((v) => (v - mean(a)) ** 2)));
    const q = (a, f) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(f * (s.length - 1))]; };
    const tf = (a) => {
      if (mode === 'minmax') { const lo = Math.min(...a), hi = Math.max(...a); return a.map((v) => (v - lo) / (hi - lo)); }
      if (mode === 'maxabs') { const m = Math.max(...a.map(Math.abs)); return a.map((v) => v / m); }
      if (mode === 'robust') { const md = q(a, 0.5), iqr = q(a, 0.75) - q(a, 0.25); return a.map((v) => (v - md) / iqr); }
      const m = mean(a), s = sd(a); return a.map((v) => (v - m) / s);
    };
    const tx = tf(xs), ty = tf(ys), S = mode === 'minmax' || mode === 'maxabs' ? 2.6 : 1;
    const from = raw.map((q) => [q[0] - 2.5, q[1] - 1.2, 0]), to = tx.map((v, i) => [v * S - (mode === 'minmax' ? 1.3 : 0), ty[i] * S - (mode === 'minmax' ? 1.3 : 0), 0]);
    const cl = k.cloud(from, raw.map((_, i) => (i >= 160 ? P.red : P.blue)), 0.34);
    k.board(12, 8); k.axes2(-6, 6, 0, 0, 'feature 1', null); k.rod([0, -4, 0], [0, 4, 0], 0x8893a3, 0.015); k.label('feature 2', [0.2, 4.2, 0], 'ax');
    const box = mode === 'minmax' ? [[-1.3, -1.3], [1.3, 1.3]] : mode === 'maxabs' ? [[-2.6, -2.6], [2.6, 2.6]] : null;
    if (box) { const [a, b] = box; k.line([[a[0], a[1], 0], [b[0], a[1], 0], [b[0], b[1], 0], [a[0], b[1], 0], [a[0], a[1], 0]], P.amber); }
    const L = k.label('', [0, 3.5, 0], 'big');
    const name = { std: 'StandardScaler: mean 0, std 1', minmax: 'MinMaxScaler: squeezed into [0, 1]', maxabs: 'MaxAbsScaler: into [−1, 1]', robust: 'RobustScaler: median & IQR (outliers in red)' }[mode];
    return { cam: [0, 0, 14.5], sway: 0.15, period: 7, snap: 5.5, up(t) { const tt = mod(t, 7), u = ease(seg(tt, 1.5, 3.5)) * (1 - ease(seg(tt, 6, 6.9))); cl.setP(from.map((p, i) => lerp3(p, to[i], u))); L.set(u > 0.5 ? name : 'raw features: different units & spread'); } };
  };

  // Encoding / splitting / construction: tokens → numeric columns
  V.encode = (k, p) => {
    const mode = p.mode || 'ohe';
    const cfg = {
      ohe: { rows: ['Red', 'Green', 'Blue', 'Green', 'Red', 'Blue'], cols: ['is_Red', 'is_Green', 'is_Blue'], val: (s) => ['Red', 'Green', 'Blue'].map((c) => +(c === s)) },
      ordinal: { rows: ['Poor', 'Good', 'Excellent', 'Good', 'Poor', 'Excellent'], cols: ['quality → 0 / 1 / 2'], val: (s) => [['Poor', 'Good', 'Excellent'].indexOf(s) / 2] },
      split: { rows: ['A12', 'B7', 'C33', 'A5', 'B21', 'C9'], cols: ['letter', 'number'], val: (s) => [['A', 'B', 'C'].indexOf(s[0]) / 2, +s.slice(1) / 33] },
      construct: { rows: ['SibSp 1 · Parch 0', 'SibSp 0 · Parch 0', 'SibSp 3 · Parch 2', 'SibSp 1 · Parch 1', 'SibSp 0 · Parch 2', 'SibSp 4 · Parch 1'], cols: ['family_size'], val: (s) => { const n = s.match(/\d+/g).map(Number); return [(n[0] + n[1] + 1) / 6]; } },
      date: { rows: ['2026-01-14', '2026-03-02', '2026-06-21', '2026-08-15', '2026-10-31', '2026-12-06'], cols: ['month', 'weekday', 'weekend'], val: (s) => { const d = new Date(s + 'T12:00:00'); return [(d.getMonth() + 1) / 12, d.getDay() / 6, +(d.getDay() === 0 || d.getDay() === 6)]; } },
    }[mode];
    const items = [];
    cfg.rows.forEach((s, i) => { const y = 2.4 - i * 0.9; k.label(s, [-4.4, y, 0], 'chip'); cfg.val(s).forEach((v, j) => { const b = k.ownBox([-4.4, y, 0], [0.7, 0.6, 0.6], CL[j % 4], 0.92); items.push({ b, y, to: [-0.6 + j * 1.8, y, 0], v, d: i * 0.18 + j * 0.1 }); }); });
    cfg.cols.forEach((c, j) => k.label(c, [-0.6 + j * 1.8, 3.4 + (j % 2) * 0.35, 0], 'ax'));
    k.rod([-2.6, 3, 0], [-2.6, -2.6, 0], 0x3a4555, 0.02);
    return { cam: [1, 1.5, 11], look: [-0.5, 0, 0], sway: 0.3, period: 7, snap: 5, up(t) { const tt = mod(t, 7); items.forEach((it) => { const u = ease(seg(tt, 0.5 + it.d, 1.5 + it.d)); it.b.position.set(...lerp3([-4.4, it.y, 0], it.to, u)); const d = lerp(0.6, 0.15 + it.v * 1.1, u); it.b.scale.z = d; it.b.position.z = d / 2 - 0.3; it.b.material.opacity = lerp(0.9, 0.25 + it.v * 0.75, u); }); } };
  };

  // Distribution transforms: skewed histogram → near-normal
  V.transform = (k, p) => {
    const mode = p.mode || 'log', r = rng(13), n = 900;
    const raw = [...Array(n)].map(() => Math.exp(gs(r) * 0.75));
    const f = { log: (x) => Math.log1p(x), sqrt: Math.sqrt, recip: (x) => 1 / x, boxcox: (x) => (x ** 0.1 - 1) / 0.1, yeo: (x) => Math.log1p(x), square: (x) => x * x }[mode] || Math.log;
    const tr = raw.map(f);
    const norm = (a) => { const s = [...a].sort((x, y) => x - y), lo = s[Math.floor(0.01 * n)], hi = s[Math.floor(0.99 * n)]; return a.map((v) => ((v - lo) / (hi - lo)) * 6 - 3); };
    const b1 = bins(norm(raw), 22, -3, 3), b2 = bins(norm(tr), 22, -3, 3), mx = Math.max(...b1, ...b2);
    const bars = b1.map((_, i) => k.ownBox([-3 + (i + 0.5) * (6 / 22), 0, 0], [0.24, 1, 0.8], P.blue, 0.9));
    k.floor(10, 20);
    const L = k.label('', [0, 4, 0], 'big');
    const nm = { log: 'log1p(x)', sqrt: '√x', recip: '1/x', boxcox: 'Box-Cox (λ ≈ 0.1)', yeo: 'Yeo-Johnson', square: 'x²' }[mode];
    return { cam: [2, 3.5, 8], look: [0, 1.2, 0], sway: 0.3, period: 7, snap: 5.5, up(t) { const tt = mod(t, 7), u = ease(seg(tt, 1.5, 3.2)) * (1 - ease(seg(tt, 6, 6.9))); bars.forEach((b, i) => { const h = (lerp(b1[i], b2[i], u) / mx) * 3.4 + 0.01; b.scale.y = h; b.position.y = h / 2; k.color(b, u > 0.5 ? P.green : P.blue); }); L.set(u > 0.5 ? `after ${nm}: closer to normal` : 'before: right-skewed'); } };
  };

  // Binning / discretisation
  V.binning = (k, p) => {
    const mode = p.mode || 'uniform', r = rng(17), n = 120;
    const vals = [...Array(n)].map(() => clamp(Math.exp(gs(r) * 0.55) * 1.6 - 3.2, -3.4, 3.9)).sort((a, b) => a - b);
    let edges;
    if (mode === 'quantile') edges = [0, 0.25, 0.5, 0.75, 1].map((q) => vals[Math.min(n - 1, Math.floor(q * (n - 1)))]);
    else if (mode === 'binarize') edges = [-3.5, -1, 4];
    else if (mode === 'kmeans') edges = [-3.5, -2.1, -0.9, 0.9, 4];
    else edges = [-3.5, -1.65, 0.2, 2.05, 4];
    edges[0] = -3.5; edges[edges.length - 1] = 4;
    edges.slice(1, -1).forEach((e) => { k.plane([e, 1.2, 0], 0.02, 3, P.amber, 0.7); k.rod([e, -0.1, 0], [e, 3, 0], P.amber, 0.02); });
    const binOf = (v) => { for (let i = 1; i < edges.length; i++) if (v <= edges[i]) return i - 1; return edges.length - 2; };
    const cnt = Array(edges.length - 1).fill(0);
    const ds = vals.map((v, i) => { const b = binOf(v), h = cnt[b]++; return { m: k.ownDot([v, 3.5, 0], CL[b % 4], 0.08), v, b, h }; });
    k.rod([-3.6, 0, 0], [4.1, 0, 0], 0x8893a3, 0.015);
    k.label({ uniform: 'equal-width bins', quantile: 'equal-frequency (quantile) bins', kmeans: 'k-means bins', binarize: 'Binarizer(threshold = −1) → 0 / 1' }[mode], [0.3, 4.3, 0], 'big');
    return { cam: [0, 1.8, 9], look: [0.2, 1.6, 0], sway: 0.25, period: 7, snap: 5.5, up(t) { const tt = mod(t, 7); ds.forEach((d, i) => { const u = ease(seg(tt, 0.5 + i * 0.012, 1.8 + i * 0.012)); const bx = (edges[d.b] + edges[d.b + 1]) / 2; const col = Math.floor(d.h / 30), row = d.h % 30; d.m.position.set(lerp(d.v, bx + (col - 0.5) * 0.18, u), lerp(3.5, 0.1 + row * 0.1, u), lerp(0, (col % 2) * 0.2, u)); }); } };
  };

  // Date-time: a year as a spiral; weekends highlighted
  V.dates = (k) => {
    const pts = [], cols = [];
    for (let d = 0; d < 365; d++) { const a = (d / 365) * Math.PI * 2 * 12 / 12 * 1, rr = 2 + (d % 7) * 0.22, w = (d + 4) % 7; const ang = (d / 7) * (Math.PI * 2 / 52) * 7; pts.push([Math.cos(ang) * (2.2 + w * 0.25), (d / 365) * 4, Math.sin(ang) * (2.2 + w * 0.25)]); cols.push(w >= 5 ? P.amber : CL[Math.floor(d / 30.5) % 2 ? 0 : 3]); void a; void rr; }
    const cl = k.cloud(pts, cols, 0.3);
    k.label('Jan', [2.4, 0, 0], 'ax'); k.label('Dec', [2.4, 4, 0], 'ax'); k.label('weekends in amber', [0, 4.8, 0], 'big');
    k.floor(10, 20);
    return { cam: [6, 5, 7], look: [0, 2, 0], spin: 0.2, period: 10, snap: 2, up(t) { cl.material.size = 0.28 + 0.04 * Math.sin(t * 1.5); } };
  };

  // Missing data: a grid with holes that get dropped or filled
  V.missing = (k, p) => {
    const mode = p.mode || 'mean', r = rng(23), R = 9, C = 5;
    const miss = []; for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) miss.push(r() < (j === 2 ? 0.35 : j === 4 ? 0.15 : 0.06));
    const cells = [];
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const m = miss[i * C + j]; const b = k.ownBox([j * 0.95 - 2, 3.6 - i * 0.6, 0], [0.85, 0.5, 0.3], m ? P.red : (j === 2 && mode === 'cat' ? P.amber : 0x6d86a8), m ? 0.35 : 0.9); cells.push({ b, i, j, m }); }
    const rowMiss = [...Array(R)].map((_, i) => cells.some((c) => c.i === i && c.m));
    const ind = mode === 'indicator' ? [...Array(R)].map((_, i) => k.ownBox([C * 0.95 - 2 + 0.3, 3.6 - i * 0.6, 0], [0.85, 0.5, 0.3], miss[i * C + 2] ? P.amber : 0x2e3846, 0.01)) : [];
    if (ind.length) k.label('col3_missing', [C * 0.95 - 1.7, 4.3, 0], 'ax');
    const nm = { cca: 'Complete-case analysis: drop rows with gaps', mean: 'SimpleImputer(strategy="mean" / "median")', cat: 'most_frequent  or  "Missing" category', indicator: 'MissingIndicator adds a 0/1 flag column', random: 'Random-sample imputation from observed values', knn: 'KNNImputer: average of the k nearest rows', mice: 'IterativeImputer (MICE): regress each column, repeat' }[mode];
    k.label(nm, [0, 4.6, 0], 'big');
    const lines = mode === 'knn' ? k.segs(P.amber, 0.8) : null;
    const it = mode === 'mice' ? k.label('', [3.6, -2, 0], 'chip') : null;
    return { cam: [0.5, 0.8, 10], look: [0, 1.2, 0], sway: 0.3, period: 8, snap: 5.5, up(t) {
      const tt = mod(t, 8);
      cells.forEach((c, n) => {
        if (mode === 'cca') { const u = rowMiss[c.i] ? ease(seg(tt, 2, 3.5)) : 0; c.b.position.x = c.j * 0.95 - 2 - u * 9; c.b.material.opacity = (c.m ? 0.35 : 0.9) * (1 - u); return; }
        if (!c.m) return;
        const st = mode === 'mice' ? 1.5 + c.j * 0.6 : 1.5 + n * 0.02, u = ease(seg(tt, st, st + 0.8));
        c.b.material.opacity = lerp(0.35, 0.95, u); k.color(c.b, u > 0.5 ? (mode === 'mice' ? CL[(Math.floor(tt) + c.j) % 4] : P.green) : P.red);
      });
      ind.forEach((b, i) => { b.material.opacity = ease(seg(tt, 4.2 + i * 0.05, 5)) * 0.95; });
      if (lines) { const pairs = []; if (tt > 1 && tt < 4) cells.filter((c) => c.m).slice(0, 3).forEach((c) => { [1, 3].forEach((dr) => { const i2 = (c.i + dr) % R; pairs.push([[c.j * 0.95 - 2, 3.6 - c.i * 0.6, 0.3], [c.j * 0.95 - 2, 3.6 - i2 * 0.6, 0.3]]); }); }); k.setSegs(lines, pairs); }
      if (it) it.set('iteration ' + (1 + (Math.floor(tt / 2) % 4)));
    } };
  };

  // Outliers: strip plot + thresholds
  V.outliers = (k, p) => {
    const mode = p.mode || 'z', r = rng(29);
    const vals = [...Array(220)].map(() => gs(r) * 0.9); [3.4, 3.8, -3.5, 4.3, -3.1, 3.1].forEach((v) => vals.push(v));
    const s = [...vals].sort((a, b) => a - b), q = (f) => s[Math.floor(f * (s.length - 1))];
    let lo, hi, cap = false, name;
    if (mode === 'iqr') { const q1 = q(0.25), q3 = q(0.75), iqr = q3 - q1; lo = q1 - 1.5 * iqr; hi = q3 + 1.5 * iqr; name = 'IQR fences: Q1 − 1.5·IQR, Q3 + 1.5·IQR'; k.ownBox([(q1 + q3) / 2, 1.6, 0], [q3 - q1, 0.8, 0.9], P.blue, 0.35); k.rod([q(0.5), 1.2, 0.46], [q(0.5), 2, 0.46], P.white, 0.03); }
    else if (mode === 'pct') { lo = q(0.01); hi = q(0.99); cap = true; name = 'Winsorize: cap at the 1st and 99th percentile'; }
    else { lo = -3 * 0.9; hi = 3 * 0.9; name = mode === 'intro' ? 'points far from the rest: outliers' : 'z-score: |z| > 3 is an outlier'; }
    [lo, hi].forEach((e) => k.plane([e, 1, 0], 0.03, 2.6, P.red, 0.6));
    const ds = vals.map((v, i) => ({ v, out: v < lo || v > hi, m: k.ownDot([v, 0.3 + r() * 1.3, (r() - 0.5) * 1.6], P.blue, 0.07) }));
    const curve = []; for (let x = -4.5; x <= 4.5; x += 0.1) curve.push([x, 0.1 + Math.exp(-(x * x) / (2 * 0.81)) * 2.2, -1.2]); k.tube(curve, P.amber, 0.025);
    k.rod([-4.8, 0, 0], [4.8, 0, 0], 0x8893a3, 0.015); k.label(name, [0, 3.2, 0], 'big');
    return { cam: [0, 3, 8], look: [0, 1, 0], sway: 0.3, period: 7, snap: 4.5, up(t) { const tt = mod(t, 7); ds.forEach((d) => { if (!d.out) return; k.color(d.m, P.red); d.m.scale.setScalar(0.12); const u = ease(seg(tt, 2.5, 4)); if (cap) d.m.position.x = lerp(d.v, clamp(d.v, lo, hi), u); else if (mode !== 'intro') d.m.material.opacity = 1 - u * 0.9; }); } };
  };

  // Curse of dimensionality: same 25 points in 1D, 2D, 3D
  V.curse = (k) => {
    const r = rng(31), n = 25;
    const g = (d, ox) => { for (let i = 0; i < n; i++) k.dot([ox + (r() - 0.5) * 2.4, d > 1 ? (r() - 0.5) * 2.4 + 1.2 : 1.2, d > 2 ? (r() - 0.5) * 2.4 : 0], CL[d - 1], 0.08); };
    g(1, -4); g(2, 0); g(3, 4);
    k.rod([-5.2, 1.2, 0], [-2.8, 1.2, 0], 0x8893a3, 0.012);
    k.add(new window.THREE.LineSegments(new window.THREE.EdgesGeometry(new window.THREE.PlaneGeometry(2.4, 2.4)), new window.THREE.LineBasicMaterial({ color: 0x8893a3 }))).position.set(0, 1.2, 0);
    k.add(new window.THREE.LineSegments(new window.THREE.EdgesGeometry(new window.THREE.BoxGeometry(2.4, 2.4, 2.4)), new window.THREE.LineBasicMaterial({ color: 0x8893a3 }))).position.set(4, 1.2, 0);
    k.label('1D: crowded', [-4, 3, 0], 'chip'); k.label('2D: sparser', [0, 3, 0], 'chip'); k.label('3D: mostly empty', [4, 3, 0], 'chip');
    return { cam: [0, 3.5, 13], look: [0, 1.2, 0], sway: 0.35, period: 10, snap: 3, up() {} };
  };

  // PCA: cloud → principal axes → projection onto the PC plane
  V.pca = (k) => {
    const r = rng(37), pts = [];
    for (let i = 0; i < 400; i++) { const a = gs(r) * 2.2, b = gs(r) * 0.8, c = gs(r) * 0.25; pts.push([a * 0.8 + b * 0.3, a * 0.45 - b * 0.5 + c * 0.6 + 1.5, a * 0.3 + b * 0.7 - c * 0.7]); }
    const mean = [0, 1, 2].map((d) => pts.reduce((s, p) => s + p[d], 0) / pts.length);
    const X = pts.map((p) => p.map((v, d) => v - mean[d]));
    const C = [0, 1, 2].map((i) => [0, 1, 2].map((j) => X.reduce((s, x) => s + x[i] * x[j], 0) / X.length));
    const pw = (Cm, defl) => { let v = [1, 0.5, 0.3]; for (let it = 0; it < 80; it++) { let w = Cm.map((row) => row.reduce((s, c, j) => s + c * v[j], 0)); defl.forEach((u) => { const d = w.reduce((s, x, i) => s + x * u[i], 0); w = w.map((x, i) => x - d * u[i]); }); const L = Math.hypot(...w); v = w.map((x) => x / L); } const lam = Cm.map((row) => row.reduce((s, c, j) => s + c * v[j], 0)).reduce((s, x, i) => s + x * v[i], 0); return [v, lam]; };
    const [v1, l1] = pw(C, []), [v2, l2] = pw(C, [v1]);
    const proj = X.map((x) => { const a = x.reduce((s, q, i) => s + q * v1[i], 0), b = x.reduce((s, q, i) => s + q * v2[i], 0); return v1.map((_, i) => mean[i] + a * v1[i] + b * v2[i]); });
    const cl = k.cloud(pts, P.blue, 0.2);
    const A1 = k.arrow(mean, mean.map((m, i) => m + v1[i] * Math.sqrt(l1) * 2.2), P.red, 0.04), A2 = k.arrow(mean, mean.map((m, i) => m + v2[i] * Math.sqrt(l2) * 2.2), P.amber, 0.04);
    const nrm = [v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]];
    const pl = k.plane(mean, 9, 5, P.green, 0.0); pl.lookAt(new window.THREE.Vector3(mean[0] + nrm[0], mean[1] + nrm[1], mean[2] + nrm[2]));
    const L1 = k.label('PC1', mean.map((m, i) => m + v1[i] * Math.sqrt(l1) * 2.5), 'chip'), L2 = k.label('PC2', mean.map((m, i) => m + v2[i] * Math.sqrt(l2) * 2.6), 'chip');
    const tot = C[0][0] + C[1][1] + C[2][2]; k.label(`PC1 explains ${(l1 / tot * 100).toFixed(0)}% · PC2 ${(l2 / tot * 100).toFixed(0)}% of variance`, [0, 4.4, 0], 'big');
    k.floor(12, 24, -1.5);
    return { cam: [7, 4, 7], look: mean, spin: 0.1, period: 9, snap: 6, up(t) { const tt = mod(t, 9), g = ease(seg(tt, 0.5, 2)); A1.scale.setScalar(g + 0.001); A1.position.set(...mean.map((m) => m * (1 - g))); A2.scale.setScalar(ease(seg(tt, 1.5, 3)) + 0.001); A2.position.set(...mean.map((m) => m * (1 - ease(seg(tt, 1.5, 3))))); L1.show(g > 0.9); L2.show(tt > 3); const u = ease(seg(tt, 4, 6)) * (1 - ease(seg(tt, 8, 8.9))); pl.material.opacity = 0.22 * u; cl.setP(pts.map((p, i) => lerp3(p, proj[i], u))); } };
  };
})();
