/* ML Field Guide — viewer */
{
  const B = window.BOOK, pages = B.pages, chs = B.chapters;
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const chOf = (p) => chs.find((c) => c.id === p.ch) || chs[0];
  let cur = 0, handle = null;

  // ---- sidebar ----
  function renderSide() {
    const q = ($('#q').value || '').trim().toLowerCase();
    let html = '';
    chs.forEach((c) => {
      const ps = pages.map((p, i) => ({ p, i })).filter(({ p }) => p.ch === c.id && (p.k === 'chap' || p.k === 'topic' || p.k === 'end'));
      const shown = ps.filter(({ p }) => !q || (p.title + ' ' + (p.sub || '') + ' ' + (p.text || '')).toLowerCase().includes(q));
      if (!shown.length) return;
      html += `<div class="line" style="--lc:${c.color}"><h4><span style="color:${c.fg}">${c.n === 0 ? 'Start' : 'Line ' + c.n}</span>${esc(c.title)}</h4>`;
      shown.forEach(({ p, i }) => { html += `<button class="st ${p.k === 'chap' ? 'op' : ''}" data-i="${i}"><small>${p.v ? p.v : ''}</small><span>${esc(p.k === 'chap' ? 'Overview' : p.title)}</span></button>`; });
      html += '</div>';
    });
    $('#nav').innerHTML = html || '<p style="padding:0 16px;color:var(--mute)">No topic matches that search.</p>';
    markSide();
  }
  function markSide() { document.querySelectorAll('.st').forEach((b) => b.classList.toggle('on', +b.dataset.i === cur)); const on = $('.st.on'); if (on) on.scrollIntoView({ block: 'nearest' }); }

  // ---- page templates ----
  function metroSVG() {
    const W = 1000, rowH = 120, per = 3, segW = 270, x0 = 70, rows = Math.ceil(chs.filter((x) => x.n).length / per);
    let s = `<svg class="metro" viewBox="0 0 ${W} ${rows * rowH + 40}" role="img" aria-label="Course map">`;
    const pos = (i) => { const r = Math.floor(i / per), c = i % per, dir = r % 2 ? -1 : 1, cc = dir > 0 ? c : per - 1 - c; return { r, a: x0 + cc * (segW + 40) + (dir > 0 ? 0 : segW), b: x0 + cc * (segW + 40) + (dir > 0 ? segW : 0), y: 50 + r * rowH }; };
    const mc = chs.filter((x) => x.n);
    mc.forEach((c, i) => {
      const p = pos(i);
      if (i > 0) { const q = pos(i - 1); s += q.r === p.r ? `<line x1="${q.b}" y1="${q.y}" x2="${p.a}" y2="${p.y}" stroke="#8893a3" stroke-width="4" stroke-dasharray="2 8" stroke-linecap="round"/>` : `<path d="M${q.b} ${q.y} C ${q.b + (q.r % 2 ? -50 : 50)} ${q.y}, ${p.a + (q.r % 2 ? -50 : 50)} ${p.y}, ${p.a} ${p.y}" fill="none" stroke="#8893a3" stroke-width="4" stroke-dasharray="2 8" stroke-linecap="round"/>`; }
      s += `<line x1="${p.a}" y1="${p.y}" x2="${p.b}" y2="${p.y}" stroke="${c.color}" stroke-width="12" stroke-linecap="round"/>`;
      const n = Math.min(c.count, 12);
      for (let k = 0; k < n; k++) { const x = p.a + ((p.b - p.a) * (k + 0.5)) / n; s += `<circle cx="${x}" cy="${p.y}" r="5" fill="var(--bg)" stroke="${c.color}" stroke-width="3"/>`; }
      const mx = (p.a + p.b) / 2;
      s += `<a href="#p${c.first}" data-go="${c.first}"><text x="${mx}" y="${p.y - 20}" text-anchor="middle" font-size="17" font-weight="800" fill="currentColor">${esc(c.short || c.title)}</text><text x="${mx}" y="${p.y + 32}" text-anchor="middle" font-size="14" fill="var(--mute)">${c.n ? 'Line ' + c.n + ' · ' : ''}${c.count} stops</text></a>`;
    });
    return s + '</svg>';
  }
  const figHTML = (p) => `<div class="figw"><div class="fig" id="fig"></div><div class="figbar"><button class="nb" id="pp" aria-label="Pause animation">Pause</button><button class="nb" id="rp" aria-label="Replay animation">Replay</button><span class="cap">${esc(p.cap || 'Drag to rotate the view.')}</span></div></div>`;
  function pager(i) {
    const a = pages[i - 1], b = pages[i + 1];
    return `<div class="pager">${a ? `<button data-i="${i - 1}"><small>Previous</small>${esc(a.title)}</button>` : '<span></span>'}${b ? `<button data-i="${i + 1}"><small>Next</small>${esc(b.title)}</button>` : ''}</div>`;
  }
  function pageHTML(p, i) {
    const c = chOf(p);
    if (p.k === 'cover') return `<section class="cover"><div><div class="kick"><span class="chip">Based on CampusX · 100 Days of Machine Learning</span></div><h1>${esc(p.title)}</h1><p class="lede">${esc(p.sub)}</p><div class="stats"><div><b>${B.videos}</b>videos covered</div><div><b>${chs.length - 1}</b>lines (chapters)</div><div><b>${pages.length}</b>pages</div><div><b>${B.vizCount}</b>3D models</div></div><button class="go" data-i="1">Open the course map</button><div class="art">${p.html || ''}</div></div>${figHTML(p)}</section>`;
    if (p.k === 'map') return `<div class="kick"><span class="chip">Course map</span></div><h1>${esc(p.title)}</h1><p class="vid">${esc(p.sub)}</p>${metroSVG()}<div class="legend">${chs.filter((x) => x.n).map((x) => `<button data-i="${x.first}"><i style="background:${x.color}"></i><span><b>Line ${x.n}</b> · ${esc(x.title)}</span></button>`).join('')}</div><div class="art">${p.html || ''}</div>${pager(i)}`;
    if (p.k === 'chap') {
      const list = pages.map((q, j) => ({ q, j })).filter(({ q }) => q.ch === p.ch && q.k === 'topic');
      return `<div class="chop"><div class="num">${c.n ? 'Line ' + c.n : ''}${list.length ? ` · ${list.length} stops` : ''}</div><h1>${esc(p.title)}</h1></div><div class="grid"><div class="art">${p.html || ''}<h2>Stops on this line</h2><ul class="stations">${list.map(({ q, j }) => `<li data-i="${j}">${q.v ? `<b>${q.v}.</b> ` : ''}${esc(q.title)}</li>`).join('')}</ul></div>${figHTML(p)}</div>${pager(i)}`;
    }
    const yt = p.v ? `<a href="https://www.youtube.com/playlist?list=${esc(B.list)}">${esc(p.sub)}</a>` : esc(p.sub || '');
    return `<div class="kick"><span class="chip">${c.n ? 'Line ' + c.n : 'Extra'} · ${esc(c.short || c.title)}</span>${p.v ? `<span class="chip ghost">Video ${p.v} of ${B.videos}</span>` : ''}${p.extra ? '<span class="chip ghost">2026 update</span>' : ''}</div><h1>${esc(p.title)}</h1><p class="vid">${p.sub ? 'Video: ' + yt : ''}</p><div class="grid"><div class="art">${p.html}</div>${figHTML(p)}</div>${pager(i)}`;
  }

  // ---- show a page ----
  function show(i, push = true) {
    i = Math.max(0, Math.min(pages.length - 1, i | 0)); cur = i;
    const p = pages[i], c = chOf(p);
    document.documentElement.style.setProperty('--c', c.color); document.documentElement.style.setProperty('--cfg', c.fg || '#fff');
    const el = $('#page'); el.innerHTML = pageHTML(p, i);
    el.querySelectorAll('pre').forEach((pre) => { const b = document.createElement('button'); b.className = 'copy'; b.textContent = 'Copy'; b.onclick = () => { navigator.clipboard?.writeText(pre.innerText.replace(/Copy$/, '')).then(() => (b.textContent = 'Copied'), () => (b.textContent = 'Select & copy')); }; pre.appendChild(b); });
    el.querySelectorAll('table').forEach((t) => { if (!t.parentElement.classList.contains('tw')) { const w = document.createElement('div'); w.className = 'tw'; t.replaceWith(w); w.appendChild(t); } });
    const fig = $('#fig');
    if (fig && window.VIZ) { handle = window.VIZ.mount(fig, p.viz || 'hero', p.vp || {}); const pp = $('#pp'); pp.onclick = () => { if (!handle) return; handle.pause(!handle.paused); pp.textContent = handle.paused ? 'Play' : 'Pause'; }; $('#rp').onclick = () => { handle && handle.restart(); pp.textContent = 'Pause'; }; }
    $('#count').textContent = `${i + 1} / ${pages.length}`;
    $('#bar').style.width = ((i + 1) / pages.length) * 100 + '%';
    $('#prev').disabled = i === 0; $('#next').disabled = i === pages.length - 1;
    $('.main').scrollTop = 0;
    document.title = (p.k === 'cover' ? 'ML Field Guide' : p.title + ' · ML Field Guide');
    if (push && location.hash !== '#p' + i) history.replaceState(null, '', '#p' + i);
    try { localStorage.setItem('mlfg-page', i); } catch (e) {}
    markSide(); $('.side').classList.remove('open');
    window.dispatchEvent(new CustomEvent('mlfg:page', { detail: { index: i } }));
  }

  // ---- events ----
  document.addEventListener('click', (e) => {
    const t = e.target.closest('[data-i],[data-go]'); if (!t) return;
    e.preventDefault(); show(+(t.dataset.i ?? t.dataset.go));
  });
  $('#prev').onclick = () => show(cur - 1); $('#next').onclick = () => show(cur + 1);
  $('#menu').onclick = () => $('.side').classList.toggle('open');
  $('#q').oninput = renderSide;
  document.addEventListener('keydown', (e) => { if (e.target.closest('input,textarea')) return; if (e.key === 'ArrowRight') show(cur + 1); if (e.key === 'ArrowLeft') show(cur - 1); });
  window.addEventListener('hashchange', () => { const m = location.hash.match(/^#p(\d+)$/); if (m && +m[1] !== cur) show(+m[1], false); });

  renderSide();
  let start = 0; const m = location.hash.match(/^#p(\d+)$/);
  if (m) start = +m[1]; else { try { start = +(localStorage.getItem('mlfg-page') || 0); } catch (e) {} }
  show(start);
}
