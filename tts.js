/* ML Field Guide — read-aloud player (free, uses the browser's built-in Web Speech API voices) */
{
  const synth = window.speechSynthesis;
  const $ = (s, el = document) => el.querySelector(s);
  const store = { get(k, d) { try { const v = localStorage.getItem('mlfg-tts-' + k); return v === null ? d : v; } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem('mlfg-tts-' + k, v); } catch (e) {} } };

  // ---------- LaTeX → words ----------
  const GREEK = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'varepsilon', 'zeta', 'eta', 'theta', 'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi', 'pi', 'rho', 'sigma', 'tau', 'phi', 'chi', 'psi', 'omega', 'Sigma', 'Delta', 'Omega', 'Phi', 'Theta', 'Lambda'];
  function latexToSpeech(t) {
    let s = ' ' + t + ' ';
    s = s.replace(/\\(left|right|big|Big|bigg|Bigg|displaystyle|textstyle|limits|,|;|!|quad|qquad)\b/g, ' ');
    s = s.replace(/\\(?:text|mathrm|mathbf|operatorname|mathcal|boldsymbol)\{([^{}]*)\}/g, ' $1 ');
    s = s.replace(/\\begin\{cases\}|\\end\{cases\}/g, ' ');
    s = s.replace(/\\underbrace\{([^{}]*)\}_\{([^{}]*)\}/g, ' $1 ');
    s = s.replace(/\\[dt]?frac\s*([A-Za-z0-9])\s*([A-Za-z0-9])/g, ' $1 over $2 ');
    s = s.replace(/\\(hat|bar|tilde)\s*([A-Za-z])(?![A-Za-z])/g, (_, a, b) => ` ${b} ${a} `);
    for (let i = 0; i < 6; i++) {
      s = s.replace(/\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}/g, ' $1 over $2 ');
      s = s.replace(/\\sqrt\{([^{}]*)\}/g, ' square root of $1 ');
      s = s.replace(/\\(hat|bar|tilde)\{([^{}]*)\}/g, (_, a, b) => ` ${b} ${a} `);
      s = s.replace(/\^\{\\top\}|\^\\top/g, ' transpose ');
      s = s.replace(/\^\{?2\}?(?![0-9])/g, ' squared ').replace(/\^\{?3\}?(?![0-9])/g, ' cubed ');
      s = s.replace(/\^\{([^{}]*)\}/g, ' to the power $1 ').replace(/\^([A-Za-z0-9])/g, ' to the power $1 ');
      s = s.replace(/_\{([^{}]*)\}/g, ' $1 ').replace(/_([A-Za-z0-9])/g, ' $1 ');
    }
    const words = { sum: ' the sum of ', prod: ' the product of ', log: ' log ', ln: ' natural log ', exp: ' e to the ', max: ' max ', min: ' min ', arg: ' arg ', mid: ' given ', cap: ' and ', cup: ' or ', le: ' is at most ', leq: ' is at most ', ge: ' is at least ', geq: ' is at least ', ne: ' is not equal to ', neq: ' is not equal to ', approx: ' is approximately ', in: ' in ', to: ' goes to ', rightarrow: ' gives ', Rightarrow: ' implies ', Leftrightarrow: ' if and only if ', infty: ' infinity ', cdot: ' times ', times: ' times ', nabla: ' the gradient of ', partial: ' partial ', forall: ' for all ', neg: ' not ', propto: ' is proportional to ', ldots: ' and so on ', dots: ' and so on ', cdots: ' and so on ', lVert: ' norm of ', rVert: ' ', lvert: ' absolute value of ', rvert: ' ', mathbb: ' ', E: ' expected value ', sim: ' distributed as ', top: ' transpose ', sign: ' sign ', operatorname: ' ' };
    s = s.replace(/\\([A-Za-z]+)/g, (m, w) => (GREEK.includes(w) ? ' ' + w.toLowerCase() + ' ' : words[w] !== undefined ? words[w] : ' ' + w + ' '));
    s = s.replace(/\\\\/g, ', ').replace(/&/g, ' ').replace(/[{}]/g, ' ');
    s = s.replace(/≤/g, ' is at most ').replace(/≥/g, ' is at least ');
    s = s.replace(/\s=\s|=/g, ' equals ').replace(/\+/g, ' plus ').replace(/-/g, ' minus ').replace(/\//g, ' over ').replace(/</g, ' less than ').replace(/>/g, ' greater than ').replace(/\|/g, ' ');
    s = s.replace(/\(/g, ' open bracket ').replace(/\)/g, ' close bracket ');
    s = s.replace(/open bracket ([^()]{1,3}) close bracket/g, ' $1 ');
    return s.replace(/\s+/g, ' ').trim();
  }

  // ---------- page text → reading chunks ----------
  const SEL = 'h1, .lede, .art h2, .art h3, .art p, .art li, .art tr, .keys h3, .stations li, .cap, .vid';
  function speakable(el) {
    const c = el.cloneNode(true);
    c.querySelectorAll('.katex').forEach((k) => { const a = k.querySelector('annotation'); k.replaceWith(' ' + (a ? latexToSpeech(a.textContent) : '') + ' '); });
    c.querySelectorAll('.copy, pre, svg').forEach((x) => x.remove());
    c.querySelectorAll('code').forEach((x) => x.replaceWith(x.textContent.replace(/[_.]/g, ' ').replace(/\(\)/g, '')));
    let t = (el.tagName === 'TR' ? [...c.children].map((td) => td.textContent.trim()).filter(Boolean).join(', ') : c.textContent);
    t = t.replace(/Video: /, 'From the video: ').replace(/→/g, ' to ').replace(/←/g, ' from ').replace(/×/g, ' times ').replace(/≈/g, ' about ').replace(/·/g, ', ').replace(/—|–/g, ', ').replace(/\s+/g, ' ').trim();
    return t;
  }
  function chunks() {
    const page = $('#page'); if (!page) return [];
    const out = [];
    page.querySelectorAll(SEL).forEach((el) => {
      if (el.closest('pre') || el.closest('.copy')) return;
      if (el.tagName === 'P' && el.closest('li')) return;
      if (el.tagName === 'TR' && el.closest('thead')) return;
      const text = speakable(el);
      if (text.length > 1) out.push({ el, parts: split(text) });
      const nx = el.nextElementSibling;
      if (nx && nx.tagName === 'PRE' && !nx.dataset.ttsNote) out.push({ el: nx, parts: ['There is a code example here; it is shown on the page.'] });
    });
    return out;
  }
  function split(t) { // sentences, ≤ 220 chars each (Chrome cuts long utterances off)
    const s = t.split(/(?<=[.!?;:])\s+/).map((x) => x + ' '), out = [];
    let cur = '';
    s.forEach((x) => { if ((cur + x).length > 220 && cur) { out.push(cur.trim()); cur = x; } else cur += x; });
    if (cur.trim()) out.push(cur.trim());
    return out.flatMap((x) => (x.length > 260 ? x.match(/.{1,240}(\s|$)/g) : [x]));
  }

  // ---------- UI ----------
  const ui = document.createElement('div');
  ui.className = 'tts';
  ui.innerHTML = `
    <button class="tts-open" id="tts-open" aria-expanded="false" aria-controls="tts-panel">
      <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M4 9v6h4l5 4V5L8 9H4z" fill="currentColor"/><path d="M16 8.5a5 5 0 0 1 0 7M18.5 6a8.5 8.5 0 0 1 0 12" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round"/></svg>
      <span id="tts-label">Listen</span>
    </button>
    <div class="tts-panel" id="tts-panel" hidden>
      <div class="tts-row">
        <button class="tts-b" id="tts-prev" aria-label="Previous paragraph"><svg viewBox="0 0 24 24" width="18" height="18"><path d="M6 6h2v12H6zM9.5 12 18 18V6z" fill="currentColor"/></svg></button>
        <button class="tts-b tts-main" id="tts-play" aria-label="Play">Play</button>
        <button class="tts-b" id="tts-next" aria-label="Next paragraph"><svg viewBox="0 0 24 24" width="18" height="18"><path d="M16 6h2v12h-2zM6 18l8.5-6L6 6z" fill="currentColor"/></svg></button>
        <button class="tts-b" id="tts-stop" aria-label="Stop"><svg viewBox="0 0 24 24" width="16" height="16"><rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor"/></svg></button>
        <button class="tts-b tts-x" id="tts-close" aria-label="Close player">✕</button>
      </div>
      <div class="tts-prog"><i id="tts-bar"></i></div>
      <label class="tts-f">Voice<select id="tts-voice"></select></label>
      <div class="tts-row2">
        <label class="tts-f">Speed<select id="tts-rate"><option value="0.8">0.8×</option><option value="0.9">0.9×</option><option value="1">1×</option><option value="1.15">1.15×</option><option value="1.3">1.3×</option><option value="1.5">1.5×</option><option value="1.75">1.75×</option></select></label>
        <label class="tts-chk"><input type="checkbox" id="tts-auto"> Continue to next page</label>
      </div>
      <p class="tts-note" id="tts-note">Uses your browser's free built-in voices. "Natural" or "Google" voices sound best.</p>
    </div>`;
  document.body.appendChild(ui);

  const btnOpen = $('#tts-open'), panel = $('#tts-panel'), btnPlay = $('#tts-play'), selVoice = $('#tts-voice'), selRate = $('#tts-rate'), chkAuto = $('#tts-auto'), bar = $('#tts-bar'), label = $('#tts-label'), note = $('#tts-note');

  if (!synth || typeof SpeechSynthesisUtterance === 'undefined') {
    btnOpen.onclick = () => { panel.hidden = !panel.hidden; };
    panel.innerHTML = '<p class="tts-note">Read-aloud needs a browser with speech support (Chrome, Edge, Safari or Firefox on desktop or mobile).</p>';
  } else {
    let voices = [], queue = [], ci = 0, pi = 0, state = 'idle', token = 0, keep = 0, fails = 0;
    selRate.value = store.get('rate', '1'); chkAuto.checked = store.get('auto', '1') === '1';

    function rankVoice(v) {
      let r = 0; const n = v.name;
      if (/natural|neural|online/i.test(n)) r += 50;
      if (/google/i.test(n)) r += 30;
      if (/samantha|daniel|karen|moira|rishi|veena|serena|aria|jenny|guy|sonia|libby|neerja|prabhat/i.test(n)) r += 15;
      if (/^en[-_](IN)/i.test(v.lang)) r += 6;
      if (/^en[-_](US|GB)/i.test(v.lang)) r += 5;
      if (v.localService === false) r += 3;
      return r;
    }
    function loadVoices() {
      const all = synth.getVoices();
      if (!all.length) return;
      const en = all.filter((v) => /^en/i.test(v.lang));
      voices = (en.length ? en : all).sort((a, b) => rankVoice(b) - rankVoice(a) || a.name.localeCompare(b.name));
      const saved = store.get('voice', '');
      selVoice.innerHTML = voices.map((v, i) => `<option value="${i}">${v.name.replace(/[<>&]/g, '')} (${v.lang})</option>`).join('');
      const si = voices.findIndex((v) => v.name === saved);
      selVoice.value = String(si >= 0 ? si : 0);
    }
    loadVoices();
    synth.onvoiceschanged = loadVoices;

    function setState(s) {
      state = s; ui.dataset.state = s;
      btnPlay.textContent = s === 'playing' ? 'Pause' : s === 'paused' ? 'Resume' : 'Play';
      btnPlay.setAttribute('aria-label', btnPlay.textContent);
      label.textContent = s === 'playing' ? 'Reading…' : s === 'paused' ? 'Paused' : 'Listen';
      clearInterval(keep);
      if (s === 'playing') keep = setInterval(() => { if (synth.speaking && !synth.paused) { synth.pause(); synth.resume(); } }, 12000);
    }
    function mark() {
      document.querySelectorAll('.tts-on').forEach((e) => e.classList.remove('tts-on'));
      const c = queue[ci]; if (!c) return;
      c.el.classList.add('tts-on');
      const main = $('.main'), r = c.el.getBoundingClientRect(), mr = main.getBoundingClientRect();
      if (r.top < mr.top + 60 || r.bottom > mr.bottom - 80) main.scrollBy({ top: r.top - mr.top - mr.height / 3, behavior: 'smooth' });
      bar.style.width = (queue.length ? ((ci + 1) / queue.length) * 100 : 0) + '%';
    }
    function speak() {
      const my = ++token;
      if (ci >= queue.length) { finished(); return; }
      const c = queue[ci], text = c.parts[pi];
      mark();
      const u = new SpeechSynthesisUtterance(text);
      const v = voices[+selVoice.value]; if (v) { u.voice = v; u.lang = v.lang; } else u.lang = 'en-US';
      u.rate = +selRate.value; u.pitch = 1;
      u.onend = () => { if (my !== token || state !== 'playing') return; pi++; if (pi >= c.parts.length) { pi = 0; ci++; } speak(); };
      u.onstart = () => { fails = 0; };
      u.onerror = (e) => {
        if (my !== token) return; if (e.error === 'interrupted' || e.error === 'canceled') return;
        fails++;
        if (fails >= 3 || !voices.length) { stop(); note.textContent = voices.length ? 'This voice is not working (' + e.error + '). Pick another voice and press Play.' : 'No speech voices are installed on this device. Install a voice in your system settings, or open the guide in Chrome or Edge.'; return; }
        pi = 0; ci++; if (state === 'playing') setTimeout(speak, 150);
      };
      synth.speak(u);
    }
    function finished() {
      document.querySelectorAll('.tts-on').forEach((e) => e.classList.remove('tts-on'));
      const next = $('#next');
      if (chkAuto.checked && next && !next.disabled) { pendingAuto = true; next.click(); }
      else setState('idle');
    }
    let pendingAuto = false;
    function start() { token++; synth.cancel(); synth.resume(); queue = chunks(); ci = 0; pi = 0; setState('playing'); setTimeout(speak, 80); }
    function jump(d) { if (state === 'idle') return; token++; synth.cancel(); synth.resume(); ci = Math.max(0, Math.min(queue.length - 1, ci + d)); pi = 0; if (state === 'paused') setState('playing'); setTimeout(speak, 80); }
    function stop() { token++; synth.cancel(); setState('idle'); document.querySelectorAll('.tts-on').forEach((e) => e.classList.remove('tts-on')); bar.style.width = '0'; }

    btnOpen.onclick = () => { const open = panel.hidden; panel.hidden = !open; btnOpen.setAttribute('aria-expanded', String(open)); if (open && state === 'idle') { loadVoices(); start(); } };
    btnPlay.onclick = () => {
      if (state === 'playing') { synth.pause(); setState('paused'); }
      else if (state === 'paused') { synth.resume(); setState('playing'); if (!synth.speaking) speak(); }
      else start();
    };
    $('#tts-stop').onclick = stop;
    $('#tts-prev').onclick = () => jump(-1);
    $('#tts-next').onclick = () => jump(1);
    $('#tts-close').onclick = () => { stop(); panel.hidden = true; btnOpen.setAttribute('aria-expanded', 'false'); };
    selVoice.onchange = () => { const v = voices[+selVoice.value]; if (v) store.set('voice', v.name); note.textContent = 'Voice changed.'; if (state === 'playing') jump(0); };
    selRate.onchange = () => { store.set('rate', selRate.value); if (state === 'playing') jump(0); };
    chkAuto.onchange = () => store.set('auto', chkAuto.checked ? '1' : '0');

    // keep reading when the page changes (by auto-continue or by the reader navigating)
    window.addEventListener('mlfg:page', () => {
      if (state === 'idle' && !pendingAuto) return;
      pendingAuto = false;
      token++; synth.cancel(); synth.resume();
      setTimeout(() => { queue = chunks(); ci = 0; pi = 0; setState('playing'); speak(); }, 450);
    });
    document.addEventListener('keydown', (e) => { if (e.target.closest('input,textarea,select')) return; if (e.key === 'l' || e.key === 'L') { e.preventDefault(); if (panel.hidden) btnOpen.click(); else btnPlay.click(); } });
    window.addEventListener('beforeunload', () => synth.cancel());
    window.MLFG_TTS = { chunks: () => chunks().map((c) => c.parts.join(' ')), latexToSpeech };
  }
}
