// Builds pages.js from content/*.md  (node build.js)
const fs = require('fs'), path = require('path');
const T = '';
const { marked } = require(T + 'marked');
const katex = require(T + 'katex');
const dir = path.join(__dirname, 'content');
const videos = fs.readFileSync(path.join(__dirname, 'videos.txt'), 'utf8').trim().split('\n');
const LIST = 'PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH';

function attrs(s) { const o = {}; s.replace(/(\w+)=(\{[^}]*\}|"([^"]*)"|\S+)/g, (_, k, v, q) => { o[k] = q !== undefined ? q : v; }); return o; }
function md(src) {
  const math = [];
  const keep = (tex, display) => { math.push(katex.renderToString(tex, { displayMode: display, throwOnError: false, strict: false })); return `@@M${math.length - 1}@@`; };
  // protect code blocks from math replacement
  const code = []; src = src.replace(/```[\s\S]*?```/g, (m) => { code.push(m); return `@@C${code.length - 1}@@`; });
  src = src.replace(/`[^`\n]+`/g, (m) => { code.push(m); return `@@C${code.length - 1}@@`; });
  src = src.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => '\n\n' + keep(t.trim(), true) + '\n\n');
  src = src.replace(/(^|[^\\$])\$([^$\n]+?)\$/g, (_, a, t) => a + keep(t, false));
  src = src.replace(/@@C(\d+)@@/g, (_, i) => code[+i]);
  // custom blocks
  const keys = [], news = [];
  src = src.split('\n').filter((l) => { if (l.startsWith('KEY: ')) { keys.push(l.slice(5)); return false; } if (l.startsWith('NEW: ')) { news.push(l.slice(5)); return false; } return true; }).join('\n');
  let html = marked.parse(src);
  if (news.length) html += `<div class="new"><b>2026 update.</b> ${news.map((n) => marked.parseInline(n)).join(' ')}</div>`;
  if (keys.length) html += `<div class="keys"><h3>Key takeaways</h3><ul>${keys.map((k) => '<li>' + marked.parseInline(k) + '</li>').join('')}</ul></div>`;
  html = html.replace(/@@M(\d+)@@/g, (_, i) => math[+i]);
  return html;
}

const chapters = [], pages = [], seen = new Set();
const files = fs.readdirSync(dir).filter((f) => f.endsWith('.md')).sort();
for (const f of files) {
  const txt = fs.readFileSync(path.join(dir, f), 'utf8');
  const blocks = txt.split(/^(?=@(?:chapter|page|extra|cover|map|end)\b)/m).filter((b) => b.trim());
  for (const b of blocks) {
    const nl = b.indexOf('\n'); const head = b.slice(0, nl < 0 ? b.length : nl); let rest = nl < 0 ? '' : b.slice(nl + 1);
    const kind = head.match(/^@(\w+)/)[1]; const a = attrs(head.replace(/^@\w+/, ''));
    let cap = '', vp = a.vp ? JSON.parse(a.vp) : {};
    const dash = rest.indexOf('\n---\n');
    if (dash >= 0 || rest.startsWith('---\n')) {
      const meta = rest.startsWith('---\n') ? '' : rest.slice(0, dash); rest = rest.startsWith('---\n') ? rest.slice(4) : rest.slice(dash + 5);
      meta.split('\n').forEach((l) => { if (l.startsWith('cap:')) cap = l.slice(4).trim(); if (l.startsWith('vp:')) vp = JSON.parse(l.slice(3)); });
    }
    if (kind === 'chapter') {
      const c = { id: a.id, n: +a.n, title: a.title, short: a.short || a.title, color: a.color, fg: a.fg || '#fff', count: 0, first: pages.length };
      chapters.push(c);
      if (a.nopage) continue;
      pages.push({ k: 'chap', ch: c.id, title: a.title, viz: a.viz, vp, cap, html: md(rest) });
      continue;
    }
    const ch = chapters[chapters.length - 1];
    const p = { k: kind === 'page' ? 'topic' : kind === 'extra' ? 'topic' : kind, ch: ch.id, title: a.title, viz: a.viz, vp, cap, html: md(rest) };
    if (a.sub) p.sub = a.sub;
    if (kind === 'extra') p.extra = true;
    if (a.v) { p.v = +a.v; p.sub = videos[p.v - 1]; if (seen.has(p.v)) throw new Error('dup video ' + p.v); seen.add(p.v); }
    p.text = rest.replace(/[`$#*>\-]/g, ' ').slice(0, 400);
    if (p.k === 'topic') ch.count++;
    pages.push(p);
  }
}
const missing = videos.map((_, i) => i + 1).filter((v) => !seen.has(v));
const vizUsed = new Set(pages.map((p) => p.viz + JSON.stringify(p.vp)));
const out = { videos: videos.length, list: LIST, chapters, pages, vizCount: vizUsed.size };
fs.writeFileSync(path.join(__dirname, 'pages.js'), 'window.BOOK=' + JSON.stringify(out) + ';\n');
console.log(`pages ${pages.length} · chapters ${chapters.length} · videos covered ${seen.size}/${videos.length} · viz variants ${vizUsed.size}`);
if (missing.length) console.log('MISSING videos:', missing.join(','));
