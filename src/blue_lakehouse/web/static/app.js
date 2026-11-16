const $ = (s) => document.querySelector(s);
const state = { videos: [], scenarios: [], results: [], sel: -1, video: null, env: 'all', event: null, alerts: [], summary: null, view: 'search', af: { sc: '', cat: '', env: '' }, asel: -1 };
const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const api = async (url, opts) => {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
};

// ---------- theme / chrome ----------
const root = document.documentElement;
try { const t = localStorage.getItem('theme'); if (t) root.dataset.theme = t; } catch {}
$('#themeBtn').onclick = () => {
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('theme', root.dataset.theme); } catch {}
};
$('#menuBtn').onclick = () => $('#side').classList.toggle('open');

// ---------- sidebar ----------
function renderVideos() {
  $('#videos').innerHTML = state.videos.map((v) => `
    <li data-id="${esc(v.video_id)}" class="${state.video === v.video_id ? 'on' : ''}">
      <div class="n">${esc(v.name || v.video_id)}</div>
      <div class="m">${fmt(v.duration || 0)} · ${v.n_events ?? (v.events || []).length} events</div>
      <div class="strip">${stripMarks(v.events, v.duration)}</div></li>`).join('') || '<li class="m">No videos</li>';
}
function stripMarks(evs = [], dur = 1, cur) {
  return evs.map((e) => `<i data-e="${esc(e.event_id)}" class="${e.event_id === cur ? 'cur' : ''}" style="left:${(e.start / dur) * 100}%;width:${Math.max(0.5, ((e.end - e.start) / dur) * 100)}%"></i>`).join('');
}
$('#videos').onclick = (ev) => {
  const li = ev.target.closest('li[data-id]');
  if (!li) return;
  state.video = state.video === li.dataset.id ? null : li.dataset.id;
  renderVideos();
  runSearch($('#q').value);
};
function renderScenarios() {
  $('#envChips').innerHTML = ['all', 'indoor', 'outdoor'].map((e) => `<span class="chip ${state.env === e ? 'on' : ''}" data-env="${e}">${e}</span>`).join('');
  const list = state.scenarios.filter((s) => state.env === 'all' || s.env === state.env);
  let cat = null, h = '';
  for (const s of list) {
    if (s.category !== cat) { cat = s.category; h += `<div class="cat">${esc(cat)}</div>`; }
    const off = s.status && s.status !== 'ready';
    h += `<span class="chip ${off ? 'off' : ''}" data-q="${esc(s.query || s.name)}" title="${esc(s.status || '')}">${esc(s.name)}</span>`;
  }
  $('#scenarios').innerHTML = h || '<span class="m">No scenarios</span>';
}
$('#envChips').onclick = (e) => { const c = e.target.closest('[data-env]'); if (c) { state.env = c.dataset.env; renderScenarios(); } };
$('#scenarios').onclick = (e) => { const c = e.target.closest('[data-q]'); if (c) { $('#q').value = c.dataset.q; runSearch(c.dataset.q); } };

$('#upload').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  setStatus(`Uploading ${f.name}…`);
  const fd = new FormData(); fd.append('file', f);
  try { await api('/api/videos', { method: 'POST', body: fd }); await loadVideos(); setStatus('Uploaded. Select it and click “Ingest video”.'); }
  catch (err) { setStatus('Upload failed: ' + err.message); }
};

// ---------- search / grid ----------
function setStatus(t) { $('#status').textContent = t; }
$('#searchForm').onsubmit = (e) => { e.preventDefault(); runSearch($('#q').value); };
let searchSeq = 0;
async function runSearch(query) {
  const seq = ++searchSeq; state.searched = true;
  $('#grid').innerHTML = '<div class="skel card"></div>'.repeat(8);
  setStatus('Searching…');
  const t0 = performance.now();
  try {
    const r = await api('/api/search', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, video_id: state.video, min_rel: +$('#minRel').value, limit: 60 }) });
    if (seq !== searchSeq) return;
    state.results = r.results; state.sel = -1;
    renderGrid();
    setStatus(`${r.results.length} events · server ${r.took_ms} ms · render ${(performance.now() - t0 - r.took_ms).toFixed(0)} ms`);
  } catch (err) { if (seq === searchSeq) { $('#grid').innerHTML = ''; setStatus('Search failed: ' + err.message); } }
}
function renderGrid() {
  $('#grid').innerHTML = state.results.map((e, i) => `
    <article class="card" tabindex="0" data-i="${i}">
      <div class="th"><img loading="lazy" decoding="async" alt="" src="/media/thumb/${encodeURIComponent(e.event_id)}">
        <span class="sc">${(e.score ?? 0).toFixed(2)}</span><span class="t">${fmt(e.start)}–${fmt(e.end)}</span></div>
      <div class="b"><div class="cn">${esc(e.class_name)}</div><div class="vi">${esc(e.video_id)}</div>
        <div class="badges">${(e.badges || []).map((b) => `<span class="badge">${esc(b)}</span>`).join('')}</div></div></article>`).join('')
    || '<p class="m">No events matched.</p>';
}
$('#grid').onclick = (e) => { const c = e.target.closest('.card'); if (c) openEvent(+c.dataset.i); };
$('#grid').onkeydown = (e) => { if (e.key === 'Enter') { const c = e.target.closest('.card'); if (c) openEvent(+c.dataset.i); } };

// ---------- detail / video / overlay ----------
let vid = null, raf = 0;
function bboxAt(tl, t) {
  if (!tl || !tl.length) return null;
  if (t <= tl[0].t) return tl[0].bbox;
  for (let i = 1; i < tl.length; i++) {
    if (t <= tl[i].t) {
      const a = tl[i - 1], b = tl[i], f = (t - a.t) / (b.t - a.t || 1);
      return a.bbox.map((v, k) => v + (b.bbox[k] - v) * f);
    }
  }
  return null; // past the last sample
}
function draw() {
  const cv = $('#ov'), st = $('#stage'), ctx = cv.getContext('2d');
  const dpr = devicePixelRatio || 1, W = st.clientWidth, H = st.clientHeight;
  if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!vid || !state.event || !vid.videoWidth) return;
  // letterbox rect of object-fit: contain
  const s = Math.min(W / vid.videoWidth, H / vid.videoHeight), w = vid.videoWidth * s, h = vid.videoHeight * s, ox = (W - w) / 2, oy = (H - h) / 2;
  const e = state.event, bb = bboxAt(e.bbox_timeline, vid.currentTime) || (e.bbox_timeline?.length ? null : e.bbox);
  if (!bb) return;
  const [x1, y1, x2, y2] = bb;
  ctx.lineWidth = 2; ctx.strokeStyle = '#f59e0b'; ctx.fillStyle = '#f59e0b22';
  ctx.fillRect(ox + x1 * w, oy + y1 * h, (x2 - x1) * w, (y2 - y1) * h);
  ctx.strokeRect(ox + x1 * w, oy + y1 * h, (x2 - x1) * w, (y2 - y1) * h);
  ctx.font = '12px sans-serif'; const lab = `${e.class_name} ${(e.score ?? 0).toFixed(2)}`;
  const tw = ctx.measureText(lab).width + 8;
  ctx.fillStyle = '#f59e0b'; ctx.fillRect(ox + x1 * w, oy + y1 * h - 17, tw, 17);
  ctx.fillStyle = '#000'; ctx.fillText(lab, ox + x1 * w + 4, oy + y1 * h - 5);
}
function loop() {
  draw();
  if (vid && state.event && vid.currentTime >= state.event.end - 0.03 && !vid.paused) vid.pause();
  raf = vid && !vid.paused ? requestAnimationFrame(loop) : 0;
}
function startLoop() { if (!raf) raf = requestAnimationFrame(loop); }

function openEvent(i) {
  const e = state.results[i]; if (!e) return;
  state.sel = i;
  document.querySelectorAll('.card.sel').forEach((c) => c.classList.remove('sel'));
  document.querySelector(`.card[data-i="${i}"]`)?.classList.add('sel');
  showEvent(e);
}
function alertToEvent(a) {
  return { event_id: a.alert_id, alert: a, video_id: a.video_id, start: a.start, end: a.end, score: a.confidence,
    class_name: a.scenario_name, bbox: a.bbox, bbox_timeline: [],
    badges: [a.category, a.env, a.status === 'proxy' ? 'indirect cue' : 'verified'].filter(Boolean),
    verification: { verdict: 'confirmed', confidence: a.confidence, reason: a.vlm_reason || '' } };
}
function openAlert(i) {
  const a = state.shown[i]; if (!a) return;
  state.asel = i;
  document.querySelectorAll('.acard.sel').forEach((c) => c.classList.remove('sel'));
  document.querySelector(`.acard[data-i="${i}"]`)?.classList.add('sel');
  showEvent(alertToEvent(a));
}
function showEvent(e) {
  state.event = e;
  const isAlert = !!e.alert;
  $('#verifyBtn').hidden = isAlert; $('#ingestBtn').hidden = isAlert;
  $('#detail').hidden = false;
  $('#dtitle').textContent = `${e.class_name} · ${e.video_id} · ${fmt(e.start)}–${fmt(e.end)}`;
  $('#dbadges').innerHTML = [`<span class="badge">score ${(e.score ?? 0).toFixed(2)}</span>`, `<span class="badge">${esc(e.class_name)}</span>`,
    ...(e.badges || []).map((b) => `<span class="badge">${esc(b)}</span>`)].join('');
  // video created only on click
  $('#stage video')?.remove();
  vid = document.createElement('video');
  vid.controls = true; vid.muted = true; vid.playsInline = true; vid.preload = 'metadata';
  vid.src = `/media/video/${encodeURIComponent(e.video_id)}#t=${e.start},${e.end}`;
  vid.addEventListener('loadedmetadata', () => { if (vid.currentTime < e.start - 0.1 || vid.currentTime > e.end) vid.currentTime = e.start; draw(); });
  vid.addEventListener('play', () => { if (vid.currentTime >= e.end - 0.05) vid.currentTime = e.start; startLoop(); });
  for (const ev of ['seeked', 'timeupdate', 'pause']) vid.addEventListener(ev, draw);
  $('#stage').prepend(vid);
  renderVerdict(e.verification);
  const v = state.videos.find((x) => x.video_id === e.video_id);
  if (isAlert) {
    const dur = v?.duration || Math.max(e.end * 1.2, 1);
    $('#tl').innerHTML = stripMarks(state.alerts.filter((a) => a.video_id === e.video_id).map((a) => ({ event_id: a.alert_id, start: a.start, end: a.end })), dur, e.event_id);
    $('#tl').dataset.dur = dur;
  } else {
    $('#tl').innerHTML = v ? stripMarks(v.events, v.duration, e.event_id) : '';
    $('#tl').dataset.dur = v?.duration || 1;
  }
}
function renderVerdict(v) {
  const el = $('#verdict');
  if (!v) { el.hidden = true; return; }
  const ok = /confirm|true|yes|pass/i.test(v.verdict);
  el.hidden = false;
  el.innerHTML = `<span class="badge ${ok ? 'ok' : 'bad'}">${esc(v.verdict)}</span> <span class="badge">confidence ${(+v.confidence || 0).toFixed(2)}</span><p style="margin:8px 0 0">${esc(v.reason)}</p>`;
}
$('#verifyBtn').onclick = async () => {
  const e = state.event; if (!e) return;
  const b = $('#verifyBtn'); b.disabled = true; b.innerHTML = '<span class="spin"></span>Verifying…';
  try { e.verification = await api(`/api/events/${encodeURIComponent(e.event_id)}/verify`, { method: 'POST' }); renderVerdict(e.verification); }
  catch (err) { $('#verdict').hidden = false; $('#verdict').textContent = 'Verify failed: ' + err.message; }
  b.disabled = false; b.textContent = 'Verify with VLM';
};
$('#replayBtn').onclick = () => { if (vid) { vid.currentTime = state.event.start; vid.play(); } };
$('#tl').onclick = (ev) => {
  const m = ev.target.closest('i[data-e]'); if (!m) return;
  if (state.event?.alert) { const k = state.shown.findIndex((a) => a.alert_id === m.dataset.e); if (k >= 0) openAlert(k); return; }
  const i = state.results.findIndex((r) => r.event_id === m.dataset.e);
  if (i >= 0) openEvent(i);
  else api(`/api/events/${encodeURIComponent(m.dataset.e)}`).then((e) => { state.results.unshift(e); renderGrid(); openEvent(0); });
};
function closeDetail() { $('#detail').hidden = true; $('#stage video')?.remove(); vid = null; state.event = null; }
$('#dclose').onclick = closeDetail;

$('#ingestBtn').onclick = () => {
  const id = state.event?.video_id || state.video; if (!id) return setStatus('Select a video first.');
  const bar = $('#ingestBar'); bar.hidden = false;
  api('/api/ingest', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ video_id: id }) }).then(({ job }) => {
    const es = new EventSource(`/api/ingest/${job}/events`);
    es.onmessage = (m) => {
      const d = JSON.parse(m.data);
      bar.firstElementChild.style.width = `${(d.progress || 0) * 100}%`;
      bar.lastElementChild.textContent = d.type === 'done' ? 'done' : d.message || '';
      if (d.type === 'done' || d.type === 'error') { es.close(); if (d.type === 'done') loadVideos(); else bar.lastElementChild.textContent = 'error: ' + d.message; }
    };
    es.onerror = () => es.close();
  }).catch((err) => { bar.lastElementChild.textContent = err.message; });
};

// ---------- keyboard ----------
document.addEventListener('keydown', (e) => {
  const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName);
  if (e.key === '/' && !typing) { e.preventDefault(); $('#q').focus(); }
  else if (e.key === 'Escape') { if (typing) document.activeElement.blur(); else closeDetail(); }
  else if (!typing && state.view === 'alerts' && ['j', 'k', 'ArrowRight', 'ArrowLeft', 'Enter'].includes(e.key) && e.target.tagName !== 'VIDEO' && e.target.tagName !== 'BUTTON') {
    const n = state.shown.length; if (!n) return;
    if (e.key === 'Enter') { if (state.asel >= 0 && $('#detail').hidden) openAlert(state.asel); return; }
    const next = Math.max(0, Math.min(n - 1, state.asel + (e.key === 'j' || e.key === 'ArrowRight' ? 1 : -1)));
    state.asel = next; document.querySelectorAll('.acard.sel').forEach((c) => c.classList.remove('sel'));
    const c = document.querySelector(`.acard[data-i="${next}"]`); c?.classList.add('sel'); c?.focus();
    if (!$('#detail').hidden) openAlert(next);
  } else if (!typing && state.view === 'alerts') { /* no-op */ }
  else if (!typing && ['j', 'k', 'ArrowRight', 'ArrowLeft'].includes(e.key) && e.target.tagName !== 'VIDEO') {
    const n = state.results.length; if (!n) return;
    const next = Math.max(0, Math.min(n - 1, state.sel + (e.key === 'j' || e.key === 'ArrowRight' ? 1 : -1)));
    state.sel = next; document.querySelectorAll('.card.sel').forEach((c) => c.classList.remove('sel'));
    const c = document.querySelector(`.card[data-i="${next}"]`); c?.classList.add('sel'); c?.focus({ preventScroll: false });
    if (!$('#detail').hidden) openEvent(next);
  } else if (!typing && e.key === 'Enter' && state.sel >= 0 && $('#detail').hidden) openEvent(state.sel);
  else if (!typing && e.key === 'v' && !$('#detail').hidden && !state.event?.alert) $('#verifyBtn').click();
});
addEventListener('resize', draw);

// ---------- alerts view ----------
const CHIP = (attr, val, label, on, n) => `<span class="chip ${on ? 'on' : ''}" tabindex="0" role="button" data-${attr}="${esc(val)}">${esc(label)}${n != null ? `<span class="cnt">${n}</span>` : ''}</span>`;
function filteredAlerts() {
  const f = state.af;
  return state.alerts.filter((a) => (!f.sc || String(a.scenario_id) === f.sc) && (!f.cat || a.category === f.cat) && (!f.env || a.env === f.env));
}
function renderAlerts() {
  const all = state.alerts, f = state.af;
  const uniq = (k) => [...new Set(all.map((a) => a[k]).filter(Boolean))];
  const cnt = (fn) => all.filter(fn).length;
  const scs = [...new Map(all.map((a) => [String(a.scenario_id), a.scenario_name])).entries()];
  $('#alertFilters').innerHTML = all.length ? `
    <div class="grp" data-g="cat"><span class="lbl">Category</span>${CHIP('v', '', 'All', !f.cat, all.length)}${uniq('category').map((c) => CHIP('v', c, c, f.cat === c, cnt((a) => a.category === c))).join('')}</div>
    <div class="grp" data-g="env"><span class="lbl">Env</span>${CHIP('v', '', 'All', !f.env)}${uniq('env').map((c) => CHIP('v', c, c, f.env === c, cnt((a) => a.env === c))).join('')}</div>
    <div class="grp" data-g="sc"><span class="lbl">Scenario</span>${CHIP('v', '', 'All', !f.sc)}${scs.map(([id, n]) => CHIP('v', id, n, f.sc === id, cnt((a) => String(a.scenario_id) === id))).join('')}</div>` : '';
  if (!all.length) {
    $('#alertStatus').textContent = '';
    $('#alertList').innerHTML = `<div class="empty"><h2>No verified alerts</h2>
      <p>An alert appears here only when a scenario detector fires and the vision-language model confirms it on the evidence frames. Nothing has passed verification yet, or the lake has not been ingested with alerts enabled.</p>
      <p>You can still explore raw detections in the <a href="#search">Search</a> view.</p></div>`;
    state.shown = []; return;
  }
  const list = filteredAlerts();
  state.shown = []; state.asel = -1;
  const groups = new Map();
  for (const a of list) { if (!groups.has(a.category)) groups.set(a.category, []); groups.get(a.category).push(a); }
  let h = '';
  for (const [cat, items] of groups) {
    h += `<h3 class="cathead">${esc(cat)} · ${items.length}</h3><div class="agrid">`;
    for (const a of items) {
      const i = state.shown.push(a) - 1, proxy = a.status === 'proxy';
      h += `<article class="acard" tabindex="0" data-i="${i}">
        <div class="th"><img loading="lazy" decoding="async" alt="Evidence sheet for ${esc(a.scenario_name)}" src="/media/evidence/${encodeURIComponent(a.alert_id)}" onerror="this.style.display='none'">
          <span class="sc" title="VLM confidence">${(+a.confidence || 0).toFixed(2)}</span><span class="t">${fmt(a.start)}–${fmt(a.end)}</span></div>
        <div class="b"><div class="nm">${esc(a.scenario_name)}</div>
          <div class="badges" style="margin:0"><span class="badge">${esc(a.env)}</span><span class="badge">${esc(a.category)}</span>
            <span class="badge ${proxy ? 'proxy' : 'impl'}" title="${proxy ? 'Detected via a related visual cue, not the event itself' : 'Directly detected and verified'}">${proxy ? 'indirect cue' : 'implemented'}</span></div>
          <div class="why">${esc(a.vlm_reason) || '<span class="vi">No VLM reason recorded.</span>'}</div>
          <div class="vi">${esc(a.video_id)}${a.vlm_model ? ' · ' + esc(a.vlm_model) : ''}</div>
          <button class="primary go" data-open="${i}">Open in video</button></div></article>`;
    }
    h += '</div>';
  }
  $('#alertList').innerHTML = h || '<div class="empty"><h2>No alerts match these filters</h2></div>';
  $('#alertStatus').textContent = `${list.length} of ${all.length} verified alerts · sorted by confidence`;
}
$('#alertFilters').onclick = (e) => {
  const c = e.target.closest('[data-v]'); if (!c) return;
  const g = c.closest('[data-g]').dataset.g; state.af[g] = c.dataset.v; renderAlerts();
};
$('#alertFilters').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { const c = e.target.closest('[data-v]'); if (c) { e.preventDefault(); c.click(); } } };
$('#alertList').onclick = (e) => {
  const b = e.target.closest('[data-open]'); const c = e.target.closest('.acard');
  if (b) openAlert(+b.dataset.open); else if (c) openAlert(+c.dataset.i);
};
$('#alertList').onkeydown = (e) => { if (e.key === 'Enter') { const c = e.target.closest('.acard'); if (c && e.target === c) openAlert(+c.dataset.i); } };

function setView(v, push = true) {
  state.view = v;
  $('#alertsView').hidden = v !== 'alerts'; $('#searchView').hidden = v !== 'search';
  for (const t of document.querySelectorAll('.tab')) { const on = t.dataset.view === v; t.classList.toggle('on', on); t.setAttribute('aria-selected', on); }
  document.querySelector('.search').style.display = v === 'search' ? '' : 'none';
  if (v === 'search' && !state.searched) runSearch($('#q').value);
  if (push) history.replaceState(null, '', '#' + v);
}
document.querySelector('.tabs').onclick = (e) => { const t = e.target.closest('.tab'); if (t) setView(t.dataset.view); };
addEventListener('hashchange', () => { const h = location.hash.slice(1); if (h === 'alerts' || h === 'search') setView(h, false); });

// ---------- boot ----------
async function loadVideos() { state.videos = await api('/api/videos'); renderVideos(); }
loadVideos().catch((e) => setStatus('Failed to load videos: ' + e.message));
api('/api/scenarios').then((s) => { state.scenarios = s; renderScenarios(); }).catch(() => {});
(async () => {
  let initial = location.hash.slice(1);
  try { state.alerts = await api('/api/alerts'); } catch { state.alerts = []; }
  const b = $('#alertBadge'); b.textContent = state.alerts.length; b.hidden = !state.alerts.length;
  renderAlerts();
  if (initial !== 'alerts' && initial !== 'search') initial = state.alerts.length ? 'alerts' : 'search';
  setView(initial, false);
})();
$('#searchForm').addEventListener('submit', () => setView('search'));
$('#scenarios').addEventListener('click', () => setView('search'));
