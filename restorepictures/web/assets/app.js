const el = (id) => document.getElementById(id);
const escape = (s) => String(s).replace(/[&<>"]/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const COLOURS = { damage: [255, 64, 64], keep: [70, 200, 124] };

let state = { items: [], queue: { counts: {}, jobs: [] } };
let editing = null;
let viewing = null;
let tool = 'damage';
let brush = 70;
let painting = false;
let history = [];
let pollTimer = null;
let providers = [];

function toast(message, kind = '') {
  const t = el('toast');
  t.textContent = message;
  t.className = 'toast show ' + kind;
  clearTimeout(t._timer);
  t._timer = setTimeout(() => { t.className = 'toast ' + kind; }, 2600);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let message = res.statusText;
    try { message = (await res.json()).error || message; } catch {}
    throw new Error(message);
  }
  return res.headers.get('content-type')?.includes('json') ? res.json() : res;
}

function button(label, cls, onclick) {
  const b = document.createElement('button');
  b.className = cls;
  b.textContent = label;
  b.onclick = (e) => { e.stopPropagation(); onclick(); };
  return b;
}

/* ---------- 1. upload ---------- */

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  let bad = 0;
  for (const [i, file] of files.entries()) {
    toast(`Uploading ${i + 1} of ${files.length}`);
    try {
      await api(`/api/upload/${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
    } catch (e) { bad++; toast(`${file.name}: ${e.message}`, 'bad'); }
  }
  await refresh();
  if (!bad) toast(`Added ${files.length}. Set corners and marks, then restore.`, 'ok');
}

const drop = el('drop');
for (const n of ['dragenter', 'dragover']) drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add('hot'); });
for (const n of ['dragleave', 'drop']) drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove('hot'); });
drop.addEventListener('drop', (e) => uploadFiles(e.dataTransfer.files));
el('pick').onclick = () => el('files').click();
el('files').onchange = (e) => { uploadFiles(e.target.files); e.target.value = ''; };

/* ---------- 2. the grid ---------- */

function stateOf(item) {
  const j = item.job;
  if (j && j.state === 'running') return ['running', j.stage || 'working'];
  if (j && j.state === 'queued') return ['queued', 'queued'];
  if (j && j.state === 'failed') return ['failed', 'failed'];
  if (item.hasFinished) return ['finished', 'finished by AI'];
  if (item.hasFinal) return item.stale ? ['stale', 'out of date'] : ['done', 'restored'];
  return ['ready', 'not restored'];
}

async function sendToAi(item, btn) {
  const gemini = (providers.find((p) => p.name === 'gemini') || {});
  const label = btn ? btn.textContent : '';
  const busy = (on, text) => {
    if (!btn) return;
    btn.disabled = on;
    btn.textContent = on ? text : label;
  };

  if (gemini.ready) {
    busy(true, 'sending…');
    toast(`${item.name}: Gemini is working on it. This takes about a minute.`);
    try {
      await api(`/api/handoff/${item.name}`, {
        method: 'POST', body: JSON.stringify({ provider: 'gemini' }),
      });
      toast(`${item.name} finished by Gemini`, 'ok');
      lastRender = '';
      await refresh();
    } catch (e) {
      toast(`Gemini: ${e.message}`, 'bad');
      busy(false);
    }
    return;
  }

  // No key: hand the user the bundle to run through any model themselves.
  busy(true, 'packing…');
  try {
    const res = await fetch(`/api/handoff/${item.name}`, {
      method: 'POST', body: JSON.stringify({ provider: 'manual' }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await res.blob());
    a.download = `${item.name}_for_ai.zip`;
    a.click();
    toast('Downloaded. Run it through Gemini, then use ↥ to bring it back.', 'ok');
  } catch (e) {
    toast(`Could not build the bundle: ${e.message}`, 'bad');
  }
  busy(false);
}

function uploadResult(item) {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = 'image/*';
  input.onchange = async () => {
    if (!input.files[0]) return;
    try {
      await api(`/api/finished/${item.name}`, { method: 'POST', body: input.files[0] });
      toast('Saved as the finished photograph', 'ok');
      refresh();
    } catch (e) { toast(`Upload: ${e.message}`, 'bad'); }
  };
  input.click();
}

function render() {
  const items = state.items;
  el('empty').hidden = items.length > 0;
  el('toolbar').hidden = items.length === 0;
  drop.classList.toggle('slim', items.length > 0);

  const grid = el('grid');
  grid.innerHTML = '';
  for (const item of items) {
    const [cls, label] = stateOf(item);
    const card = document.createElement('div');
    card.className = 'card' + (['running', 'queued'].includes(cls) ? ' busy' : cls === 'done' ? ' done'
      : cls === 'stale' ? ' stale' : cls === 'failed' ? ' failed' : '');

    const src = item.hasFinished ? `/api/finished/${item.name}`
      : item.hasFinal ? `/api/final/${item.name}` : `/api/straight/${item.name}`;
    const size = item.cropSize;
    const sub = item.crop ? `${size ? `${size[0]} × ${size[1]}` : 'cropped'}` : 'whole scan';
    const err = item.job?.error
      ? `<div class="card-sub bad">${escape(item.job.error)}</div>` : '';
    // A skipped GPU stage is worth saying out loud, but the photo is still good.
    const notes = (item.job?.notes || []).length
      ? `<div class="card-sub warn">${escape(item.job.notes.join(' · '))}</div>` : '';

    card.innerHTML = `
      <div class="thumb"><img loading="lazy" src="${src}?v=${item.stamp || 0}" alt="">
        <span class="badge ${cls}">${label}</span></div>
      <div class="card-body">
        <div class="card-name">${escape(item.name)}</div>
        <div class="card-sub">${sub}</div>
        ${err}${notes}
        <div class="card-actions"></div>
      </div>`;

    const thumb = card.querySelector('.thumb');
    thumb.onclick = () => (item.hasFinal ? openViewer(item.name) : openEditor(item.name));

    const actions = card.querySelector('.card-actions');
    actions.append(button(item.hasFinal ? 'Compare' : 'Crop & mark', 'small primary',
      () => (item.hasFinal ? openViewer(item.name) : openEditor(item.name))));

    if (item.hasFinal && !item.stale) {
      const gemini = providers.find((p) => p.name === 'gemini');
      const send = button(gemini?.ready ? 'Send to AI' : 'For AI', 'small', () => sendToAi(item, send));
      actions.append(send);
      actions.append(button('↥', 'small', () => uploadResult(item)));
    }
    if (item.hasFinished) {
      const clean = button('Remove sparkle', 'small', async () => {
        clean.disabled = true; clean.textContent = 'cleaning…';
        try {
          await api(`/api/unmark/${item.name}`, { method: 'POST' });
          toast('Corner repainted', 'ok');
          lastRender = '';
          await refresh();
        } catch (e) { toast(`Could not clean it: ${e.message}`, 'bad'); clean.disabled = false;
                      clean.textContent = 'Remove sparkle'; }
      });
      actions.append(clean);
    }

    actions.append(button('+', 'small', async () => {
      const made = await api(`/api/duplicate/${item.name}`, { method: 'POST' });
      toast('Second photo from this scan — set its corners', 'ok');
      await refresh();
      openEditor(made.item.name);
    }));
    actions.append(Object.assign(document.createElement('span'), { className: 'grow' }));
    actions.append(button('×', 'small ghost', async () => {
      if (!confirm(`Remove ${item.name}?`)) return;
      await api(`/api/delete/${item.name}`, { method: 'POST' });
      refresh();
    }));

    grid.append(card);
  }

  const c = state.queue.counts || {};
  const active = (c.running || 0) + (c.queued || 0);
  const total = active + (c.done || 0) + (c.failed || 0);
  el('progress').hidden = total === 0;
  el('qBar').style.width = total ? `${Math.round(100 * ((c.done || 0) + (c.failed || 0)) / total)}%` : '0%';
  const running = (state.queue.jobs || []).find((j) => j.state === 'running');
  el('qNow').textContent = running
    ? `${running.name} — ${running.stage}${running.seconds ? ` (${running.seconds}s)` : ''}${active > 1 ? `, ${active - 1} waiting` : ''}`
    : active ? 'starting…' : '';

  const waiting = items.filter((i) => (!i.hasFinal || i.stale) && !(i.job && ['queued', 'running'].includes(i.job.state)));
  const done = items.filter((i) => i.hasFinal && !i.stale).length;
  el('restoreAll').disabled = waiting.length === 0;
  el('restoreAll').textContent = waiting.length ? `Restore ${waiting.length}` : 'All restored';
  el('downloadAll').disabled = done === 0;
  el('summary').textContent = `${items.length} photo${items.length === 1 ? '' : 's'} · ${done} restored`;
}

let lastRender = '';
let offline = false;

async function refresh() {
  try {
    const next = await api('/api/state');
    if (offline) { offline = false; toast('Back in touch with the server', 'ok'); }
    state = next;
    // Rebuilding the grid on every poll reloaded every thumbnail and made the
    // page flicker, which read as the UI not working.
    const shape = JSON.stringify(state);
    if (shape !== lastRender) { lastRender = shape; render(); }
  } catch (e) {
    if (!offline) { offline = true; toast(`Server not responding: ${e.message}`, 'bad'); }
  }
  clearTimeout(pollTimer);
  pollTimer = setTimeout(refresh, offline ? 3000 : state.queue?.busy ? 1200 : 4000);
}

el('restoreAll').onclick = async () => {
  const r = await api('/api/submit-all', { method: 'POST' });
  toast(r.queued ? `Queued ${r.queued}` : 'Nothing to do');
  refresh();
};

el('downloadAll').onclick = () => {
  const done = state.items.filter((i) => i.hasFinal);
  done.forEach((item, i) => setTimeout(() => {
    const a = document.createElement('a');
    a.href = (item.hasFinished ? '/api/finished/' : '/api/final/') + item.name;
    a.download = `${item.name}.png`;
    a.click();
  }, i * 400));
  toast(`Downloading ${done.length}`);
};

async function checkGpu() {
  try {
    const h = await api('/api/health');
    el('gpuDot').className = 'dot ' + (h.reachable ? 'ok' : 'bad');
    const next = h.providers || [];
    // The cards' buttons depend on this, and health arrives after the first
    // render, so a change here has to force one.
    if (JSON.stringify(next) !== JSON.stringify(providers)) {
      providers = next;
      lastRender = '';
      if (state.items) render();
    }
    const gemini = providers.find((p) => p.name === 'gemini');
    el('gpuText').textContent = (h.reachable ? 'Restore ready' : 'Restore offline')
      + (gemini?.ready ? ' · Gemini connected' : ' · Gemini not set up');
  } catch {
    el('gpuDot').className = 'dot bad';
    el('gpuText').textContent = 'AI unknown';
  }
}

/* ---------- 3. compare ---------- */

const compare = el('compare');

function setWipe(percent) {
  const p = Math.max(0, Math.min(100, percent));
  el('vwBeforeImg').style.clipPath = `inset(0 ${100 - p}% 0 0)`;
  el('wipeLine').style.left = `${p}%`;
}

function wipeFromEvent(e) {
  const r = compare.getBoundingClientRect();
  setWipe(((e.clientX - r.left) / r.width) * 100);
}

let wiping = false;
compare.addEventListener('pointerdown', (e) => { wiping = true; compare.setPointerCapture(e.pointerId); wipeFromEvent(e); });
compare.addEventListener('pointermove', (e) => { if (wiping) wipeFromEvent(e); });
compare.addEventListener('pointerup', (e) => { wiping = false; compare.releasePointerCapture(e.pointerId); });

async function openViewer(name) {
  const item = state.items.find((i) => i.name === name);
  if (!item || !item.hasFinal) return;
  viewing = name;
  el('vwTitle').textContent = name;
  el('vwSize').textContent = item.cropSize ? `${item.cropSize[0]} × ${item.cropSize[1]}` : '';
  el('viewer').hidden = false;

  const stamp = Date.now();
  await Promise.all([
    new Promise((r) => {
      el('vwAfter').onload = r;
      const base = item.hasFinished ? '/api/finished/' : '/api/final/';
      el('vwAfter').src = `${base}${name}?t=${stamp}`;
    }),
    new Promise((r) => { el('vwBeforeImg').onload = r; el('vwBeforeImg').src = `/api/straight/${name}?t=${stamp}`; }),
  ]);
  setWipe(50);
}

el('vwClose').onclick = () => { el('viewer').hidden = true; viewing = null; };
el('vwEdit').onclick = () => { el('viewer').hidden = true; openEditor(viewing); };
el('vwDownload').onclick = () => {
  const a = document.createElement('a');
  a.href = (state.items.find(i => i.name === viewing)?.hasFinished ? '/api/finished/' : '/api/final/') + viewing;
  a.download = `${viewing}.png`;
  a.click();
};

/* ---------- crop & mark ---------- */

const stage = el('stage');
const edImg = el('edImg');
const canvas = el('edCanvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });

function showImage(url) {
  return new Promise((resolve) => {
    edImg.onload = resolve;
    edImg.onerror = resolve;
    edImg.src = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
  });
}

async function setTool(next) {
  const leavingCrop = tool === 'crop' && next !== 'crop';
  tool = next;
  for (const [id, name] of [['tCrop', 'crop'], ['tDamage', 'damage'], ['tKeep', 'keep'], ['tErase', 'erase']]) {
    el(id).classList.toggle('on', name === next);
    el(id).classList.toggle('keep', name === 'keep');
  }
  stage.className = 'stage ' + (next === 'crop' ? 'crop' : 'paint');
  el('footCrop').hidden = next !== 'crop';
  el('footPaint').hidden = next === 'crop';
  canvas.style.display = next === 'crop' ? 'none' : 'block';

  if (next === 'crop') {
    await showImage(`/api/source/${editing.name}`);
    drawQuad();
  } else if (leavingCrop) {
    await commitQuad();
  }
}

function defaultQuad() {
  const w = editing.sourceWidth, h = editing.sourceHeight;
  const mx = w * 0.06, my = h * 0.06;
  return [[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]];
}

function orderedQuad(points) {
  const sum = points.map(([x, y]) => x + y);
  const diff = points.map(([x, y]) => y - x);
  const at = (arr, pick) => points[arr.indexOf(pick(...arr))];
  return [at(sum, Math.min), at(diff, Math.min), at(sum, Math.max), at(diff, Math.max)];
}

function quadSize(points) {
  const [tl, tr, br, bl] = orderedQuad(points);
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  return [Math.round(Math.max(d(br, bl), d(tr, tl))), Math.round(Math.max(d(tr, br), d(tl, bl)))];
}

function drawQuad() {
  if (!editing?.quad) return;
  const r = edImg.getBoundingClientRect();
  const sx = r.width / editing.sourceWidth;
  const sy = r.height / editing.sourceHeight;

  el('quad').setAttribute('viewBox', `0 0 ${r.width} ${r.height}`);
  el('quadFill').setAttribute('points', editing.quad.map(([x, y]) => `${x * sx},${y * sy}`).join(' '));

  const host = el('handles');
  host.innerHTML = '';
  editing.quad.forEach(([x, y], i) => {
    const h = document.createElement('div');
    h.className = 'handle';
    h.textContent = i + 1;
    h.style.left = `${x * sx}px`;
    h.style.top = `${y * sy}px`;
    h.onpointerdown = (e) => {
      e.preventDefault(); e.stopPropagation();
      h.setPointerCapture(e.pointerId);
      h.classList.add('dragging');
      const move = (ev) => {
        const box = edImg.getBoundingClientRect();
        editing.quad[i] = [
          Math.max(0, Math.min(editing.sourceWidth, (ev.clientX - box.left) / box.width * editing.sourceWidth)),
          Math.max(0, Math.min(editing.sourceHeight, (ev.clientY - box.top) / box.height * editing.sourceHeight)),
        ];
        drawQuad();
      };
      const up = () => {
        h.classList.remove('dragging');
        removeEventListener('pointermove', move);
        removeEventListener('pointerup', up);
      };
      addEventListener('pointermove', move);
      addEventListener('pointerup', up);
    };
    host.append(h);
  });

  let [w, h] = quadSize(editing.quad);
  if ((editing.rotate || 0) % 180 === 90) [w, h] = [h, w];
  el('quadSize').textContent = `${w} × ${h}${editing.rotate ? ` · turned ${editing.rotate}°` : ''}`;
}

async function commitQuad() {
  if (!editing?.quad) return;
  try {
    const saved = await api(`/api/crop/${editing.name}`, {
      method: 'POST', body: JSON.stringify({ points: editing.quad, rotate: editing.rotate || 0 }),
    });
    editing.crop = saved.crop;
    canvas.width = saved.width;
    canvas.height = saved.height;
    await showImage(`/api/straight/${editing.name}`);
    await loadLayers(editing.name, true);
    toast(`Straightened to ${saved.width} × ${saved.height}`, 'ok');
  } catch (e) { toast(`Corners: ${e.message}`, 'bad'); }
}

function readLayer(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const off = document.createElement('canvas');
      off.width = canvas.width; off.height = canvas.height;
      const o = off.getContext('2d', { willReadFrequently: true });
      o.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(o.getImageData(0, 0, canvas.width, canvas.height));
    };
    img.onerror = () => resolve(null);
    img.src = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
  });
}

async function loadLayers(name, auto) {
  const q = auto ? '?auto=1' : '';
  const [dmg, keep] = await Promise.all([
    readLayer(`/api/mask/${name}${q}`),
    readLayer(`/api/protect/${name}${q}`),
  ]);
  const out = ctx.createImageData(canvas.width, canvas.height);
  for (let i = 0; i < out.data.length; i += 4) {
    let c = null;
    if (keep && keep.data[i] > 127) c = COLOURS.keep;
    else if (dmg && dmg.data[i] > 127) c = COLOURS.damage;
    if (c) { out.data[i] = c[0]; out.data[i + 1] = c[1]; out.data[i + 2] = c[2]; out.data[i + 3] = 255; }
  }
  ctx.putImageData(out, 0, 0);
}

async function openEditor(name) {
  const item = state.items.find((i) => i.name === name);
  if (!item) return;
  editing = { name, crop: item.crop, quad: null, rotate: item.crop?.rotate || 0, sourceWidth: 0, sourceHeight: 0 };
  history = [];
  el('editor').hidden = false;
  el('edTitle').textContent = name;

  editing.sourceWidth = item.width || 0;
  editing.sourceHeight = item.height || 0;
  await showImage(`/api/source/${name}`);
  if (!editing.sourceWidth) { editing.sourceWidth = edImg.naturalWidth; editing.sourceHeight = edImg.naturalHeight; }
  editing.quad = item.crop?.points ? item.crop.points.map(([x, y]) => [x, y]) : defaultQuad();

  if (item.crop) {
    const [w, h] = item.cropSize || quadSize(editing.quad);
    canvas.width = w; canvas.height = h;
    await showImage(`/api/straight/${name}`);
    await loadLayers(name, false);
    await setTool('damage');
  } else {
    canvas.width = edImg.naturalWidth; canvas.height = edImg.naturalHeight;
    await setTool('crop');
  }
}

function closeEditor() { el('editor').hidden = true; editing = null; history = []; }

function pushHistory() {
  if (history.length > 14) history.shift();
  history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
}

function dab(e) {
  const r = canvas.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width * canvas.width;
  const y = (e.clientY - r.top) / r.height * canvas.height;
  const c = COLOURS[tool];
  ctx.globalCompositeOperation = c ? 'source-over' : 'destination-out';
  if (c) ctx.fillStyle = `rgba(${c.join(',')},1)`;
  ctx.beginPath();
  ctx.arc(x, y, brush / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = 'source-over';
}

stage.addEventListener('pointerdown', (e) => {
  if (!editing || tool === 'crop') return;
  stage.setPointerCapture(e.pointerId);
  pushHistory(); painting = true; dab(e);
});
stage.addEventListener('pointermove', (e) => { if (painting) dab(e); });
stage.addEventListener('pointerup', (e) => {
  if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
  painting = false;
});

el('tCrop').onclick = () => setTool('crop');
el('tDamage').onclick = () => setTool('damage');
el('tKeep').onclick = () => setTool('keep');
el('tErase').onclick = () => setTool('erase');
el('brush').oninput = (e) => { brush = +e.target.value; };
el('undo').onclick = () => { const s = history.pop(); if (s) ctx.putImageData(s, 0, 0); };
el('resetAuto').onclick = async () => { pushHistory(); await loadLayers(editing.name, true); };
el('quadFull').onclick = () => {
  editing.quad = [[0, 0], [editing.sourceWidth, 0], [editing.sourceWidth, editing.sourceHeight], [0, editing.sourceHeight]];
  drawQuad();
};
const turn = (by) => { editing.rotate = (((editing.rotate || 0) + by) % 360 + 360) % 360; drawQuad(); };
el('turnLeft').onclick = () => turn(-90);
el('turnRight').onclick = () => turn(90);
el('edClose').onclick = () => { closeEditor(); refresh(); };

function splitLayer(src, which) {
  const off = document.createElement('canvas');
  off.width = canvas.width; off.height = canvas.height;
  const o = off.getContext('2d');
  const out = o.createImageData(canvas.width, canvas.height);
  const target = COLOURS[which];
  for (let i = 0; i < src.data.length; i += 4) {
    const near = src.data[i + 3] > 127
      && Math.abs(src.data[i] - target[0]) < 60
      && Math.abs(src.data[i + 1] - target[1]) < 60
      && Math.abs(src.data[i + 2] - target[2]) < 60;
    const v = near ? 255 : 0;
    out.data[i] = out.data[i + 1] = out.data[i + 2] = v;
    out.data[i + 3] = 255;
  }
  o.putImageData(out, 0, 0);
  return new Promise((r) => off.toBlob(r, 'image/png'));
}

el('edSave').onclick = async () => {
  if (!editing) return;
  if (tool === 'crop') await setTool('damage');
  const name = editing.name;
  try {
    const src = ctx.getImageData(0, 0, canvas.width, canvas.height);
    await api(`/api/mask/${name}`, { method: 'POST', body: await splitLayer(src, 'damage') });
    await api(`/api/protect/${name}`, { method: 'POST', body: await splitLayer(src, 'keep') });
    await api(`/api/submit/${name}`, { method: 'POST' });
    closeEditor();
    toast(`${name} queued`, 'ok');
    refresh();
  } catch (e) { toast(`Could not save: ${e.message}`, 'bad'); }
};

addEventListener('keydown', (e) => {
  if (!el('viewer').hidden) { if (e.key === 'Escape') el('vwClose').click(); return; }
  if (el('editor').hidden) return;
  if (e.key === 'Escape') { closeEditor(); refresh(); return; }
  if (e.ctrlKey && e.key === 'z') { e.preventDefault(); el('undo').click(); return; }
  if (e.ctrlKey && e.key === 's') { e.preventDefault(); el('edSave').click(); return; }
  const k = e.key.toLowerCase();
  if (k === 'c') setTool('crop');
  if (k === 'b') setTool('damage');
  if (k === 'k') setTool('keep');
  if (k === 'e') setTool('erase');
  if (e.key === '[') { brush = Math.max(6, brush - 12); el('brush').value = brush; }
  if (e.key === ']') { brush = Math.min(320, brush + 12); el('brush').value = brush; }
});

addEventListener('resize', () => { if (tool === 'crop' && editing) drawQuad(); });

refresh();
checkGpu();
setInterval(checkGpu, 20000);
