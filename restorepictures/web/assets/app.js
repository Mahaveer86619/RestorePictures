const el = (id) => document.getElementById(id);
const COLOURS = { damage: [255, 64, 64], keep: [70, 200, 124] };

let state = { items: [], queue: { counts: {}, jobs: [] } };
let editing = null;
let tool = 'damage';
let brush = 70;
let painting = false;
let history = [];
let cropDrag = null;
let pollTimer = null;

/* ---------- helpers ---------- */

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

/* ---------- uploading ---------- */

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;

  let ok = 0, bad = 0;
  for (const [i, file] of files.entries()) {
    toast(`Uploading ${i + 1} of ${files.length} — ${file.name}`);
    try {
      await api(`/api/upload/${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
      ok++;
    } catch (e) {
      bad++;
      toast(`${file.name}: ${e.message}`, 'bad');
    }
  }
  await refresh();
  if (bad === 0) toast(`Added ${ok} scan${ok === 1 ? '' : 's'}. Crop and mark them, or restore straight away.`, 'ok');
}

const drop = el('drop');
for (const name of ['dragenter', 'dragover']) {
  drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add('hot'); });
}
for (const name of ['dragleave', 'drop']) {
  drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.remove('hot'); });
}
drop.addEventListener('drop', (e) => uploadFiles(e.dataTransfer.files));
el('pick').onclick = () => el('files').click();
el('files').onchange = (e) => { uploadFiles(e.target.files); e.target.value = ''; };

/* ---------- rendering ---------- */

function badgeFor(item) {
  const job = item.job;
  if (job) {
    if (job.state === 'running') return ['running', job.stage || 'working'];
    if (job.state === 'queued') return ['queued', 'waiting'];
    if (job.state === 'failed') return ['failed', 'failed'];
    if (job.state === 'cancelled') return ['ready', 'cancelled'];
  }
  if (item.hasFinal) return ['done', 'restored'];
  return ['ready', 'ready'];
}

function render() {
  const grid = el('grid');
  const items = state.items;

  el('empty').hidden = items.length > 0;
  drop.classList.toggle('slim', items.length > 0);
  if (items.length > 0 && !drop.dataset.slim) {
    drop.dataset.slim = '1';
    drop.innerHTML = `<div><h2>Add more scans</h2><p>Drop them here any time &mdash; they join the queue behind whatever is running.</p></div>
      <button class="small" id="pick2" style="margin-left:auto">Choose files</button>`;
    el('pick2').onclick = () => el('files').click();
  }

  grid.innerHTML = '';
  for (const item of items) {
    const [cls, text] = badgeFor(item);
    const card = document.createElement('div');
    card.className = 'card' + (cls === 'running' || cls === 'queued' ? ' busy' : cls === 'done' ? ' done' : cls === 'failed' ? ' failed' : '');

    const src = item.hasFinal ? `/api/final/${item.name}` : `/api/source/${item.name}`;
    const dims = item.crop ? `${item.crop.width} × ${item.crop.height} cropped` : 'full scan';
    const err = item.job?.error ? `<div class="card-sub" style="color:var(--bad)">${item.job.error}</div>` : '';

    card.innerHTML = `
      <div class="thumb">
        <img loading="lazy" src="${src}?v=${item.hasFinal ? 'f' : 's'}" alt="">
        <span class="badge ${cls}">${text}</span>
        <span class="flags">
          <span class="flag ${item.crop ? 'set' : ''}">crop</span>
          <span class="flag ${item.hasMask ? 'set' : ''}">marked</span>
        </span>
      </div>
      <div class="card-body">
        <div class="card-name">${item.name}</div>
        <div class="card-sub">${dims}</div>
        ${err}
        <div class="card-actions"></div>
      </div>`;

    const actions = card.querySelector('.card-actions');
    const open = item.hasFinal ? 'Redo' : 'Crop & mark';
    actions.append(button(open, 'small', () => openEditor(item.name)));

    if (item.job && (item.job.state === 'queued' || item.job.state === 'running')) {
      actions.append(button('Cancel', 'small danger', async () => {
        await api(`/api/cancel/${item.name}`, { method: 'POST' });
        refresh();
      }));
    } else {
      actions.append(button(item.hasFinal ? 'Restore again' : 'Restore', 'small primary', async () => {
        await api(`/api/submit/${item.name}`, { method: 'POST' });
        toast(`${item.name} added to the queue`);
        refresh();
      }));
    }

    actions.append(button('Second photo', 'small', async () => {
      const made = await api(`/api/duplicate/${item.name}`, { method: 'POST' });
      toast(`${made.item.name} added — crop it to the other photo on the sheet`, 'ok');
      await refresh();
      openEditor(made.item.name);
    }));

    if (item.hasFinal) {
      actions.append(button('Download', 'small', () => {
        const a = document.createElement('a');
        a.href = `/api/final/${item.name}`;
        a.download = `${item.name}.jpg`;
        a.click();
      }));
    }

    actions.append(button('Remove', 'small danger', async () => {
      if (!confirm(`Remove ${item.name}? The scan file stays on disk.`)) return;
      await api(`/api/delete/${item.name}`, { method: 'POST' });
      refresh();
    }));

    grid.append(card);
  }

  renderQueue();
  renderSteps();
}

function button(label, cls, onclick) {
  const b = document.createElement('button');
  b.className = cls;
  b.textContent = label;
  b.onclick = onclick;
  return b;
}

function renderQueue() {
  const c = state.queue.counts || {};
  const active = (c.running || 0) + (c.queued || 0);
  const total = active + (c.done || 0) + (c.failed || 0);

  el('queue').hidden = total === 0;
  el('qRun').textContent = `${c.running || 0} running`;
  el('qWait').textContent = `${c.queued || 0} waiting`;
  el('qDone').textContent = `${c.done || 0} done`;
  el('qFail').hidden = !(c.failed > 0);
  el('qFail').textContent = `${c.failed || 0} failed`;

  const finished = (c.done || 0) + (c.failed || 0) + (c.cancelled || 0);
  el('qBar').style.width = total ? `${Math.round(100 * finished / total)}%` : '0%';

  const job = (state.queue.jobs || []).find((j) => j.state === 'running');
  el('qNow').textContent = job
    ? `${job.name} — ${job.stage}${job.seconds ? ` (${job.seconds}s)` : ''}`
    : active ? 'starting…' : 'Queue idle. Add more scans any time.';

  const ready = state.items.filter((i) => !i.hasFinal && !(i.job && ['queued', 'running'].includes(i.job.state)));
  el('actions').hidden = state.items.length === 0;
  el('restoreAll').disabled = ready.length === 0;
  el('readyNote').textContent = ready.length
    ? `${ready.length} scan${ready.length === 1 ? '' : 's'} not yet restored`
    : 'Everything is restored.';
}

function renderSteps() {
  const items = state.items;
  const c = state.queue.counts || {};
  const anyPrepared = items.some((i) => i.crop || i.hasMask);
  const anyDone = items.some((i) => i.hasFinal);
  const busy = (c.running || 0) + (c.queued || 0) > 0;

  const on = { step1: items.length === 0, step2: items.length > 0 && !busy && !anyDone, step3: busy, step4: anyDone && !busy };
  const done = { step1: items.length > 0, step2: anyPrepared, step3: anyDone, step4: false };
  for (const id of ['step1', 'step2', 'step3', 'step4']) {
    el(id).classList.toggle('on', !!on[id]);
    el(id).classList.toggle('done', !!done[id] && !on[id]);
  }
}

/* ---------- polling ---------- */

async function refresh() {
  try {
    state = await api('/api/state');
    render();
  } catch (e) {
    toast(`Lost contact with the server: ${e.message}`, 'bad');
  }
  const busy = state.queue?.busy;
  clearTimeout(pollTimer);
  pollTimer = setTimeout(refresh, busy ? 1200 : 4000);
}

el('restoreAll').onclick = async () => {
  const r = await api('/api/submit-all', { method: 'POST' });
  toast(r.queued ? `Queued ${r.queued} scan${r.queued === 1 ? '' : 's'}` : 'Nothing left to restore');
  refresh();
};
el('clearDone').onclick = async () => { await api('/api/clear-finished', { method: 'POST' }); refresh(); };

async function checkGpu() {
  try {
    const h = await api('/api/health');
    el('gpuDot').className = 'dot ' + (h.reachable ? 'ok' : 'bad');
    el('gpuText').textContent = h.reachable
      ? `AI ready — ${h.face_plugin || 'no face model'}`
      : 'AI offline — scans will only get basic repair';
  } catch {
    el('gpuDot').className = 'dot bad';
    el('gpuText').textContent = 'AI status unknown';
  }
}

/* ---------- editor ---------- */

const stage = el('stage');
const edImg = el('edImg');
const canvas = el('edCanvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });

function setTool(next) {
  tool = next;
  for (const [id, name] of [['tCrop', 'crop'], ['tDamage', 'damage'], ['tKeep', 'keep'], ['tErase', 'erase']]) {
    el(id).classList.toggle('on', name === next);
    el(id).classList.toggle('keep', name === 'keep');
  }
  stage.className = 'stage ' + (next === 'crop' ? 'crop' : 'paint');
  canvas.style.pointerEvents = 'none';
  // The dimmed surround stays up in every tool so the kept area is always clear.
  drawCropBox();
}

function drawCropBox() {
  const c = editing?.crop;
  const box = el('cropbox');
  box.classList.remove('drawing');
  if (!c) { box.style.display = 'none'; return; }
  const r = edImg.getBoundingClientRect();
  const sx = r.width / editing.sourceWidth;
  const sy = r.height / editing.sourceHeight;
  box.style.display = 'block';
  box.style.left = `${c.x * sx}px`;
  box.style.top = `${c.y * sy}px`;
  box.style.width = `${c.width * sx}px`;
  box.style.height = `${c.height * sy}px`;
}

function pushHistory() {
  if (history.length > 14) history.shift();
  history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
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
    let colour = null;
    if (keep && keep.data[i] > 127) colour = COLOURS.keep;
    else if (dmg && dmg.data[i] > 127) colour = COLOURS.damage;
    if (colour) {
      out.data[i] = colour[0]; out.data[i + 1] = colour[1]; out.data[i + 2] = colour[2]; out.data[i + 3] = 255;
    }
  }
  ctx.putImageData(out, 0, 0);
}

async function openEditor(name) {
  const item = state.items.find((i) => i.name === name);
  if (!item) return;
  editing = { name, crop: item.crop, sourceWidth: 0, sourceHeight: 0 };
  history = [];

  el('editor').hidden = false;
  el('edTitle').textContent = name;
  el('clearCrop').hidden = !item.crop;

  await new Promise((r) => { edImg.onload = r; edImg.src = `/api/source/${name}?t=${Date.now()}`; });
  editing.sourceWidth = edImg.naturalWidth;
  editing.sourceHeight = edImg.naturalHeight;

  // Masks live in cropped coordinates; the preview shows the full scan.
  const c = item.crop;
  canvas.width = c ? c.width : edImg.naturalWidth;
  canvas.height = c ? c.height : edImg.naturalHeight;
  positionCanvas();
  await loadLayers(name, false);
  el('alpha').oninput();
  setTool(item.crop ? 'damage' : 'crop');
}

function positionCanvas() {
  const c = editing.crop;
  if (!c) {
    Object.assign(canvas.style, { left: '0', top: '0', width: '100%', height: '100%' });
    return;
  }
  const r = edImg.getBoundingClientRect();
  const sx = r.width / editing.sourceWidth;
  const sy = r.height / editing.sourceHeight;
  Object.assign(canvas.style, {
    left: `${c.x * sx}px`, top: `${c.y * sy}px`,
    width: `${c.width * sx}px`, height: `${c.height * sy}px`,
  });
}

function pointIn(ev, element) {
  const r = element.getBoundingClientRect();
  return { x: (ev.clientX - r.left) / r.width, y: (ev.clientY - r.top) / r.height };
}

function dab(p) {
  const colour = COLOURS[tool];
  ctx.globalCompositeOperation = colour ? 'source-over' : 'destination-out';
  if (colour) ctx.fillStyle = `rgba(${colour.join(',')},1)`;
  ctx.beginPath();
  ctx.arc(p.x * canvas.width, p.y * canvas.height, brush / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = 'source-over';
}

stage.addEventListener('pointerdown', (e) => {
  if (!editing) return;
  stage.setPointerCapture(e.pointerId);
  if (tool === 'crop') {
    const p = pointIn(e, edImg);
    cropDrag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
    return;
  }
  pushHistory();
  painting = true;
  dab(pointIn(e, canvas));
});

stage.addEventListener('pointermove', (e) => {
  if (cropDrag) {
    const p = pointIn(e, edImg);
    cropDrag.x1 = p.x; cropDrag.y1 = p.y;
    const r = edImg.getBoundingClientRect();
    const box = el('cropbox');
    box.classList.add('drawing');
    box.style.display = 'block';
    box.style.left = `${Math.min(cropDrag.x0, cropDrag.x1) * r.width}px`;
    box.style.top = `${Math.min(cropDrag.y0, cropDrag.y1) * r.height}px`;
    box.style.width = `${Math.abs(cropDrag.x1 - cropDrag.x0) * r.width}px`;
    box.style.height = `${Math.abs(cropDrag.y1 - cropDrag.y0) * r.height}px`;
    return;
  }
  if (painting) dab(pointIn(e, canvas));
});

stage.addEventListener('pointerup', async (e) => {
  stage.releasePointerCapture(e.pointerId);
  painting = false;
  if (!cropDrag) return;

  const d = cropDrag; cropDrag = null;
  const w = Math.abs(d.x1 - d.x0) * editing.sourceWidth;
  const h = Math.abs(d.y1 - d.y0) * editing.sourceHeight;
  if (w < 24 || h < 24) { drawCropBox(); return; }

  const box = {
    x: Math.round(Math.min(d.x0, d.x1) * editing.sourceWidth),
    y: Math.round(Math.min(d.y0, d.y1) * editing.sourceHeight),
    width: Math.round(w), height: Math.round(h),
  };
  const saved = await api(`/api/crop/${editing.name}`, {
    method: 'POST', body: JSON.stringify(box),
  });
  editing.crop = saved.crop;
  el('clearCrop').hidden = false;
  canvas.width = saved.crop.width;
  canvas.height = saved.crop.height;
  positionCanvas();
  await loadLayers(editing.name, true);
  toast('Crop set. Marks were reset to match the new frame.', 'ok');
  setTool('damage');
});

el('tCrop').onclick = () => setTool('crop');
el('tDamage').onclick = () => setTool('damage');
el('tKeep').onclick = () => setTool('keep');
el('tErase').onclick = () => setTool('erase');
el('brush').oninput = (e) => { brush = +e.target.value; el('brushV').textContent = brush; };
el('alpha').oninput = () => { canvas.style.opacity = el('alpha').value / 100; };
el('undo').onclick = () => { const s = history.pop(); if (s) ctx.putImageData(s, 0, 0); };
el('resetAuto').onclick = async () => { pushHistory(); await loadLayers(editing.name, true); toast('Back to the automatic marks'); };
el('clearCrop').onclick = async () => {
  await api(`/api/crop/${editing.name}`, { method: 'POST', body: JSON.stringify({ clear: true }) });
  toast('Crop cleared');
  const name = editing.name;
  closeEditor();
  await refresh();
  openEditor(name);
};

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

function closeEditor() {
  el('editor').hidden = true;
  editing = null;
  history = [];
}
el('edClose').onclick = () => { closeEditor(); refresh(); };

el('edSave').onclick = async () => {
  if (!editing) return;
  const name = editing.name;
  try {
    const src = ctx.getImageData(0, 0, canvas.width, canvas.height);
    await api(`/api/mask/${name}`, { method: 'POST', body: await splitLayer(src, 'damage') });
    await api(`/api/protect/${name}`, { method: 'POST', body: await splitLayer(src, 'keep') });
    await api(`/api/submit/${name}`, { method: 'POST' });
    closeEditor();
    toast(`${name} queued for restoring`, 'ok');
    refresh();
  } catch (e) {
    toast(`Could not save: ${e.message}`, 'bad');
  }
};

addEventListener('keydown', (e) => {
  if (el('editor').hidden) return;
  if (e.key === 'Escape') { closeEditor(); refresh(); return; }
  if (e.ctrlKey && e.key === 'z') { e.preventDefault(); el('undo').click(); return; }
  if (e.ctrlKey && e.key === 's') { e.preventDefault(); el('edSave').click(); return; }
  const key = e.key.toLowerCase();
  if (key === 'c') setTool('crop');
  if (key === 'b') setTool('damage');
  if (key === 'k') setTool('keep');
  if (key === 'e') setTool('erase');
  if (e.key === '[') { el('brush').value = Math.max(6, brush - 12); el('brush').oninput({ target: el('brush') }); }
  if (e.key === ']') { el('brush').value = Math.min(320, brush + 12); el('brush').oninput({ target: el('brush') }); }
});

addEventListener('resize', () => { if (editing) { positionCanvas(); drawCropBox(); } });

refresh();
checkGpu();
setInterval(checkGpu, 20000);
