const el = (id) => document.getElementById(id);
const COLOURS = { damage: [255, 64, 64], keep: [70, 200, 124] };

let state = { items: [], queue: { counts: {}, jobs: [] } };
let editing = null;
let tool = 'damage';
let brush = 70;
let painting = false;
let history = [];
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
  if (item.hasFinal) return item.stale ? ['stale', 'out of date'] : ['done', 'restored'];
  return ['ready', 'ready'];
}

function renderScans() {
  const scans = state.scans || [];
  el('library').hidden = scans.length === 0;
  el('photosSec').hidden = state.items.length === 0;

  const host = el('scans');
  host.innerHTML = '';
  for (const scan of scans) {
    const card = document.createElement('div');
    card.className = 'scan';
    const n = scan.photos.length;
    card.innerHTML = `
      <div class="shot"><img loading="lazy" src="/api/scan/${encodeURIComponent(scan.file)}" alt=""></div>
      <div class="meta">
        <span class="file">${scan.file}</span>
        <span class="count">${n ? `<b>${n}</b> photo${n === 1 ? '' : 's'} cut from this` : 'no photos yet'}</span>
      </div>`;

    const meta = card.querySelector('.meta');
    meta.append(button('Add a photo', 'small', async () => {
      const made = await api(`/api/add-photo/${encodeURIComponent(scan.file)}`, { method: 'POST' });
      toast(`${made.item.name} added — set its corners`, 'ok');
      await refresh();
      openEditor(made.item.name);
    }));
    host.append(card);
  }
}

function render() {
  const grid = el('grid');
  const items = state.items;
  renderScans();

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
    card.className = 'card' + (cls === 'running' || cls === 'queued' ? ' busy' : cls === 'done' ? ' done' : cls === 'failed' ? ' failed' : cls === 'stale' ? ' stale' : '');

    const src = item.hasFinal ? `/api/final/${item.name}` : `/api/straight/${item.name}`;
    const size = item.cropSize;
    const dims = item.crop
      ? `${size ? `${size[0]} × ${size[1]}` : 'corners set'}${item.crop.rotate ? `, turned ${item.crop.rotate}°` : ''}`
      : 'whole scan';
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
    if (item.hasFinal) {
      // Judging the result is the point of the page, so make it the first action.
      actions.append(button('Compare', 'small primary', () => openViewer(item.name)));
      card.querySelector('.thumb').style.cursor = 'zoom-in';
      card.querySelector('.thumb').onclick = () => openViewer(item.name);
    }
    actions.append(button(item.hasFinal ? 'Crop & mark' : 'Crop & mark', 'small', () => openEditor(item.name)));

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

  const ready = state.items.filter((i) => (!i.hasFinal || i.stale) && !(i.job && ['queued', 'running'].includes(i.job.state)));
  el('restoreAll').disabled = ready.length === 0;
  el('readyNote').textContent = ready.length
    ? `\ photo\ waiting`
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

el('downloadAll').onclick = () => {
  const done = state.items.filter((i) => i.hasFinal);
  if (!done.length) { toast('Nothing restored yet'); return; }
  // Browsers throttle a burst of downloads, so space them out.
  done.forEach((item, i) => setTimeout(() => {
    const a = document.createElement('a');
    a.href = `/api/final/${item.name}`;
    a.download = `${item.name}.jpg`;
    a.click();
  }, i * 400));
  toast(`Downloading ${done.length} photo${done.length === 1 ? '' : 's'}`);
};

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

/* ---------- before / after ---------- */

let viewing = null;

async function openViewer(name) {
  const item = state.items.find((i) => i.name === name);
  if (!item || !item.hasFinal) return;
  viewing = name;

  el('vwTitle').textContent = name;
  const size = item.cropSize;
  el('vwSize').textContent = size ? `${size[0]} × ${size[1]}` : '';
  el('viewer').hidden = false;

  // The "before" is the straightened crop, so the two line up pixel for pixel.
  await Promise.all([
    new Promise((r) => { el('vwAfter').onload = r; el('vwAfter').src = `/api/final/${name}?t=${Date.now()}`; }),
    new Promise((r) => { el('vwBeforeImg').onload = r; el('vwBeforeImg').src = `/api/straight/${name}?t=${Date.now()}`; }),
  ]);
  sizeBeforePane();
  setWipe(50);
}

function sizeBeforePane() {
  const r = el('vwAfter').getBoundingClientRect();
  const img = el('vwBeforeImg');
  img.style.width = `${r.width}px`;
  img.style.height = `${r.height}px`;
}

function setWipe(percent) {
  el('wipe').value = percent;
  el('beforePane').style.width = `${percent}%`;
  el('wipeLine').style.left = `${percent}%`;
}

el('wipe').oninput = (e) => setWipe(+e.target.value);
el('vwClose').onclick = () => { el('viewer').hidden = true; viewing = null; };
el('vwEdit').onclick = () => { el('viewer').hidden = true; openEditor(viewing); };
el('vwDownload').onclick = () => {
  const a = document.createElement('a');
  a.href = `/api/final/${viewing}`;
  a.download = `${viewing}.jpg`;
  a.click();
};

let heldWipe = 50;
const holdBefore = (down) => {
  if (down) { heldWipe = +el('wipe').value; setWipe(100); }
  else setWipe(heldWipe);
};
el('vwBefore').addEventListener('pointerdown', () => holdBefore(true));
for (const ev of ['pointerup', 'pointerleave']) el('vwBefore').addEventListener(ev, () => holdBefore(false));

addEventListener('resize', () => { if (viewing) sizeBeforePane(); });

/* ---------- editor ---------- */

const stage = el('stage');
const edImg = el('edImg');
const canvas = el('edCanvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });

const LABELS = ['1', '2', '3', '4'];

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
    // Corners are placed on the original scan, where the photo actually sits.
    await showImage(`/api/source/${editing.name}`);
    drawQuad();
  } else if (leavingCrop) {
    await commitQuad();
  }
}

function showImage(url) {
  return new Promise((resolve) => {
    edImg.onload = resolve;
    edImg.onerror = resolve;
    edImg.src = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
  });
}

/* ---- four-corner selection ---- */

function defaultQuad() {
  const w = editing.sourceWidth, h = editing.sourceHeight;
  const mx = w * 0.06, my = h * 0.06;
  return [[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]];
}

function orderedQuad(points) {
  const sum = points.map(([x, y]) => x + y);
  const diff = points.map(([x, y]) => y - x);
  const at = (arr, pick) => points[arr.indexOf(pick(...arr))];
  return [
    at(sum, Math.min), at(diff, Math.min), at(sum, Math.max), at(diff, Math.max),
  ];
}

function quadSize(points) {
  const [tl, tr, br, bl] = orderedQuad(points);
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  return [
    Math.round(Math.max(d(br, bl), d(tr, tl))),
    Math.round(Math.max(d(tr, br), d(tl, bl))),
  ];
}

function drawQuad() {
  if (!editing?.quad) return;
  const r = edImg.getBoundingClientRect();
  const sx = r.width / editing.sourceWidth;
  const sy = r.height / editing.sourceHeight;

  const svg = el('quad');
  svg.setAttribute('viewBox', `0 0 ${r.width} ${r.height}`);
  el('quadFill').setAttribute('points', editing.quad.map(([x, y]) => `${x * sx},${y * sy}`).join(' '));

  const host = el('handles');
  host.innerHTML = '';
  editing.quad.forEach(([x, y], i) => {
    const h = document.createElement('div');
    h.className = 'handle';
    h.textContent = LABELS[i];
    h.style.left = `${x * sx}px`;
    h.style.top = `${y * sy}px`;
    h.onpointerdown = (e) => {
      e.preventDefault();
      e.stopPropagation();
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

  const [w, h] = quadSize(editing.quad);
  el('quadSize').textContent = `Result: ${w} × ${h}`;
}

async function commitQuad() {
  if (!editing?.quad) return;
  try {
    const saved = await api(`/api/crop/${editing.name}`, {
      method: 'POST', body: JSON.stringify({ points: editing.quad, rotate: editing.rotate || 0 }),
    });
    editing.crop = saved.crop;
    el('clearCrop').hidden = false;
    canvas.width = saved.width;
    canvas.height = saved.height;
    await showImage(`/api/straight/${editing.name}`);
    Object.assign(canvas.style, { left: '0', top: '0', width: '100%', height: '100%' });
    await loadLayers(editing.name, true);
    toast(`Straightened to ${saved.width} × ${saved.height}. Marks reset to match.`, 'ok');
  } catch (e) {
    toast(`Could not set corners: ${e.message}`, 'bad');
  }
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
  editing = { name, crop: item.crop, quad: null, sourceWidth: 0, sourceHeight: 0 };
  history = [];

  el('editor').hidden = false;
  el('edTitle').textContent = name;
  el('clearCrop').hidden = !item.crop;

  // Corner coordinates live in the full-resolution scan's space, but the editor
  // only ever shows a downscaled preview, so take the size from the server.
  editing.sourceWidth = item.width || 0;
  editing.sourceHeight = item.height || 0;
  editing.rotate = item.crop?.rotate || 0;

  await showImage(`/api/source/${name}`);
  if (!editing.sourceWidth || !editing.sourceHeight) {
    editing.sourceWidth = edImg.naturalWidth;
    editing.sourceHeight = edImg.naturalHeight;
  }
  editing.quad = item.crop?.points
    ? item.crop.points.map(([x, y]) => [x, y])
    : defaultQuad();

  if (item.crop) {
    // Already has corners: paint on the straightened frame.
    const [w, h] = item.cropSize || quadSize(editing.quad);
    canvas.width = w;
    canvas.height = h;
    await showImage(`/api/straight/${name}`);
    Object.assign(canvas.style, { left: '0', top: '0', width: '100%', height: '100%' });
    await loadLayers(name, false);
    el('alpha').oninput();
    await setTool('damage');
  } else {
    canvas.width = edImg.naturalWidth;
    canvas.height = edImg.naturalHeight;
    Object.assign(canvas.style, { left: '0', top: '0', width: '100%', height: '100%' });
    el('alpha').oninput();
    await setTool('crop');
  }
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
  if (!editing || tool === 'crop') return;
  stage.setPointerCapture(e.pointerId);
  pushHistory();
  painting = true;
  dab(pointIn(e, canvas));
});

stage.addEventListener('pointermove', (e) => {
  if (painting) dab(pointIn(e, canvas));
});

stage.addEventListener('pointerup', (e) => {
  if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
  painting = false;
});

el('tCrop').onclick = () => setTool('crop');
el('quadFull').onclick = () => {
  editing.quad = [[0, 0], [editing.sourceWidth, 0], [editing.sourceWidth, editing.sourceHeight], [0, editing.sourceHeight]];
  drawQuad();
};
const turn = (by) => { editing.rotate = (((editing.rotate || 0) + by) % 360 + 360) % 360; drawQuad(); };
el('turnLeft').onclick = () => turn(-90);
el('turnRight').onclick = () => turn(90);
el('tDamage').onclick = () => setTool('damage');
el('tKeep').onclick = () => setTool('keep');
el('tErase').onclick = () => setTool('erase');
el('brush').oninput = (e) => { brush = +e.target.value; el('brushV').textContent = brush; };
el('alpha').oninput = () => { canvas.style.opacity = el('alpha').value / 100; };
el('undo').onclick = () => { const s = history.pop(); if (s) ctx.putImageData(s, 0, 0); };
el('resetAuto').onclick = async () => { pushHistory(); await loadLayers(editing.name, true); toast('Back to the automatic marks'); };
el('clearCrop').onclick = async () => {
  await api(`/api/crop/${editing.name}`, { method: 'POST', body: JSON.stringify({ clear: true }) });
  const name = editing.name;
  closeEditor();
  await refresh();
  await openEditor(name);
  toast('Corners cleared - the whole scan is selected again');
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
  if (tool === 'crop') await setTool('damage');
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
  if (!el('viewer').hidden && e.key === 'Escape') { el('vwClose').click(); return; }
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

addEventListener('resize', () => { if (tool === 'crop') drawQuad(); });

refresh();
checkGpu();
setInterval(checkGpu, 20000);
