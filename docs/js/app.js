(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const UNITS = { 0: 'sin unidades', 1: 'pulgadas', 2: 'pies', 4: 'mm', 5: 'cm', 6: 'metros' };

  let parsed = null;     // resultado de DXF.parseDxf
  let lastGcode = '';
  const preview = Preview($('canvas'));

  function setStatus(msg, kind) {
    const el = $('status');
    el.textContent = msg;
    el.className = 'status ' + (kind || '');
    el.hidden = !msg;
  }

  function summary(obj) {
    return Object.entries(obj).map(([k, v]) => `${k} × ${v}`).join(', ');
  }

  async function loadFile(file) {
    if (!file) return;
    $('results').hidden = true;
    try {
      const text = await file.text();
      parsed = DXF.parseDxf(text);
    } catch (err) {
      parsed = null;
      $('params').hidden = true;
      setStatus('No se pudo leer el DXF: ' + err.message, 'error');
      return;
    }
    $('fileName').textContent = file.name;
    $('outName').value = file.name.replace(/\.[^.]+$/, '') + ext();
    $('params').hidden = false;

    const notes = [];
    notes.push(`${parsed.segments.length} segmentos leídos (${summary(parsed.used) || 'ninguno'}).`);
    if (Object.keys(parsed.skipped).length) notes.push(`Ignorados: ${summary(parsed.skipped)}.`);
    if (parsed.insunits != null && parsed.insunits !== 4 && parsed.insunits !== 0) {
      notes.push(`Atención: el DXF declara unidades en ${UNITS[parsed.insunits] || 'código ' + parsed.insunits}; el G-code se genera tal cual en mm (G21).`);
    }
    const warn = Object.keys(parsed.skipped).length || (parsed.insunits != null && ![0, 4].includes(parsed.insunits));
    setStatus(notes.join(' '), parsed.segments.length ? (warn ? 'warn' : 'ok') : 'error');
  }

  const ext = () => ($('profile').value === 'ddcs' ? '.nc' : '.gcode');

  function readNum(id) {
    const el = $(id);
    const v = parseFloat(el.value);
    const min = parseFloat(el.min), max = parseFloat(el.max);
    if (!Number.isFinite(v) || v < min || v > max) {
      throw new Error(`"${el.labels[0].textContent}" debe estar entre ${min} y ${max}.`);
    }
    return v;
  }

  function generate() {
    if (!parsed) return;
    let opts;
    try {
      opts = { feed: readNum('feed'), pauseMs: readNum('pause'), joinTol: readNum('tol'), profile: $('profile').value };
    } catch (err) {
      setStatus(err.message, 'error');
      return;
    }
    const res = GCODE.generateGcode(parsed.segments, opts);
    lastGcode = res.gcode.join('\n');
    $('results').hidden = false;
    $('time').textContent = GCODE.formatTime(res.totalTime);
    $('gcode').value = lastGcode;
    const s = res.stats;
    $('stats').textContent =
      `${s.chains} cadenas · ${s.segments} segmentos · corte ${s.cutLength.toFixed(1)} mm · ` +
      `${s.linkMoves} enlaces (${s.linkLength.toFixed(1)} mm) · ${res.gcode.length} líneas`;
    const b = s.bbox;
    const f2 = (v) => v.toFixed(2);
    $('dims').textContent =
      `${f2(b.x1 - b.x0)} × ${f2(b.y1 - b.y0)} mm (X ${f2(b.x0)} → ${f2(b.x1)} · Y ${f2(b.y0)} → ${f2(b.y1)})`;
    preview.set(res);
  }

  preview.onCursor((p) => {
    $('cursor').textContent = p ? `Cursor: X ${p[0].toFixed(2)} · Y ${p[1].toFixed(2)}` : '';
  });

  function download() {
    const name = $('outName').value.trim() || 'salida.gcode';
    const blob = new Blob([lastGcode], { type: 'text/plain' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // Eventos
  $('file').addEventListener('change', (e) => loadFile(e.target.files[0]));
  const drop = $('drop');
  ['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, () => drop.classList.remove('over')));
  drop.addEventListener('drop', (e) => { e.preventDefault(); loadFile(e.dataTransfer.files[0]); });
  $('profile').addEventListener('change', () => {
    const el = $('outName');
    el.value = el.value.replace(/\.(gcode|nc)$/i, '') + ext();
    if (!$('results').hidden) generate();
  });
  $('generate').addEventListener('click', generate);
  $('download').addEventListener('click', download);
  $('fit').addEventListener('click', () => preview.fit());
})();
