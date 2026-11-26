/*
 * Lector DXF (ASCII) mínimo, sin dependencias.
 * Extrae del espacio modelo: LINE, ARC, CIRCLE, LWPOLYLINE y POLYLINE 2D.
 * Devuelve segmentos atómicos (rectas y arcos) en coordenadas WCS (plano XY).
 *
 * Formato de un segmento:
 *   { type: 'line', start: [x,y], end: [x,y] }
 *   { type: 'arc',  start, end, center: [x,y], radius, a0 (grados), sweep (grados, + = antihorario), full }
 */
(function (root) {
  'use strict';

  const EPS = 1e-9;
  const toRad = (a) => (a * Math.PI) / 180;
  const toDeg = (a) => (a * 180) / Math.PI;
  const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
  const polar = (c, r, aDeg) => [c[0] + r * Math.cos(toRad(aDeg)), c[1] + r * Math.sin(toRad(aDeg))];

  function lineSeg(p0, p1) {
    if (dist(p0, p1) < EPS) return null; // longitud cero: se ignora
    return { type: 'line', start: p0, end: p1 };
  }

  function arcSeg(center, radius, a0, sweep, full) {
    return {
      type: 'arc',
      center,
      radius,
      a0,
      sweep,
      full: !!full,
      start: polar(center, radius, a0),
      end: full ? polar(center, radius, a0) : polar(center, radius, a0 + sweep),
    };
  }

  /* Arco definido por dos vértices y un "bulge" (tan(ángulo/4); signo + = antihorario). */
  function bulgeSeg(p0, p1, b) {
    if (Math.abs(b) < 1e-12) return lineSeg(p0, p1);
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const c = Math.hypot(dx, dy);
    if (c < 1e-12) return null;
    const theta = 4 * Math.atan(b); // barrido con signo (rad)
    const R = c / (2 * Math.abs(Math.sin(theta / 2)));
    const mid = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2];
    const n = [-dy / c, dx / c]; // normal a la izquierda de la cuerda
    let d = R * Math.cos(theta / 2);
    if (b < 0) d = -d;
    const center = [mid[0] + n[0] * d, mid[1] + n[1] * d];
    const a0 = toDeg(Math.atan2(p0[1] - center[1], p0[0] - center[0]));
    // Se conservan los vértices exactos como extremos (importante para unir cadenas)
    return { type: 'arc', center, radius: R, a0, sweep: toDeg(theta), full: false, start: p0, end: p1 };
  }

  /* ---------- Lectura de pares (código de grupo, valor) ---------- */
  function readPairs(text) {
    if (text.startsWith('AutoCAD Binary DXF')) {
      throw new Error('DXF binario no soportado. Expórtalo como DXF ASCII.');
    }
    const lines = text.split(/\r\n|\r|\n/);
    const pairs = [];
    for (let i = 0; i + 1 < lines.length; i += 2) {
      const raw = lines[i].trim();
      if (raw === '' && i + 2 >= lines.length) break;
      const code = parseInt(raw, 10);
      if (Number.isNaN(code)) throw new Error(`DXF mal formado cerca de la línea ${i + 1}.`);
      pairs.push([code, lines[i + 1].trim()]);
    }
    return pairs;
  }

  /* Agrupa los pares de una sección en entidades { type, codes:[[c,v],...] } */
  function sections(pairs) {
    const out = {};
    let i = 0;
    while (i < pairs.length) {
      if (pairs[i][0] === 0 && pairs[i][1] === 'SECTION' && pairs[i + 1] && pairs[i + 1][0] === 2) {
        const name = pairs[i + 1][1];
        i += 2;
        const ents = [];
        let cur = null;
        while (i < pairs.length && !(pairs[i][0] === 0 && pairs[i][1] === 'ENDSEC')) {
          const [c, v] = pairs[i];
          if (c === 0) {
            cur = { type: v, codes: [] };
            ents.push(cur);
          } else if (cur) {
            cur.codes.push([c, v]);
          } else {
            // pares sueltos al principio de la sección (p. ej. HEADER)
            cur = { type: '__HEAD__', codes: [[c, v]] };
            ents.push(cur);
          }
          i++;
        }
        out[name] = (out[name] || []).concat(ents);
      }
      i++;
    }
    return out;
  }

  const num = (ent, code, def) => {
    for (const [c, v] of ent.codes) if (c === code) return parseFloat(v);
    return def;
  };

  /* Sistema de coordenadas del objeto (OCS). Solo se admite extrusión ±Z.
     Con extrusión (0,0,-1) — típico de piezas reflejadas — X se invierte. */
  function ocs(ent) {
    const ex = num(ent, 210, 0);
    const ey = num(ent, 220, 0);
    const ez = num(ent, 230, 1);
    if (Math.abs(ex) > 1e-6 || Math.abs(ey) > 1e-6) return null; // plano inclinado: no soportado
    return ez < 0 ? -1 : 1;
  }

  function parseDxf(text) {
    const secs = sections(readPairs(text));
    const result = { segments: [], used: {}, skipped: {}, insunits: null };

    // Unidades del dibujo ($INSUNITS)
    const head = (secs.HEADER || []).flatMap((e) => e.codes);
    for (let k = 0; k < head.length; k++) {
      if (head[k][0] === 9 && head[k][1] === '$INSUNITS') {
        const nxt = head[k + 1];
        if (nxt && nxt[0] === 70) result.insunits = parseInt(nxt[1], 10);
      }
    }

    const ents = secs.ENTITIES || [];
    const count = (bag, t) => (bag[t] = (bag[t] || 0) + 1);
    const push = (s) => s && result.segments.push(s);

    for (let k = 0; k < ents.length; k++) {
      const e = ents[k];
      const t = e.type;
      if (t === '__HEAD__') continue;
      if (t === 'VERTEX' || t === 'SEQEND') continue; // consumidos por POLYLINE
      if (num(e, 67, 0) === 1) { count(result.skipped, t + ' (espacio papel)'); continue; }

      if (t === 'LINE') {
        push(lineSeg([num(e, 10, 0), num(e, 20, 0)], [num(e, 11, 0), num(e, 21, 0)]));
        count(result.used, t);
      } else if (t === 'ARC' || t === 'CIRCLE') {
        const m = ocs(e);
        if (m === null) { count(result.skipped, t + ' (plano no XY)'); continue; }
        const r = num(e, 40, 0);
        if (r < EPS) continue;
        let c = [num(e, 10, 0), num(e, 20, 0)];
        let a0, sweep, full = false;
        if (t === 'CIRCLE') {
          a0 = 0; sweep = 360; full = true;
        } else {
          const s = num(e, 50, 0), en = num(e, 51, 0);
          a0 = ((s % 360) + 360) % 360;
          sweep = ((((en - s) % 360) + 360) % 360); // en DXF los ARC van siempre en sentido antihorario
          if (sweep < 1e-9) { sweep = 360; full = true; }
        }
        if (m < 0) { c = [-c[0], c[1]]; a0 = 180 - a0; sweep = -sweep; }
        push(arcSeg(c, r, a0, sweep, full));
        count(result.used, t);
      } else if (t === 'LWPOLYLINE') {
        const m = ocs(e);
        if (m === null) { count(result.skipped, t + ' (plano no XY)'); continue; }
        const closed = (num(e, 70, 0) & 1) === 1;
        const pts = [];
        let cur = null;
        for (const [c, v] of e.codes) {
          if (c === 10) { cur = { x: parseFloat(v), y: 0, b: 0 }; pts.push(cur); }
          else if (c === 20 && cur) cur.y = parseFloat(v);
          else if (c === 42 && cur) cur.b = parseFloat(v);
        }
        addPoly(pts, closed, m, push);
        count(result.used, t);
      } else if (t === 'POLYLINE') {
        const flags = num(e, 70, 0);
        // Consumir VERTEX hasta SEQEND
        const verts = [];
        let j = k + 1;
        for (; j < ents.length && ents[j].type !== 'SEQEND'; j++) {
          if (ents[j].type === 'VERTEX') verts.push(ents[j]);
        }
        k = j; // saltar SEQEND
        if (flags & (8 | 16 | 64)) { count(result.skipped, 'POLYLINE 3D/malla'); continue; }
        const m = ocs(e);
        if (m === null) { count(result.skipped, t + ' (plano no XY)'); continue; }
        const pts = verts.map((v) => ({ x: num(v, 10, 0), y: num(v, 20, 0), b: num(v, 42, 0) }));
        addPoly(pts, (flags & 1) === 1, m, push);
        count(result.used, t);
      } else {
        count(result.skipped, t);
      }
    }
    return result;
  }

  function addPoly(pts, closed, mirror, push) {
    const P = pts.map((p) => (mirror < 0 ? { x: -p.x, y: p.y, b: -p.b } : p));
    for (let i = 0; i + 1 < P.length; i++) {
      push(bulgeSeg([P[i].x, P[i].y], [P[i + 1].x, P[i + 1].y], P[i].b));
    }
    if (closed && P.length > 1) {
      const a = P[P.length - 1], b = P[0];
      push(bulgeSeg([a.x, a.y], [b.x, b.y], a.b));
    }
  }

  const api = { parseDxf, polar, dist, toRad, toDeg };
  root.DXF = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
