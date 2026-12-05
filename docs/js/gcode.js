/*
 * Generación de G-code continuo para corte por hilo (2 ejes).
 * Misma lógica de salida que el app.py original:
 *   - empieza en el punto con X mínima,
 *   - encadena segmentos que se tocan (tolerancia de unión),
 *   - salta a la siguiente cadena más cercana (siempre con G1: el hilo no se levanta),
 *   - G2/G3 con I/J para arcos,
 *   - pausa G4 proporcional a la longitud de cada segmento.
 */
(function (root) {
  'use strict';

  const D = root.DXF || (typeof require !== 'undefined' ? require('./dxf.js') : null);
  const { polar, dist, toRad } = D;

  /* ---------- Nodos: agrupa extremos a menos de `tol` ---------- */
  function buildNodes(segs, tol) {
    const grid = new Map();
    const nodes = [];
    const cell = (v) => Math.floor(v / tol);
    function nodeFor(p) {
      const ix = cell(p[0]), iy = cell(p[1]);
      let best = -1, bd = Infinity;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const arr = grid.get((ix + dx) + ',' + (iy + dy));
          if (!arr) continue;
          for (const id of arr) {
            const d = dist(nodes[id].pt, p);
            if (d <= tol && d < bd) { bd = d; best = id; }
          }
        }
      }
      if (best >= 0) return best;
      const id = nodes.length;
      nodes.push({ pt: p, inc: [] });
      const k = ix + ',' + iy;
      if (!grid.has(k)) grid.set(k, []);
      grid.get(k).push(id);
      return id;
    }
    segs.forEach((s, i) => {
      s.n0 = nodeFor(s.start);
      s.n1 = nodeFor(s.end);
      nodes[s.n0].inc.push(i);
      if (s.n1 !== s.n0) nodes[s.n1].inc.push(i);
    });
    return nodes;
  }

  /* ---------- Cadenas: recorridos continuos sin repetir segmentos ----------
     Se arranca primero desde nodos de grado impar (extremos de trazados abiertos),
     así una polilínea abierta queda en UNA sola cadena; lo que queda son lazos cerrados. */
  function buildChains(segs, nodes) {
    const used = new Uint8Array(segs.length);
    const oddFree = (n) => {
      let d = 0;
      for (const i of nodes[n].inc) if (!used[i] && segs[i].n0 !== segs[i].n1) d++;
      return d % 2 === 1;
    };
    const hasFree = (n) => nodes[n].inc.some((i) => !used[i]);
    function walk(n) {
      const start = n;
      const items = [];
      for (;;) {
        const i = nodes[n].inc.find((x) => !used[x]);
        if (i === undefined) break;
        used[i] = 1;
        const s = segs[i];
        const rev = s.n0 !== n;
        items.push({ i, rev });
        n = rev ? s.n0 : s.n1;
      }
      return { items, closed: n === start };
    }
    const chains = [];
    for (let n = 0; n < nodes.length; n++) while (oddFree(n)) chains.push(walk(n));
    for (let n = 0; n < nodes.length; n++) while (hasFree(n)) chains.push(walk(n));
    return chains;
  }

  /* Segmento orientado en el sentido de recorrido */
  function orient(s, rev) {
    if (s.type === 'line') return rev ? { type: 'line', start: s.end, end: s.start } : s;
    if (!rev) return s;
    return { ...s, start: s.end, end: s.start, a0: s.a0 + s.sweep, sweep: -s.sweep };
  }

  /* Puntos por los que se puede entrar en una cadena SIN dejar segmentos sin cortar */
  function entryCandidates(chain, segs) {
    const it = chain.items;
    const first = segs[it[0].i];
    if (it.length === 1 && first.full) {
      return [{ kind: 'circle', seg: first }];
    }
    if (!chain.closed) {
      const a = orient(segs[it[0].i], it[0].rev).start;
      const last = it[it.length - 1];
      const b = orient(segs[last.i], last.rev).end;
      return [{ kind: 'fwd', pt: a }, { kind: 'rev', pt: b }];
    }
    return it.map((x, k) => ({ kind: 'rot', k, pt: orient(segs[x.i], x.rev).start }));
  }

  /* Resuelve el punto concreto de un candidato. `ref` = punto actual (o null → X mínima) */
  function candidatePoint(c, ref) {
    if (c.kind !== 'circle') return c.pt;
    const s = c.seg;
    const ang = ref ? (Math.atan2(ref[1] - s.center[1], ref[0] - s.center[0]) * 180) / Math.PI : 180;
    return polar(s.center, s.radius, ang);
  }

  function orientedSequence(chain, c, segs, ref) {
    const it = chain.items;
    if (c.kind === 'circle') {
      const s = c.seg;
      const ang = ref ? (Math.atan2(ref[1] - s.center[1], ref[0] - s.center[0]) * 180) / Math.PI : 180;
      const p = polar(s.center, s.radius, ang);
      return [{ ...s, a0: ang, start: p, end: p }];
    }
    if (c.kind === 'fwd') return it.map((x) => orient(segs[x.i], x.rev));
    if (c.kind === 'rev') return it.slice().reverse().map((x) => orient(segs[x.i], !x.rev));
    const rot = it.slice(c.k).concat(it.slice(0, c.k));
    return rot.map((x) => orient(segs[x.i], x.rev));
  }

  const f3 = (v) => v.toFixed(3);

  function generateGcode(segments, opts) {
    const feed = opts.feed;
    const pauseMs = opts.pauseMs;
    const tol = opts.joinTol;
    const arcSteps = opts.arcSegments || 24;
    // Perfil 'ddcs' (DDCS V4.1, estilo Fanuc): sin comentarios ni caracteres no ASCII,
    // G4 P en milisegundos enteros, y M5 + M30 al final.
    // Perfil 'original': salida idéntica al app.py original.
    const ddcs = opts.profile === 'ddcs';

    const gcode = ddcs
      ? ['G21', 'G90', `G1 F${feed}`, 'M3']
      : ['G21 ; mm', 'G90 ; coordenadas absolutas', `G1 F${feed}`, 'M3 ; 🔥 ENCENDER HILO'];
    const preview = []; // { a, b, link }
    const stats = { chains: 0, segments: segments.length, linkMoves: 0, linkLength: 0, cutLength: 0, start: null, end: null };
    let totalTime = 0;
    if (!segments.length) return { gcode: ['G21', 'G90'], preview, totalTime, stats };

    const segs = segments.map((s) => ({ ...s }));
    const nodes = buildNodes(segs, tol);
    const chains = buildChains(segs, nodes);
    stats.chains = chains.length;

    // 1) Plan: primera cadena = la del punto de entrada con X mínima; luego, la más cercana
    const remaining = chains.map((ch) => ({ ch, cands: entryCandidates(ch, segs) }));
    const plan = [];
    let cur = null;
    while (remaining.length) {
      let best = null;
      remaining.forEach((r, ri) => {
        for (const c of r.cands) {
          const p = candidatePoint(c, cur);
          const score = cur ? dist(cur, p) : p[0];
          if (!best || score < best.score) best = { ri, c, score };
        }
      });
      const r = remaining.splice(best.ri, 1)[0];
      const seq = orientedSequence(r.ch, best.c, segs, cur);
      plan.push(seq);
      cur = seq[seq.length - 1].end;
    }

    // 2) Emitir G-code (mismo formato que el original)
    let current = null;
    const moveTo = (p, link) => {
      gcode.push(`G1 X${f3(p[0])} Y${f3(p[1])} F${feed}`);
      if (current) {
        const d = dist(current, p);
        preview.push({ a: current, b: p, link });
        totalTime += d / (feed / 60);
        if (link) { stats.linkMoves++; stats.linkLength += d; } else stats.cutLength += d;
      }
      current = p;
    };
    const pause = (L) => {
      if (ddcs) {
        const ms = Math.round(pauseMs * L);
        gcode.push(`G4 P${ms}`);
        totalTime += ms / 1000;
      } else {
        const t = (pauseMs / 1000) * L;
        gcode.push(`G4 P${f3(t)} ; pausa`);
        totalTime += t;
      }
    };

    // Caja envolvente exacta de la geometría cortada (sin los enlaces)
    const bb = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
    const grow = (p) => {
      if (p[0] < bb.x0) bb.x0 = p[0];
      if (p[1] < bb.y0) bb.y0 = p[1];
      if (p[0] > bb.x1) bb.x1 = p[0];
      if (p[1] > bb.y1) bb.y1 = p[1];
    };
    const mod360 = (a) => ((a % 360) + 360) % 360;
    const growSeg = (s) => {
      grow(s.start);
      grow(s.end);
      if (s.type !== 'arc') return;
      for (const k of [0, 90, 180, 270]) {
        const inside = s.sweep > 0 ? mod360(k - s.a0) <= s.sweep : mod360(s.a0 - k) <= -s.sweep;
        if (inside) grow(polar(s.center, s.radius, k));
      }
    };
    stats.bbox = bb;

    for (const seq of plan) {
      for (const s of seq) {
        growSeg(s);
        if (!current || dist(current, s.start) > 1e-6) moveTo(s.start, true);
        if (!stats.start) stats.start = s.start;
        if (s.type === 'line') {
          moveTo(s.end, false);
          pause(dist(s.start, s.end));
        } else {
          const [cx, cy] = s.center;
          const I = cx - s.start[0], J = cy - s.start[1];
          gcode.push(`${s.sweep > 0 ? 'G3' : 'G2'} X${f3(s.end[0])} Y${f3(s.end[1])} I${f3(I)} J${f3(J)} F${feed}`);
          const L = Math.abs(toRad(s.sweep)) * s.radius;
          totalTime += L / (feed / 60);
          stats.cutLength += L;
          const steps = Math.max(8, Math.trunc((arcSteps * Math.abs(s.sweep)) / 180));
          let prev = polar(s.center, s.radius, s.a0);
          for (let k = 1; k <= steps; k++) {
            const p = polar(s.center, s.radius, s.a0 + s.sweep * (k / steps));
            preview.push({ a: prev, b: p, link: false });
            prev = p;
          }
          current = s.end;
          pause(L);
        }
      }
    }
    stats.end = current;
    if (ddcs) gcode.push('M5', 'M30');
    return { gcode, preview, totalTime, stats };
  }

  function formatTime(seconds) {
    const t = Math.round(seconds);
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    const p = (n) => String(n).padStart(2, '0');
    return `${p(h)}:${p(m)}:${p(s)}`;
  }

  const api = { generateGcode, formatTime };
  root.GCODE = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
