/*
 * Vista previa en <canvas>: escala 1:1 en X/Y, zoom con rueda, arrastre para mover,
 * doble clic para encuadrar. Azul = corte de la geometría; naranja discontinuo = tramos
 * de enlace entre cadenas (el hilo también corta ahí); verde = inicio; rojo = final.
 */
(function (root) {
  'use strict';

  function Preview(canvas) {
    const ctx = canvas.getContext('2d');
    let data = null; // { preview, stats }
    let view = { s: 1, tx: 0, ty: 0 };
    let bbox = null;
    let onCursor = null; // callback con la coordenada (mm) bajo el cursor

    function css(name) {
      return getComputedStyle(canvas).getPropertyValue(name).trim();
    }

    function computeBBox() {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const s of data.preview) {
        for (const p of [s.a, s.b]) {
          if (p[0] < x0) x0 = p[0];
          if (p[1] < y0) y0 = p[1];
          if (p[0] > x1) x1 = p[0];
          if (p[1] > y1) y1 = p[1];
        }
      }
      if (!isFinite(x0)) return null;
      return { x0, y0, x1, y1 };
    }

    function resize() {
      const r = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(r.width * dpr));
      canvas.height = Math.max(1, Math.round(r.height * dpr));
      draw();
    }

    function fit() {
      if (!bbox) return;
      const W = canvas.width, H = canvas.height, pad = 30 * (window.devicePixelRatio || 1);
      const w = Math.max(bbox.x1 - bbox.x0, 1e-6), h = Math.max(bbox.y1 - bbox.y0, 1e-6);
      view.s = Math.min((W - 2 * pad) / w, (H - 2 * pad) / h);
      view.tx = W / 2 - view.s * (bbox.x0 + bbox.x1) / 2;
      view.ty = H / 2 + view.s * (bbox.y0 + bbox.y1) / 2;
      draw();
    }

    const X = (x) => view.tx + view.s * x;
    const Y = (y) => view.ty - view.s * y; // Y hacia arriba, como en CAD

    function drawGrid() {
      // rejilla con paso "redondo" (1, 2, 5 × 10^n mm) de unos 80 px
      const dpr = window.devicePixelRatio || 1;
      const target = (80 * dpr) / view.s;
      const pow = Math.pow(10, Math.floor(Math.log10(target)));
      const step = [1, 2, 5, 10].map((k) => k * pow).find((v) => v >= target);
      const W = canvas.width, H = canvas.height;
      const wx0 = -view.tx / view.s, wx1 = (W - view.tx) / view.s;
      const wy0 = (view.ty - H) / view.s, wy1 = view.ty / view.s;
      ctx.lineWidth = 1;
      ctx.strokeStyle = css('--grid');
      ctx.fillStyle = css('--muted');
      ctx.font = `${11 * dpr}px system-ui, sans-serif`;
      ctx.beginPath();
      for (let x = Math.ceil(wx0 / step) * step; x <= wx1; x += step) { ctx.moveTo(X(x), 0); ctx.lineTo(X(x), H); }
      for (let y = Math.ceil(wy0 / step) * step; y <= wy1; y += step) { ctx.moveTo(0, Y(y)); ctx.lineTo(W, Y(y)); }
      ctx.stroke();
      const dec = step < 1 ? Math.ceil(-Math.log10(step)) : 0;
      for (let x = Math.ceil(wx0 / step) * step; x <= wx1; x += step) ctx.fillText(x.toFixed(dec), X(x) + 3 * dpr, H - 4 * dpr);
      for (let y = Math.ceil(wy0 / step) * step; y <= wy1; y += step) ctx.fillText(y.toFixed(dec), 3 * dpr, Y(y) - 3 * dpr);
    }

    function draw() {
      const W = canvas.width, H = canvas.height;
      ctx.fillStyle = css('--canvas-bg');
      ctx.fillRect(0, 0, W, H);
      if (!data) return;
      drawGrid();
      const dpr = window.devicePixelRatio || 1;

      // enlaces
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      ctx.strokeStyle = css('--link');
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      for (const s of data.preview) if (s.link) { ctx.moveTo(X(s.a[0]), Y(s.a[1])); ctx.lineTo(X(s.b[0]), Y(s.b[1])); }
      ctx.stroke();
      ctx.setLineDash([]);

      // corte
      ctx.strokeStyle = css('--cut');
      ctx.lineWidth = 1.4 * dpr;
      ctx.beginPath();
      for (const s of data.preview) if (!s.link) { ctx.moveTo(X(s.a[0]), Y(s.a[1])); ctx.lineTo(X(s.b[0]), Y(s.b[1])); }
      ctx.stroke();

      const dot = (p, color) => {
        if (!p) return;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(X(p[0]), Y(p[1]), 5 * dpr, 0, Math.PI * 2);
        ctx.fill();
      };
      dot(data.stats.end, css('--end'));
      dot(data.stats.start, css('--start'));
    }

    // Interacción
    let drag = null;
    canvas.addEventListener('pointerdown', (e) => {
      drag = { x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (onCursor) {
        const dpr = window.devicePixelRatio || 1;
        const r = canvas.getBoundingClientRect();
        const mx = (e.clientX - r.left) * dpr, my = (e.clientY - r.top) * dpr;
        onCursor([(mx - view.tx) / view.s, (view.ty - my) / view.s]);
      }
      if (!drag) return;
      const dpr = window.devicePixelRatio || 1;
      view.tx = drag.tx + (e.clientX - drag.x) * dpr;
      view.ty = drag.ty + (e.clientY - drag.y) * dpr;
      draw();
    });
    canvas.addEventListener('pointerleave', () => onCursor && onCursor(null));
    canvas.addEventListener('pointerup', () => (drag = null));
    canvas.addEventListener('pointercancel', () => (drag = null));
    canvas.addEventListener('dblclick', fit);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const dpr = window.devicePixelRatio || 1;
      const r = canvas.getBoundingClientRect();
      const mx = (e.clientX - r.left) * dpr, my = (e.clientY - r.top) * dpr;
      const k = Math.exp(-e.deltaY * 0.0015);
      view.tx = mx - (mx - view.tx) * k;
      view.ty = my - (my - view.ty) * k;
      view.s *= k;
      draw();
    }, { passive: false });

    new ResizeObserver(resize).observe(canvas);
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);

    return {
      set(d) { data = d; bbox = d ? computeBBox() : null; resize(); fit(); },
      fit,
      onCursor(fn) { onCursor = fn; },
    };
  }

  root.Preview = Preview;
})(window);
