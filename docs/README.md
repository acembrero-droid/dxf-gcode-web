# DXF a G-code (versión web sin backend)

Port a JavaScript puro de la app Streamlit de este repositorio (`app.py`).
Todo se ejecuta en el navegador: sin servidor, sin dependencias externas y sin conexión a internet.

## Uso
- Web: https://acembrero-droid.github.io/dxf-gcode-web/ (GitHub Pages, carpeta `docs/` de `main`).
- Local: descarga esta carpeta y abre `index.html` con doble clic (funciona sin internet).

## Formato de salida
- **DDCS V4.1** (por defecto): `G4 P` en milisegundos enteros, sin comentarios ni caracteres no ASCII,
  `M5` + `M30` al final y extensión `.nc`.
- **Original**: G-code idéntico al de `app.py` (`G4 P` en segundos, comentarios con `;`, sin `M5`).

Antes de cortar, confirma las unidades de la pausa con `prueba-pausa-ddcs.nc` (hilo apagado, sin material):
mueve X +1 mm, pausa `G4 P3000` y vuelve. Si para unos 3 s, el perfil DDCS es correcto.

## Estructura
- `js/dxf.js`: lector DXF ASCII (LINE, ARC, CIRCLE, LWPOLYLINE, POLYLINE 2D, extrusión ±Z).
- `js/gcode.js`: encadenado de segmentos, orden de corte y generación de G-code.
- `js/preview.js`: vista previa en canvas (zoom, desplazamiento, encuadre).
- `js/app.js`: interfaz.

## Mismo comportamiento que el original
Con el perfil "Original": mismo formato de G-code (cabecera, `G1 … F`, `G2/G3` con I/J, `G4 P` en segundos proporcional
a la longitud), mismos parámetros y límites, mismo criterio de orden (empieza en la X mínima y luego
va a la cadena más cercana) y misma estimación de tiempo. En un DXF sin los casos problemáticos de
abajo, el G-code sale idéntico línea por línea.

## Diferencias (correcciones)
1. Arcos (`ARC`) de más de 180°: el original podía cortar el arco complementario.
2. Arcos de polilínea con bulge ≥ 1 (p. ej. semicírculos de una ranura): el original podía invertir el sentido.
3. Polilíneas abiertas: el original podía dejar segmentos sin cortar si entraba por un vértice intermedio.
4. `CIRCLE` y `POLYLINE` 2D: el original los ignoraba sin avisar. Ahora se cortan.
5. Extrusión (0,0,-1) (piezas reflejadas en CAD): ahora se interpreta bien.
6. Las uniones dentro de la tolerancia no fallan cuando los puntos caen en lados distintos del redondeo.
7. Avisa de las entidades ignoradas (SPLINE, ELLIPSE, INSERT…) y de si las unidades del DXF no son mm.

## Limitaciones
- No soporta DXF binario, SPLINE, ELLIPSE ni bloques (INSERT). Tampoco los soportaba el original.
- Las unidades de `G4 P` en DDCS (ms) salen de la tabla del manual V4.1; compruébalo con el archivo de prueba.
