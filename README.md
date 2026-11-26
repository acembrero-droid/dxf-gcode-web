# DXF a G-code Web

> **Versión web sin backend (JavaScript):** https://acembrero-droid.github.io/dxf-gcode-web/ · código en [`docs/`](docs/).
> Corrige errores de arcos y segmentos perdidos de `app.py` y tiene salida específica para DDCS V4.1. Detalles en [`docs/README.md`](docs/README.md).

Esta aplicación permite subir archivos DXF y generar G-code continuo para máquinas de hilo de 2 ejes, respetando la geometría exacta de líneas, polilíneas y arcos.

**Características:**
- Ordena las entidades DXF automáticamente.
- Genera G-code continuo sin saltos.
- Arcos tratados correctamente con G2/G3.
- Pausas proporcionales a la longitud.
- Vista previa del recorrido.

**Librerías requeridas:** `streamlit`, `ezdxf`, `matplotlib`

**Uso:**
1. Subir un archivo DXF.
2. Configurar velocidad de corte y pausa.
3. Descargar el G-code generado.
