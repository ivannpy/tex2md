# verify_pdf: comparar un `.md` con su PDF

> **Desde el 2026-11-29 esto es un subcomando: `tex2md verify <md> [<pdf>]`** (`src/tex2md/verify/`, con pruebas
> en `tests/unit/test_verify.py`; ver «Comparar un `.md` con su PDF» en el `README.md` del repositorio).
> `prose.py`, `prose_numcites.py`, `norm_latex_md.py`, `reverse.py`, `tables.py`, `inline.py` y `ops.py` quedan
> aquí como referencia de dónde salió cada comprobación (`prose`, `missing`, `tables`, `inline`, `operators`;
> `inventory` es nueva). **No se portaron** `trace2.py` (reconstruye por coordenadas las tablas de trazas de un
> artículo concreto) ni `render.py` (página con los rectángulos de los bloques de MarginNote); `ejemplos/`
> sigue siendo el catálogo de lo corregido a mano. Las reparaciones automáticas de ese catálogo están en
> `tex2md fixmarker` (`src/tex2md/sources/marker_repairs.py`).

Prototipos escritos el 2026-11-28 para revisar a mano `anonymous2026dmopd.md` (marker) y
`su2026opdlm_2606.06712.md` (LaTeX). No forman parte del paquete ni tienen pruebas; fueron el punto de partida
del verificador integrado (ver `HALLAZGOS_2026-11-28.md`, §3). Todos leen la capa de texto del PDF con
pypdfium2, que en un PDF compilado con LaTeX es exacta. Ejecutar con el entorno de marker, aislado (`-I`):

```sh
PY=~/developer/tex2md/marker/.venv/bin/python
$PY -I prose.py   <md> <pdf>   # md -> PDF, palabra por palabra (párrafos sin matemáticas): sustituciones, guiones perdidos
$PY -I reverse.py <md> <pdf>   # PDF -> md: líneas del PDF cuyos 4-gramas no están en el .md (texto perdido)
$PY -I tables.py  <md> <pdf>   # cada tabla del .md contra los números de su página del PDF
$PY -I inline.py  <md> <pdf>   # letras y dígitos de las fórmulas en línea contra el PDF (detecta c_i/c_j, p_a/p_θ)
$PY -I ops.py     <md> <pdf>   # cuenta − + = < > ≤ ≥ × por línea (detecta signos menos perdidos; con ruido)
$PY -I trace2.py  <pdf> <página> <salida.md>   # reconstruye una tabla por coordenadas (tablas de trazas)
$PY -I render.py  <pdf> <source.json> <salida.png> '{"9":["b_9_1"]}'   # página con rectángulos de bloques
```

- `prose.py` quita las líneas que son solo números (márgenes con número de línea de ICLR) y la cabecera
  «Under review…». Los guiones de fin de línea llegan como `\x02`; se decide si eran guion real buscando la
  forma con guion o sin él en el resto del documento.
- Para `.md` de LaTeX: `norm_latex_md.py <md> <salida>` junta los bloques `$$…$$` de varias líneas y quita las
  citas autor-año antes de comparar (deja `<salida>.map` con los números de línea originales), y
  `prose_numcites.py` es `prose.py` quitando además las citas numéricas `[n]` del PDF.
  **Las citas del `.md` se quedan en autor-año aunque el PDF use números** (decisión del usuario): la
  diferencia de formato de citas no es un error.
- Las ecuaciones en bloque se revisaron recortando cada una del PDF (se localiza la etiqueta `(N)` con
  `textpage.search` a la derecha, x > 470) y comparando la imagen con el LaTeX del `.md`.
- `ejemplos/` tiene los scripts que aplicaron las correcciones a mano (reemplazos con comprobación de que el
  texto original aparece exactamente una vez). Sirven como catálogo de los errores encontrados.
