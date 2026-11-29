# tex2md: qué hace, cómo, dónde falla y qué sigue

Documento vivo. Se actualiza cuando cambia el comportamiento del conversor. Para instrucciones de uso y
arquitectura de código ver `README.md`; para el historial de cambios, `CHANGELOG.md`.

Estado a 2026-11-18 · 77 reglas de preprocesado · 9 módulos Lua · 335 pruebas (22 de ellas reconvierten
artículos reales y comparan byte a byte) · 124 artículos de LaTeX, 7 de PDF y 1 de JATS en la biblioteca · además,
65 artículos de arXiv que no están en la biblioteca (2012–2025) convierten sin error y con los mismos números de
figuras y tablas que su PDF.

---

## 1. Qué hace

Convierte artículos científicos a Markdown para la biblioteca de la tesis (`MindBooksBreakdown/md`), de modo
que se puedan leer, buscar y citar con exactitud (cifras, ecuaciones, tablas y numeración como en el PDF).

| Fuente | Subcomando | Resultado |
|---|---|---|
| Fuente LaTeX de arXiv | `arxiv` | `.md` con secciones, ecuaciones (`$…$`, `\tag{N}`), tablas, leyendas de figuras y tablas, algoritmos y bibliografía, numerados como el PDF compilado |
| XML JATS (revistas abiertas, PubMed Central) | `jats` | `.md` vía pandoc, metadatos de Crossref |
| Solo PDF | `pdf` | `.md` por OCR con marker (más propenso a errores) |
| Biblioteca | `frontmatter`, `add-mn`, `check`, `index`, `audit`, `fixmath`, `fixmarker`, `doctor` | encabezados YAML con el vínculo a MarginNote, índice, comprobaciones |

Cada `.md` lleva un encabezado YAML (título, autores, año, arXiv, versión, vínculo `bookmd5`/ruta de
MarginNote, fuente de la conversión, fecha). Las figuras se reducen a su leyenda.

**Qué garantiza.** Los números de secciones, figuras, tablas y ecuaciones salen de la compilación real del
artículo, no de un conteo propio. Todo texto que viene del LaTeX se conserva, salvo lo listado en la sección 3.

**Qué no pretende.** No reproduce el diseño de página ni las imágenes. No es un motor de TeX: delega en pandoc.
No convierte documentos Word, HTML genérico ni PDF escaneados con calidad de LaTeX.

---

## 2. Cómo lo hace

### 2.1 Tubería de `arxiv`

```
id de arXiv ─► descargar e-print ─► (etiquetar ecuaciones) ─► compilar con latexmk ─► .aux / .bbl
          ─► aplanar con latexpand ─► preprocesar (77 reglas) ─► pandoc + filtros Lua ─► postprocesar ─► .md
```

0. **Archivo principal** (`build/latex.py`): el que declara el `00README.json` de arXiv (`"usage": "toplevel"`) o
   el antiguo `00README.XXX`; si no hay, entre los documentos completos (sin contar partes de `subfiles` ni
   figuras `standalone`) gana el que tiene un `.bbl` de su mismo nombre, luego el que alcanza más `.tex` por
   `\input`/`\include`/`\subfile`; el nombre `main.tex` solo desempata. Si hubo que adivinar, aviso
   `ambiguous-main-file`.
1. **Descarga** (`sources/arxiv.py`): metadatos de la API de arXiv (con 3 s como mínimo entre dos peticiones,
   también entre ejecuciones distintas, y respetando `Retry-After`) y e-print con reintentos; extracción de `tar`
   con `filter="data"` en una carpeta temporal que se renombra al terminar. Todo se guarda en
   `~/.cache/tex2md/<id>/`.
2. **Etiquetado de ecuaciones** (`preprocess/equations.py`): antes de compilar, cada ecuación numerada sin
   `\label` recibe uno propio, para que el `.aux` registre su número. Se hace una vez por compilación guardada.
3. **Compilación** (`latexmk`, una pasada tolerante a errores y con `-no-shell-escape`, porque el LaTeX es de
   terceros): produce el `.aux` (números reales de secciones,
   figuras, tablas y ecuaciones) y el `.bbl` (bibliografía).
4. **Aplanado** con `latexpand`: un solo `.tex` con `\input`/`\include` resueltos; los `\input` que deja y los
   `\subfile` (que no conoce) se expanden después, estos sin su preámbulo.
5. **Preprocesado** (`preprocess/pipeline.py`, lista ordenada de 77 reglas con nombre, cada una una función
   `texto → texto` probada por separado). Resuelve `\ref`/`\cite` a los números del PDF, normaliza entornos que
   pandoc pierde (subfloats, minipages, `\captionof`, `\captionsetup{type=…}`, tablas sin `tabular`…), expande
   macros que pandoc no entiende (`.sty` locales, `\DeclarePairedDelimiter`, macros con argumento delimitado,
   glosarios), reescribe algoritmos a líneas y limpia el preámbulo. Un grupo de reglas existe para un riesgo
   concreto de pandoc: **un comando que no conoce (porque viene de un `.sty`) se traga todos sus argumentos entre
   llaves sin avisar**. Por eso `textloss.py` desenvuelve cajas y comandos de texto (`\fbox`, `\centerline`,
   `\cellcolor`…), `symbols.py` convierte `\ding`/`\cmark` a Unicode, `comments.py` incorpora los `\input` y
   listados que latexpand deja, `environments.py` quita código de dibujo y adapta `tblr`/`multicols`/`restatable`,
   y `braces.py` cierra una llave sin cerrar que se tragaría el resto del artículo.
6. **pandoc** (`-f latex -t markdown`) con la tubería Lua `filters/tex2md.lua`: numera encabezados, figuras,
   tablas y ecuaciones con los datos del `.aux`; desenvuelve `Div`/`Span`; convierte tablas con colspan/rowspan
   en tablas de tuberías; conserva el contenido de figuras que son texto (prompts, algoritmos); y, al final
   (`displaymath.lua`), deja cada ecuación `$$` en su propio párrafo, también dentro de citas, listas y cursivas,
   y cada fórmula en línea en una sola línea y sin espacios en los extremos. Si pandoc no
   puede leer una construcción (`pandoc_recovery.py`), localiza qué la contiene y lo quita: un **entorno**
   (se sustituye por una nota visible, porque su contenido falta), una **definición** (`\newcolumntype`, una macro
   que se expande a sí misma) o una línea del **preámbulo**; lo registra como diagnóstico y reintenta (hasta 5
   veces) en lugar de abortar.
7. **Postprocesado** (`postprocess/markdown.py`): matemáticas aisladas, `\text` restaurado, MathML → TeX,
   comentarios `%` y fórmulas pegadas, restos de contadores LaTeX.
8. **Informe de calidad** (JSON en la salida y en el caché): tablas en el tex frente al md, referencias y
   citas sin resolver, y una lista de **diagnósticos tipados** (`diagnostics.py`): código estable, gravedad
   (`error` = contenido erróneo o ausente, `warning`, `info`), cantidad y ejemplos. Cubren comandos que
   KaTeX/MathJax no conocen en las ecuaciones, avisos de pandoc, `??`, citas sin resolver, restos de HTML,
   flotantes sin número, ecuaciones sin `\tag`, entornos y definiciones omitidos por la recuperación, y tres que
   buscan pérdidas silenciosas: fórmulas con `$` que no se emparejan (`unbalanced-math`, error), texto del
   LaTeX que no está en el Markdown (`lost-text`, aviso) y llaves reparadas (`unbalanced-braces`).

### 2.2 Numeración de figuras, tablas y ecuaciones
pandoc no conoce la numeración del PDF. tex2md lee del `.aux`: (a) `\newlabel` → secciones, ecuaciones y
etiquetas; (b) cada `\caption` en orden → número real de cada figura y tabla. El filtro Lua empareja cada
leyenda con su entrada por el comienzo del texto (prefijo más largo primero; subcadena si la leyenda empieza
con una macro; la etiqueta propia tiene prioridad sobre el emparejamiento difuso). El `.aux` lista los
flotantes en orden de **colocación**, no de documento, así que cada entrada se usa una sola vez y se busca
sin depender del orden. (c) La tabla de contenidos (`\@writefile{toc}`) → número de cada sección, que el filtro
asigna a cada encabezado por su título y en orden (con el desfase de nivel que fija el primer emparejamiento:
un `\part` baja todas las secciones dos niveles); sin entrada, la etiqueta del encabezado y, en último caso,
el conteo por niveles. El diagnóstico `missing-sections` compara esa tabla con los encabezados del `.md`.

### 2.3 Verificación
- `tests/unit/`: reglas, filtro Lua (con pandoc real), CLI, posproceso y 25 conversiones reales («golden»)
  que se repiten desde el caché y se comparan byte a byte.
- `tests/regress.py`: reconvierte toda la biblioteca y compara contra una línea base (`--out DIR` conserva los
  archivos reconvertidos, que es como se regenera la biblioteca sin tocarla hasta revisar el resultado).
- `audit [--level error|warning|info]`: compara cada `.md` con los números de su PDF compilado (leyendas
  ausentes o inexistentes, también las que están dentro de una lista o una cita) y muestra los diagnósticos
  tipados de su cuerpo; sale con estado 1 si hay diferencias de flotantes o diagnósticos de gravedad `error`.
- **Método de la revisión del 2026-11-17** para encontrar lo que pandoc hace sin avisar: convertir artículos que
  nadie ha mirado (65, de 2012 a 2025), pasar `audit`, y buscar tres señales: `$` sin pareja por párrafo,
  números decimales del PDF que no están en el `.md`, y palabras de la fuente que no llegan al Markdown (el
  diagnóstico `lost-text`). Cada hallazgo se convierte en una prueba mínima antes de corregirlo.
- `verify MD [PDF]` (desde el 2026-11-29): compara el texto de un `.md` con la capa de texto de su PDF, para
  `.md` de LaTeX, de JATS o de marker. Prosa palabra por palabra (palabras, guiones, cifras), texto del PDF que
  falta en el `.md`, cifras de cada tabla, fórmulas en línea y operadores (solo OCR), e inventario (`\tag`
  frente a «(N)», leyendas, títulos del índice). Las citas no cuentan: autor-año en el `.md`, números en el PDF.
  Es heurístico: `error` son cifras cambiadas, bloques de texto ausentes y números que el PDF no imprime; lo
  demás hay que leerlo contra la página. Sustituye a los prototipos de `tools/verify_pdf/`.

### 2.4 Qué NO pasa por esta tubería
Los `.md` de **PDF** (marker) y de **JATS** se generan con otros caminos y **no reciben** las mejoras de
preprocesado LaTeX. Lo que marker hace mal y se puede reparar sin volver a pasarlo está en `fixmarker`
(`sources/marker_repairs.py`): solo con el texto, números de ecuación, HTML, columnas vacías, párrafos partidos
y leyendas puestas como encabezado; con el PDF (`--pdf`), guiones de compuestos y títulos del índice. `verify`
sirve también para ellos. Lo que ninguna de las dos cosas arregla (símbolos mal leídos en las fórmulas, tablas
revueltas, texto que marker no reconoció) se corrige a mano con `verify` como guía.

---

## 3. Fallas conocidas

Ordenadas por impacto. «Frecuencia» es sobre los 124 artículos de LaTeX.

| # | Falla | Frecuencia / ejemplo | Efecto |
|---|---|---|---|
| F1 | **Si pandoc no puede leer una construcción, se omite**: un entorno (con nota visible y diagnóstico `dropped-environment`), una definición o una línea del preámbulo (`dropped-definition`); una llave sin cerrar se repara (`unbalanced-braces`). La conversión aún aborta si el error persiste tras 5 reintentos o está fuera de todo lo anterior | no ocurre en la biblioteca ni en los 65 artículos nuevos tras las correcciones (antes abortaban varios: llave sin cerrar, `\centerline{…\par…}`, `\newcolumntype` con `#1`, macros que se expanden a sí mismas, `\global\setlength`) | hueco marcado en el `.md`, o ningún `.md` |
| F2 | **Comandos sin expandir o inválidos en ecuaciones** (diagnóstico `unknown-math-macro`): macros generadas por programa (`\foreach` + `\csname`), definidas en paquetes sin fuente o con `\NewDocumentCommand` de especificación `e_`; y comandos de texto que KaTeX no admite en matemáticas | 454 usos en 14 archivos (antes 596 en ~35): `\if`/`\fi` (216, sahoo2022), `\vz`/`\vx`/`\gB`… (97, busbridge2025), `\d` (31, liu2022flow), `\filledstar` (30, sahoo2025duo), `\grad` (24, hubotter2026), `\nm` (23, zhang2026). `\textsc`, `\nicefrac` y `\includegraphics` dentro de fórmulas ya se reescriben | la ecuación no se renderiza en un visor de Markdown |
| F3 | **Ecuaciones sin `\tag`** (diagnóstico `equation-without-tag`, informativo) o con `(??)` por colisión de `\label` | 161 en 15 archivos: 119 son de `campbell2022`, que usa `autonum` (solo numera lo que se cita: no es una falla); el resto, repartido (`uno2026` 16, `shi2024md4` 8…), no se ha revisado una a una. Colisiones de `\label` en `2406.04329` y `2503.09573`. **Lo contrario está resuelto** (2026-11-29): un `\tag` que el PDF no imprime, por una etiqueta en `equation*` o por `showonlyrefs`; eran 36 en 12 archivos | falta el número de alguna ecuación |
| F4 | ~~Tablas con bloques de código dentro de las celdas quedan como HTML~~ **resuelta** el 2026-11-18: las celdas con listas, reglas o varios párrafos se aplanan a una línea, y las tablas de una columna con contenido de bloque pasan a ser sus bloques; `html-residue` queda en 0 en la biblioteca | — | — |
| F5 | **Líneas `**Figura.**`/`**Tabla.**` sin número** | 21 en 7 archivos (`pan2025demasking` 10, `hu2026elf` 5…): paneles de una figura o tablas sin `\caption` propio en el LaTeX | no es un error de conversión, pero no tienen número que citar |
| F13 | **Citas sin resolver** (`[@clave]`, diagnóstico `unresolved-citation`) | 87 en `sahoo2022backpropagat` (bibliografía en un formato que no se empareja con las claves) | la cita aparece como clave de pandoc, no como autor o número |
| F14 | **Referencias `??`** (diagnóstico `unresolved-reference`) | El 2026-11-18 se dieron por reales las 14 que había (LaTeX avisaba de la referencia indefinida y el PDF que compila tex2md también las mostraba). **Cotejadas con el PDF de arXiv el 2026-11-29, 10 no lo eran**: las 2 de `su2026opdlm` (etiqueta en un `subfigure` sin leyenda, que solo cleveref resuelve: «Section 5.3»), las 3 de `arriola2025` (una etiqueta nuestra del 2026-11-16 junto a la del autor en la compilación del caché: «(3)»), las 3 de `sahoo2025duo` (etiqueta del autor en una fila con `\nonumber`, que amsmath da a la siguiente fila numerada, donde estaba la nuestra: «(44)») y las 2 de `hendrycks2021mmlu` (se borraban las figuras `.pdf` de la copia de compilación: «Figure 6»). Corregidas las cuatro causas; el caché rehace solo las compilaciones afectadas. **Quedan 4**: `qian2026ctopd` y `zhang2025tcsm` (el PDF también imprime «??»), `mirzadeh2019takd` (el PDF deja un hueco) y **`lin2021limitations`, que sigue mal**: el PDF imprime «equation (1)»; la etiqueta está en un `align*` de `rlm.tex` y la fila que la numera en `appendix.tex`, y el etiquetador trabaja archivo por archivo (pone ahí la suya y amsmath descarta la del autor). Haría falta recorrer los archivos en el orden de `\input`, o reparar tras compilar leyendo «Multiple \label's» del log | «(??)» donde el PDF imprime «equation (1)» (`lin2021limitations`); las otras tres, igual que en el PDF |
| F6 | **Fórmulas con trucos de TeX sin equivalente** (`\if…\fi` con argumento opcional, `\foreach`) | `sahoo2022` (`\ifthenelse` ya se resuelve) | fórmula truncada o con un comando inválido |
| F7 | ~~`audit` da un falso positivo~~ **resuelta** el 2026-11-18: `pan2025demasking` (9 tablas) y `vonrutte2026scaling` (Figura 1) escriben `\caption[]{…}`, y una forma corta vacía deja el flotante fuera del `.aux`; `audit` ya cuenta esos `\caption[]` de la fuente | — | — |
| F15 | **Texto de la fuente que no llega al `.md`** (diagnóstico `lost-text`): red de seguridad, no prueba | 996 palabras en 19 archivos; casi todo es ruido (opciones de listados y de macros, cabeceras de tablas reordenadas, notas del autor dentro de macros); no se ha mirado uno por uno | posible texto perdido que habría que revisar |
| F16 | **Fuentes que no se pueden convertir**: TeX plano y LaTeX 2.09 (sin `\documentclass`), envoltorios de PDF (`\includepdf`), envíos que solo tienen PDF | 2 envoltorios de PDF entre los artículos probados | error claro; para esos hay que usar `pdf` (OCR) |
| F8 | **Dependen de herramientas externas con versiones concretas** | pandoc ≥ 3 (probado con 3.14), `latexmk`, `latexpand`; `uv` solo para `pdf` | la conversión falla si faltan; `doctor` lo avisa |
| F9 | **marker (PDF) comete errores de OCR** en ecuaciones y tablas | los 24 `.md` de PDF. En `anonymous2026dmopd`, cotejado entero con su PDF el 2026-11-28: subíndices y símbolos cambiados (`p_a` por `p_θ`, `c_i` por `c_j`), signos menos perdidos, «3.781,803» por «3,781,803», tablas de trazas revueltas, texto perdido en un salto de página | no son fiables en cifras ni en fórmulas; el PDF manda. `verify` los señala (`inline`, `operators`, `tables`, `missing`); `fixmarker` no puede corregirlos |
| F10 | ~~Compilar LaTeX de terceros sin `-no-shell-escape`~~ **resuelta**: `latexmk` se llama con `-no-shell-escape` (probado: `\write18` queda `disabled`) y las 124 conversiones siguen idénticas | — | — |
| F11 | **Sin caché de versiones del conversor en el `.md`** | `VERSION` sigue en `0.1`; el encabezado no indica con qué versión se generó | no se distingue un `.md` viejo de uno nuevo |
| F12 | **Parte de las verificaciones sigue siendo manual** | los diagnósticos ya viven en el paquete (`audit`, y desde esta revisión `unbalanced-math` y `lost-text`), y desde el 2026-11-29 `verify` (texto, cifras, tablas y `\tag` frente al PDF). ~~Los scripts de muestreo siguen fuera del repositorio~~ **resuelta** | queda manual leer los hallazgos de `verify` contra la página: no decide solo |
| F17 | ~~Los `.md` de la biblioteca no se habían regenerado con esta versión~~ **resuelta** el 2026-11-17: los 124 de LaTeX se reconvirtieron (la copia anterior se guardó fuera de la biblioteca) y `tests/regress.py` los reproduce idénticos | — | — |

**Reconversión del 2026-11-18** (detalle, causas y cómo reproducir: `HALLAZGOS_2026-11-18.md`): **corregidos**
el archivo principal mal elegido (`00README.json`), `\subfile`, el `.bbl` de `ACM-Reference-Format`, los cuatro
fallos de pandoc, los encabezados sin número o con otro número (8 artículos más, hallados con el diagnóstico
nuevo `missing-sections`), las `\ref` con una macro en la clave y la etiqueta de ecuación que se metía en
`\newcommand{\ee}{\end{equation}}` (las `??` de `kaplan2020`) y, el mismo día, todas las leyendas ausentes
de §3 (14 artículos; `audit --level error` ya no muestra diferencias de flotantes en la biblioteca). Quedan
después el `unbalanced-math` de `chen2024dforcing`, las `??` que no eran reales (`brown2020gpt3`,
`golovneva2024reverse`), los títulos de la API con `$`, el número del `\part` y las fallas de marker de §4
(`fixmarker`). De §4 quedan los encabezados de marker en documentos sin secciones numeradas (`nvidia2023h100`, un folleto), que se dejan como están.

**Reconversión del 2026-11-22** (`HALLAZGOS_2026-11-22.md`): ecuaciones `$$` dentro de párrafos, citas, listas y cursivas (no se renderizaban en MarginNote/Obsidian), tablas perdidas o en LaTeX crudo, compilaciones fallidas (paquete no instalado, archivo principal en una subcarpeta) y `\newcommandx`: **corregidos**. Quedan la Figura 2 de `heusel2017fid` (`figwindow`), los `.md` de marker sin tocar y la duda de cómo trata MarginNote el texto pegado a `$`.

**Revisión contra el PDF del 2026-11-28** (`HALLAZGOS_2026-11-28.md`): **corregidas** las siete fallas de la ruta LaTeX halladas en `su2026opdlm` (resumen duplicado, `\tag` de una ecuación sin número, «20212», nombres de `\cref`, `??` que cleveref resuelve, `~sub~`/`^sup^`, `<!-- -->`); su reconversión es idéntica al `.md` corregido a mano. Añadidos `verify` y las reparaciones nuevas de `fixmarker`. **Quedan**:

- `\autoref` (hyperref) sigue con los nombres fijos de antes («Section 3.1», «Eq. (3)»): el PDF imprime «subsection 3.1» y «Equation 3» salvo que el artículo redefina `\sectionautorefname` y compañía. No se tocó (23 artículos del caché lo usan).
- De cleveref no se leen `\crefrangemultiformat`, `\crefalias` escrito en el preámbulo para un tipo propio (el tipo del `.aux` ya trae los alias que estaban activos al etiquetar) ni otros idiomas que el inglés.
- Un `\today` en la bibliografía («Accessed: \today») sale con la fecha de la conversión: `lee2026fmlm` cambia cada día y no se puede comparar byte a byte.
- `fixmarker --pdf` solo devuelve el guion cuando el PDF lo decide (el compuesto aparece con guion lejos de un salto de línea y nunca junto). Los demás («eightbenchmark» si «eight-benchmark» solo aparece partido) los lista `verify` y se corrigen a mano.
- `fixmarker` no reconstruye tablas, no corrige símbolos de OCR ni recupera texto que marker no leyó.
- El etiquetador de ecuaciones decide qué fila se numera leyendo el LaTeX, archivo por archivo. No ve una etiqueta pendiente que cruza de un archivo a otro (`lin2021limitations`, F14) ni un `\nonumber` escondido en una macro del artículo (`\nn`); sí ve las macros que esconden un `\tag` (`\numberthis`) y los artículos que solo numeran lo citado (`autonum`, `showonlyrefs`). Cuando se equivoca, amsmath lo dice en el log («Multiple \label's: label 'X' will be lost»): hoy solo dos compilaciones del caché lo traen (`lin2021limitations`, y `zhang2025tcsm`, donde es del autor y el PDF también imprime «??»).
- La biblioteca tiene un `.md` que el código versionado no reproducía (`zhang2025tcsm`, convertido el 2026-11-24): las dos fallas que lo explicaban (`\cref{{clave}}`, leyenda propia de un `figure*` con figuras anidadas) están corregidas aquí, pero conviene saber con qué copia del código se generó.

**Límites de diseño** (no son fallas a corregir): las imágenes no se extraen; la fidelidad tipográfica
(posición de figuras, columnas) no se conserva; un `.md` de un artículo con macros muy exóticas puede requerir
una regla nueva.

---

## 4. Trabajo futuro

### Hecho en la revisión del 2026-11-17
1. **Revisión de fallas y errores lógicos** con la biblioteca y 65 artículos nuevos de arXiv. Lo encontrado se
   resume en `CHANGELOG.md`; en lo esencial: texto que pandoc perdía sin avisar (comandos desconocidos que se
   tragan sus argumentos, cajas, colores de celda, listados, comentarios `%`), fórmulas con `$` sin cerrar,
   leyendas y números de figuras y tablas que no coincidían con el PDF, y fallas de conversión completas.
2. **Tres diagnósticos nuevos que buscan pérdidas silenciosas** (`unbalanced-math`, `lost-text`,
   `unbalanced-braces`) y recuperación ampliada (definiciones, macros en bucle, líneas del preámbulo).
3. **Un error de empaquetado**: `.gitignore` ocultaba el paquete `src/tex2md/build/` y nunca se había
   versionado, de modo que un clon limpio no arrancaba. Los patrones están anclados a la raíz; **falta añadir
   esos archivos a git** (`git add src/tex2md/build/` y los módulos nuevos de `preprocess/`).
4. **Ritmo de la API de arXiv** (3 s entre peticiones, `Retry-After`, sin reintentos en errores 4xx) y errores de
   red como un mensaje de una línea.
5. 271 pruebas (antes 138); `ruff` y `mypy` sin avisos.
6. **Biblioteca regenerada** (F17): los 124 `.md` de LaTeX, con el mismo encabezado YAML (vínculos de MarginNote
   incluidos). Frente a los anteriores: `$` sin pareja 40 → 0 párrafos, números decimales del PDF ausentes
   248 → 53, archivos con diagnósticos `error` 15 → 4 (los `??` reales). `tests/regress.py --out DIR` conserva los
   archivos reconvertidos y omite `INDEX.md` y los de PDF/JATS; es el flujo descrito en el `CLAUDE.md` de la
   biblioteca.

### Hecho el 2026-11-16
1. **Diagnósticos tipados** en el informe de conversión y en `audit` (`diagnostics.py`). Hicieron visibles F2,
   F13 y F14.
2. **Recuperación cuando pandoc falla** (`pandoc_recovery.py`): entorno culpable → nota visible → reintento
   (máximo 5), con diagnóstico `dropped-environment`. Probado con pandoc real.
3. **Compilación sin shell** (`-no-shell-escape`). Reconstruidas y reconvertidas las 124 compilaciones: salida
   idéntica byte a byte.

### Siguiente, derivado de los diagnósticos
- **Revisar a mano los `lost-text`** de mayor tamaño (`hu2026elf`, `madeira2026trajectory`, `han2022ssdlm`) para
  afinar el diagnóstico (F15), y ver las ecuaciones sin `\tag` que no son de `campbell2022` (F3).
- **Investigar las 87 citas de `sahoo2022`** (F13) y añadir una lista de diagnósticos aceptados a `audit`
  (F7).

### Siguiente
4. **Contraste con el HTML de arXiv** (`arxiv.org/html/<id>` o ar5iv) como oráculo: por HTTP, sin instalar
   LaTeXML. Comparar secciones, ecuaciones y leyendas con nuestro `.md`. Útil donde `audit` no puede apoyarse
   en el `.aux` y como referencia de cómo debería verse una macro que pandoc no expande (F2, F3).
5. **Procedencia en el encabezado YAML**: versión del conversor y commit, para saber qué `.md` están
   desactualizados (F11). Subir `VERSION` y registrar un «formato de salida».
6. ~~**Verificación dentro del repositorio**~~ **hecho** el 2026-11-29: `tex2md verify` (F12). Siguiente paso
   natural: pasarlo por toda la biblioteca (`verify` por archivo, PDF de MarginNote) y guardar el resumen, y
   `\autoref` con los nombres de hyperref.
7. **Pruebas de invariantes sobre las reglas**: aplicar una regla dos veces debe dar lo mismo, y ninguna debe
   perder texto. Habría detectado la mayoría de las regresiones del desarrollo.
8. **Expansión de macros generadas por programa** (`\foreach`, `\csname`), quizá obteniendo la expansión de la
   propia compilación de TeX o del HTML de arXiv (F2). Requiere un experimento previo.

### Más adelante
9. **Archivo auxiliar estructurado** junto a cada `.md` (secciones, ecuaciones con su `\tag`, flotantes con su
   leyenda y página) para alimentar los desgloses de MarginNote sin buscar a mano en el texto.
10. **Reconvertir los `.md` de JATS y de PDF** con la versión actual (necesita el XML o DOI originales; los PDF
    cuestan ~1 min por página).
11. **Cobertura de pruebas** (`pytest-cov` en el entorno de desarrollo) y activar `check_untyped_defs` en mypy
    módulo a módulo.
12. **Tablas con código** (F4): una representación Markdown alternativa para celdas con bloques de código.

### Descartado (con motivo)
- **Reescribir sobre una representación intermedia propia**: el AST de pandoc más los filtros Lua ya cumple
  esa función; no compensa el costo.
- **Instalar LaTeXML, Tralics o GROBID**: pesados para esta biblioteca, y LaTeXML tampoco convierte todo.
- **Instalar un comando global en el equipo del autor**: allí el proyecto se usa con los envoltorios `tex2md.py`,
  `papers.py` y `doc2md.py` para mantener el sistema limpio. El `README.md` documenta la instalación (`pip`,
  `uv tool`) para quien la quiera.
- **Cambiar marker por MinerU o Docling** para los PDF: sin evidencia sólida de que compense.
