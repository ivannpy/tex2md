# Hallazgos de la revisión de dos `.md` contra su PDF (2026-11-28)

Contexto: el usuario pidió revisar contra el PDF de MarginNote dos artículos de la biblioteca
(`~/Documents/MindBooksBreakdown/md/`):

- `anonymous2026dmopd.md`: DM-OPD, PDF de OpenReview sin fuente LaTeX, convertido con **marker** (ruta `pdf`).
- `su2026opdlm_2606.06712.md`: OPDLM, **LaTeX de arXiv** v1 (ruta `arxiv`).

Los dos `.md` ya se corrigieron a mano en la biblioteca. Las copias previas están en
`~/Documents/MindBooksBreakdown_md_backup_2026-11-28_dmopd/` y `…_opdlm/`. Los scripts de verificación y los
que aplicaron las correcciones están en `tools/verify_pdf/` (ver su `README.md`). Este documento lista las
fallas **del conversor** detrás de esos errores, para corregirlas aquí y no a mano archivo por archivo.

## 0. Decisión del usuario: las citas van en autor-año

**Las citas de los `.md` se escriben en formato autor-año («(Nie et al., 2025)», «Zhou et al. (2026)»), y la
bibliografía con etiquetas «Autor et al. (Año). …», aunque el PDF las numere («[32]»).** Es una decisión
explícita del usuario (2026-11-28) y prevalece sobre cualquier nota anterior que hable de «citas en el formato
del PDF». No convertir citas a números. Al comparar un `.md` con su PDF, la diferencia de formato de citas no
cuenta como error (`tools/verify_pdf/norm_latex_md.py` las filtra).

Sí es un error una etiqueta autor-año mal desambiguada (ver §1.3).

## 1. Ruta LaTeX (`arxiv`): fallas encontradas en `su2026opdlm`

El texto, las cifras, las tablas y las ecuaciones (1)–(7) coincidían con el PDF. Las fallas son de estructura
y de referencias:

| # | Síntoma en el `.md` | Qué dice el PDF | Causa probable / dónde mirar | Alcance en la biblioteca |
|---|---|---|---|---|
| 1 | **Resumen duplicado**: `## Abstract` con el texto de los metadatos de arXiv («15x to 7,000x») y después `**Abstract:**` con el del cuerpo («**15$\times$**») | un solo resumen | `convert.py:348` añade el de los metadatos si `## Abstract` no está en los primeros 3000 caracteres; aquí el resumen del cuerpo salió como `**Abstract:**` (entorno propio de la plantilla) | por medir: buscar `.md` donde el párrafo de metadatos se repita en el cuerpo con otro rótulo («**Abstract:**», «**Abstract.**», «Abstract—») |
| 2 | **`\tag{4.2}` en una ecuación sin número** (`equation*` del objetivo OPDLM en §4.2) | sin número | el `\label` dentro de `equation*` toma el número de sección en el `.aux`, y `filters/lib/equations.lua` lo convierte en `\tag` | 15 `.md` con `\tag{N.N}`: `allenzhu2023`, `chen2024dforcing`, `dempster1977em`, `davis2026scfm`, `efron2011tweedie`, `gafni2022makeascene`, `jazbec2025policies`, `jin2026multiblock`, `kaplan2020`, `madeira2026trajectory`, `nichol2021glide`, `ou2024radd`, `owen2013mc_varianza`, `ren2024stochastic`, `sahoo2026foundations`. Revisar uno por uno: algunos artículos numeran por sección de verdad (y `dempster1977em`, `efron2011tweedie`, `owen2013mc_varianza` y `sahoo2026foundations` no son de LaTeX) |
| 3 | **«(Austin et al., 20212)»** y en la bibliografía «Austin et al. (20212). … arXiv:2108.07732, 20212.» | dos obras de Austin et al. de 2021 | desambiguación de la etiqueta del `.bbl` (`\natexlab{…}`) mal leída en `preprocess/citations.py`; el año del cuerpo de la entrada también quedó «20212» | lo correcto, y lo que ya hace el resto de la biblioteca (p. ej. `allenzhu2023`: «2023a», «2023b»), es «2021a» (D3PM) y «2021b» (MBPP), en el orden de la bibliografía. El otro `.md` que aparece al buscar «año+dígito» (`lambert2025reinforcemen`) es un falso positivo: es un DOI |
| 4 | **Nombres de las referencias cruzadas**: «Appendix B.1» (4 casos) y «Figure 2» (5 casos) | «Section B.1», «Fig. 2» | `preprocess/references.py` formatea `\cref` con nombres por defecto; el documento configura cleveref (`\crefname`/`\Crefname`, o el nombre del apéndice) | probablemente muchos `.md` con cleveref configurado; los nombres deberían leerse del preámbulo (o del `.aux`) |
| 5 | **`??`** en «?? reports this trade-off» y «?? shows that at a fixed threshold» (§5.4) | «Section 5.3 reports…», «Section 5.3 shows…» (el artículo apunta mal; quería la Figura 3) | nuestra compilación deja sin resolver dos referencias que el PDF de arXiv sí resuelve | el `CLAUDE.md` de la biblioteca dice que los 12 `??` de 6 archivos (`arriola2025`, `hendrycks2021mmlu`, `lin2021limitations`, `mirzadeh2019takd`, `sahoo2025duo`, `su2026opdlm`) son «reales»; en `su2026opdlm` no lo eran. Revisar los otros 5 contra su PDF |
| 6 | **Subíndices de pandoc**: `OPDLM~off~` | OPDLM con subíndice «off» | `PANDOC_FORMAT` (`convert.py:58`) deja activa la extensión `subscript`; en Markdown común `~x~` se ve tachado o literal | 6 `.md`: `ainslie2023gqa`, `hoffmann2022`, `jain2026abd`, `koh2024conditional`, `patel2025ilm`, `patel2026ctmcilm`. A mano se usó `OPDLM$_{\text{off}}$`; también cabe un filtro Lua para `Subscript`/`Superscript` |
| 7 | **`<!-- -->`** entre elementos: `$\sim$<!-- -->2`, `$\pm$<!-- -->3.7` | `∼2`, `±3.7` | separador que pandoc mete para que el `$` de cierre no vaya pegado a un dígito (regla de `tex_math_dollars`) | 2155 apariciones en 134 `.md`. Decidir la salida (p. ej. `$\sim 2$` o `$\sim$2`) comprobando cómo lo muestran MarginNote y Obsidian |

## 2. Ruta PDF (`pdf`, marker): fallas encontradas en `anonymous2026dmopd`

El texto corrido de marker es casi exacto y las cifras de las tablas numéricas coinciden con el PDF. Lo que
falló, ya corregido a mano en ese `.md` (catálogo completo en `tools/verify_pdf/ejemplos/fix_anonymous2026dmopd.py`):

- **Compuestos que pierden el guion al partirse la línea**: «onpolicy», «trainingtime», «perblock»,
  «matcheddecoder», «eightbenchmark», «non-thinkingtrained», «alreadysettled», «tokenlevel»,
  «confidencethreshold», «positionwise». En la capa de texto del PDF el guion de fin de línea llega como
  `\x02`; se distingue un guion real si la forma con guion aparece en otra parte del documento
  (`prose.py` lo hace). Candidato para `fixmarker` cuando el PDF esté disponible.
- **Rayas y signos menos como guion**: «quality-speed» (–), «C-F» (−), «[-20,20]», «-2.831».
- **Dígitos**: «3.781,803» y «3.769,856» (punto por coma de miles), «1.000000000» (un cero de más, dos veces).
- **Matemáticas (OCR)**: (6) `p_a` por `p_θ`; (8) `j > i` por `j ≥ i`; (12) `c_i, d_i` por `c_j, d_j`;
  (26) falta el subíndice del sumatorio; (51) `\sum_i` por `\sum_j`; en línea `R_b = \sum_i d_i` por `\sum_j d_j`;
  signos menos perdidos (Proposición 3 (ii); Algoritmo 1, pasos 3, 4 y 8); `x_{≤i}` por `x_{<i}`;
  `Replay_ϱ` por `Replay_θ`. Solo el recorte en imagen o el conteo de operadores (`ops.py`) los encuentra.
- **Números de ecuación**: «(N)» en una línea aparte después de `$$` (debería ser `\tag{N}`), «(22)» y «(24)»
  dentro de la fórmula, «$$(21)$$» como ecuación propia; la (1) partida en tres pedazos; la tabla de la (14)
  perdida (`\begin{array}{c|ccc…` truncado).
- **Contenido de figuras volcado como texto**: la Figura 3 como bloque de código ```` ```\begin{split}…``` ````
  (duplicado y roto) y la Figura 8 como `\begin{tabular}{lll…`.
- **Basura de OCR**: «Tagonar entries», una coma sola en un párrafo.
- **Párrafos partidos** por una tabla, una figura o un salto de página (14 casos), y **texto perdido** en un
  salto de página (el final de la introducción del apéndice H, p. 41; «zero.» al final de la leyenda de la Tabla 27).
- **Encabezados**: en mayúsculas porque el PDF usa versalitas (el índice del PDF, `PdfDocument.get_toc()`, tiene
  los títulos reales); niveles mal (`####` en los apéndices B, H, I y en las declaraciones); «# Anonymous authors» como H1.
- **HTML**: `<code>`, `<sup>`, `<think>` sin escapar (no se ve al renderizar), «VU+C30D>» por «<U+C30D>».
- **Tablas**: las de trazas (3, 4 y 5) revueltas; se reconstruyeron desde las coordenadas del PDF
  (`trace2.py`, incluidas las marcas de espacio visible ␣, que son trazos vectoriales y no texto). Encabezados
  rotos en las Tablas 9 (texto plano), 11, 12, 13, 14, 17 y 18, y columnas vacías al final.

## 3. Qué hacer (orden sugerido)

1. Corregir en el conversor §1.1–§1.7, con prueba unitaria y caso golden donde aplique (`su2026opdlm` está en
   el caché de arXiv). `make check` y `make regress` deben pasar; actualizar `CHANGELOG.md` y `ROADMAP.md`.
2. Para §2: lo que se pueda reparar sin volver a pasar marker, en `fixmarker` (guiones de compuestos con el
   PDF, «(N)» → `\tag{N}`, encabezados desde el índice del PDF, HTML, columnas vacías, párrafos partidos).
3. Convertir `tools/verify_pdf/` en un subcomando (p. ej. `verify <md> <pdf>`) o en una extensión de `audit`
   que funcione también con los `.md` de marker: texto en los dos sentidos, cifras, tablas, conteo de
   operadores e inventario de ecuaciones, figuras y tablas.
4. Medir el alcance en la biblioteca y reconvertir.

Reglas para tocar la biblioteca (`~/Documents/MindBooksBreakdown/md/`, sin git):

- **No sobrescribir nada sin copia previa y sin la confirmación del usuario.** Reconvertir a `/tmp` con
  `tests/regress.py`, revisar con `audit` y con los scripts de `tools/verify_pdf/`, mostrar qué cambia y
  preguntar antes de copiar (flujo del `CLAUDE.md` de la biblioteca).
- `anonymous2026dmopd.md` está corregido a mano: **no volver a pasarlo por marker**. `fixmarker` debe dejarlo
  igual (idempotente). `su2026opdlm_2606.06712.md` también: una reconversión solo puede reemplazarlo si
  reproduce todas sus correcciones (comparar con el actual).
- Mantener las citas en autor-año (§0) y los títulos corregidos a mano que lista el `CLAUDE.md` de la biblioteca.

## 4. Estado (2026-11-29)

Hecho en la rama `fix/hallazgos-2026-11-28` (detalle en `CHANGELOG.md`, entrada del 2026-11-29). `make check`
(391 pruebas) y `make regress` (25 golden) pasan. **La biblioteca no se ha tocado.**

### §1, ruta LaTeX: las siete, corregidas

La reconversión de `su2026opdlm` es idéntica al `.md` corregido a mano (solo cambia la fecha `converted:`); es
un golden nuevo. Medido reconvirtiendo los 365 `.md` de LaTeX de la biblioteca con el código anterior y con el
nuevo (208 cambian):

| # | Corrección | Alcance real |
|---|---|---|
| 1 | Un solo resumen: el rótulo del artículo pasa a ser `## Abstract` (`single_abstract`) | 7 `.md`: `su2026opdlm`, `chen2025coda`, `franca2026hacking`, `mercury2025`, `rajbhandari2020zero`, `reda2026twotower` (rótulo redundante) y `yu2026groundanything` (`# Abstract` vacío) |
| 2 | Sin `\tag` cuando la etiqueta no numera la ecuación (tipo de cleveref, ancla de hyperref, `showonlyrefs`) | 36 en 12 `.md`, todas comprobadas contra el PDF compilado: `kim2025flexmdm` 24 (`showonlyrefs`), `benton2022` 2, y una en `busbridge2025distillation`, `christopher2024specdiff`, `gafni2022makeascene`, `hong2026oemdm`, `hong2026udmtime`, `jin2025forecasting`, `liu2025tidar`, `nichol2021glide`, `su2026opdlm`, `tae2025tess2`. De la lista de §1.2, los demás numeran por sección de verdad y conservan sus `\tag` |
| 3 | `\natexlab{2}` → «2021a» / «2021b» | solo `su2026opdlm` |
| 4 | Nombres de `\cref` según la configuración de cleveref del artículo (`preprocess/cleveref.py`) | 2 650 referencias en 100 `.md`. Verificado contra los PDF: «Tab. 1» (`zeng2025diffusionvl`), «§A» y «equation (3)» (`wu2023ardiffusion`), «§§A and B» y «Equation 2» (`zheng2023reparameteri`) |
| 5 | `\cref` a una etiqueta que solo cleveref resuelve | las 2 de `su2026opdlm`. Las otras 12 (`arriola2025` 3, `hendrycks2021mmlu` 2, `lin2021limitations` 1, `mirzadeh2019takd` 1, `sahoo2025duo` 3… ) siguen: LaTeX avisa de la referencia indefinida y el PDF que compila tex2md también imprime `??` (o el hueco). **Falta cotejarlas con el PDF de MarginNote** |
| 6 | `\textsubscript`/`\textsuperscript` → fórmula en línea (filtro Lua) | 2 164 en 31 `.md` (los 6 de `~x~` y 27 de `^x^`) |
| 7 | `$…$<!-- -->2` → `$…$2`, como en la corrección a mano | 2 127 en 131 `.md` |

La reconversión completa destapó tres fallas más, corregidas: `\cref{{clave}}` con llaves dobles (`??`), la
leyenda propia de un `figure*` con figuras anidadas (Figura 4 de `zhang2025tcsm`) y un `\bfseries` de
`\crefdefaultlabelformat` que se escapaba al párrafo (`su2021roformer`).

### §2, `fixmarker`

Reparaciones nuevas (`sources/marker_repairs.py`), todas idempotentes: «(N)» → `\tag{N}` (148 en los 24 `.md`
de marker), HTML de la prosa y pseudoetiquetas (78), columnas vacías (12 tablas), párrafos partidos (156) y
leyendas puestas como encabezado. Con `--pdf`: guiones de compuestos que el PDF decide y títulos del índice para
los encabezados en mayúsculas. Sobre la versión previa de `anonymous2026dmopd.md` reproduce sola las líneas que
ya no difieren de la corregida a mano (de 865 líneas distintas quedan 544: las tablas reconstruidas y los
símbolos de OCR no se pueden automatizar).

**Sobre `anonymous2026dmopd.md` corregido a mano**, `fixmarker` (sin PDF) propone exactamente 2 cambios y no
toca nada más: une dos párrafos que la revisión a mano no vio partidos («…$c_{bti}$ vanishes» / «while $a_{bt}$
increases linearly…», y «…the wide gap across all three» / «iteration budgets on AIME24 at 8K.»). Con `--pdf`
no se ha podido probar: falta permiso para leer el PDF de MarginNote.

### §3, verificador

`tex2md verify <md> [<pdf>]` (`src/tex2md/verify/`): `prose`, `missing`, `tables`, `inline`, `operators`,
`inventory`. Probado con los 365 `.md` de LaTeX contra el PDF compilado en el caché (55 s, sin fallos) y con
`anonymous2026pathkl` (marker) contra su PDF de `pdf/`. No se portaron `trace2.py` ni `render.py`.

### Pendiente

1. **Permiso para leer los PDF de MarginNote**, para: `verify` de `su2026opdlm` y `anonymous2026dmopd` contra
   su PDF real, `fixmarker --pdf` sobre una copia de `anonymous2026dmopd.md` (debe dejarlo igual salvo los dos
   párrafos), y las 12 `??`.
2. **Copiar a la biblioteca** (tras copia previa y confirmación): los 208 `.md` de LaTeX de
   `/tmp/tex2md_md_nuevo_2026-11-29` cuyo cuerpo cambia (`su2026opdlm` ya es igual y no hace falta copiarlo; en
   `lee2026fmlm`, además de los nombres de `\cref`, cambia la fecha de un `\today` de la bibliografía). Los de marker
   (`/tmp/tex2md_marker_fix_2026-11-29`, solo reparaciones de texto) son opcionales, y `anonymous2026dmopd.md`
   no se copia salvo que se quieran sus dos párrafos unidos. Qué cambia: `/tmp/tex2md_cambios_2026-11-29.txt`.
3. Lo que `verify` encuentra y no es de este trabajo: teoremas numerados 1, 2, 3 donde el PDF dice 4.1, 4.2
   (`feng2025theory`: pandoc numera los entornos de teorema por su cuenta), `\tag` repetidos
   (`wang2025trado`), y la lista de `ROADMAP.md` §3 («Revisión contra el PDF del 2026-11-28»): `\autoref`,
   `\today` en la bibliografía, y de dónde salió el `zhang2025tcsm` del 2026-11-24.
