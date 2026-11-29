# Hallazgos al convertir 67 artículos nuevos de la biblioteca (2026-11-29)

**Para Fable. No urgen** (palabras del usuario: «otro día yo lo haré, no urgen esas correcciones»). Nada de esto se
corrigió en el código; los `.md` tampoco se corrigieron a mano, salvo dos campos del encabezado (§5 y §6).

## Contexto

- **Qué se convirtió.** El 29-nov el usuario pidió bajar a la biblioteca (`~/Documents/MindBooksBreakdown/`) todos
  los trabajos que citaban `comparacion.md` y `referencias_a2d.md` de la tesis y que no tenían `.md`. Fueron
  67 ID de arXiv, más CPDD de bioRxiv.
- **Con qué versión.** La rama `fix/hallazgos-2026-11-28` (`3239b91`), desde su worktree. Ese árbol es el mismo
  de `main` después del PR #2 (`a43a711`).
- **Resultado.**
  - 64 `.md` salieron desde LaTeX: 63 de los 67, más DSL desde 2602.16169 (§4).
  - CPDD salió desde su XML JATS (§5).
  - Tres fallaron en pandoc (§1) y se convirtieron desde el PDF con marker.
- **Cómo se revisó.** Cada `.md` se comparó con el PDF de arXiv de la misma versión con
  `verify --level error`, y la carpeta entera con `audit --level error`.
- **Dónde reproducir.**
  - Fuentes: `~/.cache/tex2md/<id>vN/`. En las tres fallas, el archivo que recibe pandoc está en
    `~/.cache/tex2md/<id>vN/pandoc/_tex2md_flat.tex`.
  - PDF: `~/Documents/MindBooksBreakdown/pdf/`; la correspondencia de nombres, con tamaño y SHA-256, está en
    `pdf/descargas_2026-11-29.tsv`.
  - `.md`: `~/Documents/MindBooksBreakdown/md/<apellido><año><palabra>_<id>.md`.
  - Registro de la tanda: `~/Documents/tesis_mcic/BITACORA.md` §21.

## 1. Conversiones que fallan en pandoc

En las tres, `pandoc_recovery.py` no actúa, porque el error no está en un entorno que se pueda quitar. El informe
JSON trae `ok: false` y el mensaje de pandoc recortado: en CD4LM se pierde la primera línea, la que dice qué esperaba
pandoc. Conviene guardar el mensaje completo en el informe.

| # | Artículo | Error de pandoc | Causa en la fuente | Idea de arreglo |
|---|---|---|---|---|
| 1.1 | CD4LM, 2601.02236v2 | `unexpected ()` (línea 1350, columna 140 del archivo aplanado), en el primer uso de `\diffsent{…}` | `main.tex:53`: `\DeclareRobustCommand{\diffsent}[1]{\ifshowdiff \begingroup\color{black}#1\edef\diffsentrestore{\endgroup\spacefactor=\the\spacefactor\relax}\diffsentrestore \else #1\fi}` (un interruptor `\newif` con `\begingroup` y `\edef`) | Resolver los `\ifX` de `\newif` con su valor (`\Xtrue`/`\Xfalse` del preámbulo). Si no se puede, reducir a `#1` las macros de un argumento cuyo cuerpo devuelve `#1` en las dos ramas. Es de la familia `\if…\fi` de `ROADMAP.md` §3 |
| 1.2 | *On the SPOT*, 2610.22543v2 | `Loop encountered in expanding macro endcsname` | Tabla de datos con `\csname` (líneas 537–544 del aplanado): `\newcommand{\THRN}[1]{\csname THRN@#1\endcsname}` y muchas `\expandafter\def\csname THRN@main_sdar8b_both\endcsname{$n{=}350$ per task …}`; igual con `\SEEDN` | Regla de preprocesado: juntar las `\expandafter\def\csname P@clave\endcsname{valor}` en un diccionario y sustituir `\THRN{clave}` por su valor cuando la macro es exactamente `\csname P@#1\endcsname` |
| 1.3 | RES, 2611.29066v1 | `unexpected }`, `expecting \end{figure}` (línea 1090 del aplanado: `\end{tikzpicture}}`) | Macros cuyo cuerpo es un `tikzpicture` (`\newcommand{\keyencoded}{\begin{tikzpicture}…\end{tikzpicture}}`, `\keyaccepted`…; también `\maskbrackets` con `scope`), usadas dentro de figuras | Antes de pandoc, vaciar las definiciones cuyo cuerpo tiene `tikzpicture`, `scope` o `\draw`. Igual se pierden: las figuras se reducen a su leyenda |

Se convirtieron con `doc2md.py pdf --mode balanced` (marker 1.10.2, OCR de todas las páginas), uno a la vez. RES
(20 páginas) tardó 602 s y CD4LM (33 páginas), 1151 s. *On the SPOT* (44 páginas) se cayó a los 1018 s con un error
de la GPU de la Mac, cuando el reconocimiento de texto iba en 11 % (77 de 671, a 11 s cada uno). Sigue sin `.md`; ver §6. Cuando tex2md lea su LaTeX, conviene reconvertirlos y reemplazar esos `.md`, que llevan
`source: "PDF, marker (balanced)"`.

## 2. Pérdidas silenciosas: el informe dice `ok: true`

### 2.1 Tablas guardadas en una caja (`\sbox` … `\usebox`): se pierde la tabla

| Artículo | Construcción | Qué falta en el `.md` |
|---|---|---|
| «A Ticket from Marginals to Joints», 2609.06324v6 (`yao2026ticket`) | `preamble.tex:65–70`: `\newsavebox{\fitwidthbox}`, `\newcommand{\fitwidth}[1]{\sbox{\fitwidthbox}{#1}\ifdim\wd\fitwidthbox>\linewidth \resizebox{\linewidth}{!}{\usebox{\fitwidthbox}}…}`, y cada tabla es `\fitwidth{\begin{tabular}…}` | 11 de las 14 tablas: 1–4 y S1–S7, con leyendas y valores. El informe da `tables_in_tex: 14`, `tables_out: 3`, `ok: true` y un `lost-text` de 654 |
| DForkTree, 2611.12356v2 (`zheng2026dforktree`) | `main.tex:52–59`: `\newcommand{\fittab}[2]{\sbox{\apbox}{#2}\setlength{\apwd}{\wd\apbox}\ifdim\apwd<0.55\textwidth…\fi \begin{minipage}{\apwd}\caption{#1}\centering\usebox{\apbox}\end{minipage}}` | Las cinco tablas que usan `\fittab`: 6, 9, 10, 12 y 13 |
| LED de Levenshtein, 2611.23750v1 (`wang2026levenshtein`) | `tabs/block.tex`: `\newsavebox{\blocktablebox}`, `\sbox{\blocktablebox}{\begin{tabular}…}` y, dentro del `table`, `\caption{…}\label{tab:block}\usebox{\blocktablebox}` | El `tabular` de la Tabla 2. Además, su leyenda sale como **«Tabla 10»**, aunque `labels.json` dice `tab:block → 2` |

**Idea.** Una regla que sustituya `\usebox{\X}` por lo guardado con `\sbox{\X}{…}` o `\savebox{\X}{…}`, dentro del
cuerpo de la macro o del documento, y que quite `\setlength{…}{\wd\X}` y los `\ifdim…\fi` que solo miden la caja.
`\fitbox` (`wang2026ludi`, 22-nov) ya se trata como `\resizebox`, y se puede generalizar.

**Detección.**
- Que el informe no diga `ok: true` cuando `tables_out` queda muy por debajo de `tables_in_tex`: un diagnóstico
  `warning`, por ejemplo `lost-floats`.
- `audit` detecta el caso de «Ticket», pero no los de DForkTree ni Levenshtein. `verify`, que compara contra el PDF,
  sí los detecta.

### 2.2 Tabla y figura en el mismo flotante: DFlow, 2609.06498v1 (`zhang2026dflow`)

`table/ablation.tex:197–240`: un `figure*` con dos `minipage`:
- la izquierda tiene `\captionof{table}{Ablation of verifier information relay.}` y un `tabular`;
- la derecha tiene `\includegraphics` y `\captionof{figure}{Runtime overhead.}`.

El `.md` tiene «**Figura 3.** Runtime overhead.», pero no la Tabla 3, ni su leyenda ni sus valores (DFlash 3.56;
DFlash + Self-Conditioning 3.67; DFlow 3.66 y 3.93). Parece que la leyenda de tabla dentro de un `figure` se
descarta.

### 2.3 `\captionsetup{type=…}` dentro de un `minipage`: ORL, 2610.20687v1 (`yu2026orl`)

`sections/experiment.tex` pone un `minipage` de texto al lado de otro que empieza con `\captionsetup{type=table}` y
sigue con `\caption{AEC versus a naive entropy loss on QwenDLM…}` y su tabla.
- La tabla sale como «**Tabla.**», sin número; en el PDF es la Tabla 4.
- Lo mismo pasa con `\captionsetup{type=figure}`, `\includegraphics` y `\caption{Dynamics of on-policy residual
  learning…}`: falta la Figura 9.

**Idea.** Tratar `\captionsetup{type=X}` seguido de `\caption` en el mismo grupo como `\captionof{X}`.

## 3. Numeración distinta de la del PDF

### 3.1 Teoremas numerados 1, 2, 3 donde el PDF numera por sección

El `.md` dice «**Theorem 1**» y el PDF «Theorem 3.1». El `.aux` tiene el número bueno. Por ejemplo, en DiDi-Instruct
`labels.json` da `theorem:score-function → 3.1`. Ese artículo declara `\newtheorem{definition}{Definition}[section]` y
`\newtheorem{theorem}[definition]{Theorem}`: el contador es compartido y se reinicia en cada sección.

Aparece en 8 artículos (en `verify`, errores `number` del tipo `md=[1] pdf=[3.1]`):
- DiDi-Instruct, 2509.25035v3;
- T3D, 2602.12262v4;
- GDSD, 2605.29398v1;
- PRESTO, 2607.22634v1;
- LibraSpec, 2608.08721v1;
- LED, 2610.23122v1;
- DForkTree, 2611.12356v2;
- DSL, 2602.16169v3.

**Idea.** Si el teorema tiene `\label`, tomar el número del `.aux`. Si no, emular `[section]` y los contadores
compartidos (`[definition]`).

### 3.2 `\tag` que el PDF no muestra, o repetido

- **FeF-DLLM, 2605.14305v1.** Un `equation*` con `\label{eq:autoregressive-factorization}` sale con `\tag{3.1}`: el
  `.aux` le da el número de la sección. Es el mismo caso de `HALLAZGOS_2026-11-28.md` §1.2, que se corrigió el 29-nov
  en 36 ecuaciones, pero este se escapa: `labels.json` lo da como `type: equation`, `num: 3.1`.
- **DiCALM, 2611.33919v1** (`acl_latex.tex`).
  - La fuente es `\begin{subequations}\label{eq:short-conv-gate}\begin{align}…`.
  - El `.md` pone un solo `$$\tag{1}` antes del `\begin{align}`, fuera del entorno; el PDF numera las filas
    (1a), (1b)…
  - Lo mismo pasa con (2) y (3).
  - **Idea.** En `subequations`, una etiqueta por fila con la letra que da el `.aux`, y nunca un `\tag` fuera del
    `align`.
- **GDSD, 2605.29398v1.**
  - La misma ecuación aparece dos veces con `\tag{24}`: en el texto principal (línea 201 del `.md`) y en el
    apéndice C.2 (línea 552).
  - `verify` lo marca como `equation-repeated`.
  - Falta ver cómo numera el PDF la copia del apéndice y si viene de una macro o de un bloque repetido con el mismo
    `\label`.

### 3.3 Leyenda con un número equivocado

Levenshtein: la Tabla 2 sale como «Tabla 10» (ver §2.1). Quizás el número se asigna después de perder el `tabular`.

## 4. arXiv: la última versión no tiene fuente (DSL, 2605.12836)

- **El caso.** La API dice que la última versión es la v2, pero `https://arxiv.org/src/2605.12836v2` y
  `/pdf/2605.12836v2` dan 404. El comentario de esa versión dice: «This work was intended as a replacement of
  arXiv:2602.16169 and any subsequent updates will appear there».
- **Qué hace tex2md.** Solo imprime `network error: HTTP 404 from https://arxiv.org/src/2605.12836v2` y sale sin
  informe JSON.
- **Idea.** Ante un 404 de la última versión:
  - decir que esa versión no tiene archivos (retirada o reemplazada);
  - mostrar el `arxiv:comment`, que habría que guardar en el caché de metadatos, porque hoy no se guarda;
  - sugerir la versión anterior o el ID que nombra el comentario.
- **Qué se hizo.** Se convirtió 2602.16169v3.

## 5. Ruta JATS con XML de bioRxiv: CPDD (doi 10.64898/2026.11.07.765118, `ding2026cpdd.md`)

El XML se bajó de la dirección `jatsxml` de la API de bioRxiv. El primer intento dio 429 (error 1015 de Cloudflare)
y el segundo, minutos después, funcionó.
- **Ecuaciones.** Las 11 en bloque son imágenes en el XML: `<disp-formula id="eqn1"><graphic
  xlink:href="765118v1_eqn1.gif"/></disp-formula>`. El `.md` las pierde sin aviso: por ejemplo, «the corrupted input
  is» y no sigue nada. **Idea:** dejar una nota visible («[Ecuación (N): en el XML solo es una imagen; ver el PDF]»)
  o tomar esas ecuaciones de la ruta PDF.
- **Citas.** Las 25 `<ref>` usan el elemento `<citation>` de HighWire, no `element-citation` ni `mixed-citation`.
  Las 25 tienen `<year>`, pero el `.md` cita «(n.d.-n)»: no se lee el año.
- **HTML residual.** Las referencias cruzadas (`<xref>`, 80) salen como HTML: `<a href="#fig1" id="xref-fig-1-1"
  data-ref-type="fig">Fig. 1</a>`. Los identificadores del `table-wrap` aparecen como texto antes de la Tabla 1
  («biorxiv;2026.11.07.765118v1/TBL1», «T1», «tbl1»).
- **Encabezado.** Con un XML local, `source:` lleva el nombre del archivo (`JATS XML (cpdd.source.xml), pandoc`). En
  la biblioteca se cambió a mano por la dirección de bioRxiv. **Idea:** una opción `--source-url`, o poner el DOI.

## 6. Ruta PDF (marker) con artículos de arXiv

- **Encabezado.** `doc2md.py pdf` no tiene `--arxiv`. El encabezado queda sin `arxiv:` ni `arxiv_version:`, y la nota
  de la portada dice «Sin DOI.».
  - A los tres `.md` de marker (RES, CD4LM, *On the SPOT*) se les agregaron a mano `arxiv:` y `arxiv_version:`,
    antes de `source:`.
  - **Idea:** `--arxiv <id>vN`, que tome los metadatos del caché de la API y ponga el enlace de arXiv en la nota.
- **`fixmarker`.** `fixmarker --pdf --dry-run` sobre RES y CD4LM no cambia nada: la ruta PDF ya aplica esas reparaciones.
- **marker en la GPU de la Mac (MPS) puede caerse a la mitad.** En *On the SPOT* (2610.22543v2) dio
  `torch.AcceleratorError: MPS command buffer execution failed: Discarded (victim of GPU error/recovery)
  (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)`, dentro de `surya/foundation/cache/dynamic_ops.py`.
  Fue después de 1018 s, con el usuario usando la Mac al mismo tiempo. `doc2md.py pdf` solo devuelve el error: no
  reintenta ni guarda lo avanzado. **Idea:** reintentar una vez, o convertir por tramos de páginas para no perder todo.

## 7. `verify`: falsos positivos de esta tanda

- **Citas numeradas en el PDF.** Hay 36 errores `number` del tipo `md=[2025]  pdf=[51]`, sobre todo en LEDFlow
  (2609.25131v2), además de LibraSpec y Radiology. Son el año autor-año del `.md` frente al número «[n]» del PDF.
  Según `HALLAZGOS_2026-11-28.md` §0, las citas no deberían contar.
- **Leyendas «**Table 1** |».** Es la salida de marker cuando el artículo escribe «Table 1 |» (RES). El inventario no
  las reconoce y da `table-not-in-md` y `figure-not-in-md` de tablas que sí están.
- **`lost-text` en nivel `error`.**
  - PDF a dos columnas: Multi-Future Drafting (2611.13017v1) tiene 56 casos. En lo que se miró, el texto sí estaba
    en el `.md`; la capa de texto del PDF intercala columnas.
  - Texto dentro de figuras (respuestas de ejemplo): Radiology (2607.01436v1), HiLo-RD (2610.36901v1) y
    DiDi-Instruct. Es esperable, porque las figuras se reducen a su leyenda.
  - Afiliaciones y avisos de la portada: d3LLM, D3Tree, LibraSpec.

## 8. `audit` en la biblioteca

- **Antes de esta tanda.** Ya había 3 archivos con diferencias en flotantes y 4 con errores:
  - `heusel2017fid`: falta la Figura 2;
  - `pillutla2021mauve`: falta la Tabla 3;
  - `sharma2026tvp`: «not in .aux».
- **Después.** Son 6 y 5. Los nuevos con diferencias en flotantes son «Ticket», ORL y DFlow. El error nuevo es el
  «Section ??» de DualDiffusion (2604.05250v1), que también está en el PDF de arXiv: es real.
- **El `CLAUDE.md` de la biblioteca.** Dice «Hoy no hay leyendas ausentes», y no era cierto ni antes de esta tanda.

## 9. Estado y lo que no se tocó

- **Repositorio.** El código de tex2md no se cambió. El `main` local se adelantó a `origin/main` (`a43a711`, PR #2)
  y la copia principal pasó de `fix/display-math-library-2026-11-22` a `main`. Las copias sin seguimiento de
  `HALLAZGOS_2026-11-28.md` y `tools/` eran versiones viejas de lo que ya estaba en `main`, y se apartaron.
- **Lo que queda.** El worktree y la rama `fix/hallazgos-2026-11-28` siguen en disco: borrarlos lo decide el
  usuario. `make check` (400 pruebas) y `make regress` (26) pasan en `main`.
