# tex2md

Conversor de artículos científicos a Markdown: fuente LaTeX de arXiv (`arxiv`), XML JATS (`jats`) y PDF (`pdf`, con marker). Qué hace y cómo: `README.md`. Tubería, fallas conocidas y trabajo pendiente: `ROADMAP.md`. Historial: `CHANGELOG.md`.

## Antes de tocar el código

- `make check` (ruff, mypy y pruebas rápidas) y `make regress` (reconvierte los artículos golden desde el caché y compara byte a byte). Los dos deben pasar antes de un commit.
- Ejecutar con `uv run` (o `make`). Desde la raíz del repositorio `import tex2md` falla porque el envoltorio `tex2md.py` tapa al paquete: usar pytest o ejecutar Python desde otra carpeta.
- No hay comando global instalado: `tex2md.py`, `papers.py` y `doc2md.py` son envoltorios del mismo CLI (`src/tex2md/cli.py`), con subcomandos `arxiv|jats|pdf|frontmatter|add-mn|check|index|audit|verify|fixmath|fixmarker|doctor`. `doctor` comprueba pandoc, TeX y uv.
- `verify <md> [pdf]` compara un `.md` con la capa de texto de su PDF y `fixmarker --pdf` la usa para reparar: los dos leen el PDF con pypdfium2 en el entorno de marker (`marker/.venv`). En un worktree esa carpeta no tiene entorno: exportar `TEX2MD_MARKER=<repo principal>/marker`.

## Arquitectura

Estructura de `src/tex2md/` y cómo añadir una regla de preprocesado: sección «Desarrollo» de `README.md`. En resumen: una regla es una función `texto -> texto` en su módulo de `preprocess/`, registrada en `RULES` de `preprocess/pipeline.py` (el orden importa), con una prueba en `tests/unit/` y, si corrige un artículo real, un caso en `tests/golden/` (ver `tests/golden/README.md`). Los filtros Lua de pandoc están en `filters/` (`tex2md.lua` fija el orden de las pasadas).

## Entorno y datos

- **Desde el 2026-11-29 tex2md vive solo en WSL** (Ubuntu 24.04, RTX 3060), en `~/developer/tex2md`, la única carpeta `developer` de WSL (sin enlaces). En la Mac, que no distingue mayúsculas, `~/developer` es la misma `~/Developer`, así que la ruta se escribe igual en los dos sistemas. La copia de la Mac se borró (se pasó con su `.git` completo, ramas y los 2 commits sin subir a GitHub). Aquí se corrige el código y se corren todas las conversiones; los `.md` se pasan a la biblioteca de la Mac con `codigo/wsl/biblioteca_baja.sh` del repositorio de la tesis, y `biblioteca_sube.sh` deja en `~/pcic/MindBooksBreakdown/` una copia de `md/`, `pdf/` y un espejo de los PDF de MarginNote que citan los encabezados (`marginnote/`, al que apunta `TEX2MD_MN_ROOT`).
- TeX Live 2026 completo (sin documentación) en `~/.local/texlive/2026`, el mismo año que el MacTeX con el que se hicieron los golden; el de Debian (2023) se desinstaló ese mismo día, con sus dependencias. `~/.zshenv` pone TeX Live 2026 y uv al principio del `PATH` y define `TEX2MD_MN_ROOT`, también para `ssh wsl '…'`.
- Comprobado al pasar a WSL: `make check`, `make regress`, los 429 `.md` de LaTeX de la biblioteca idénticos desde el caché, tres artículos compilados de cero idénticos, y marker con CUDA (RES: 237 s, frente a 602 s en la Mac con MPS; 99.5 % de las palabras iguales: marker no da lo mismo en otro equipo).
- `doc2md.py pdf` necesita la ruta **absoluta** del PDF: marker corre en otra carpeta y con una relativa no lo encuentra.
- Caché de fuentes de arXiv en `~/.cache/tex2md/` y modelos de marker en `~/.local/share/tex2md/models/`, fuera del código (`TEX2MD_CACHE`, `TEX2MD_MODELS`). `make regress` necesita el caché; `python3 tests/regress.py tests/golden` lo llena descargando las fuentes.
- Los golden se generaron con pandoc 3.14: otra versión puede cambiar detalles de formato.
- **marker está fijado en 1.10.2**, en su propio entorno uv (`marker/`). La 2.x necesita un servidor externo de llama.cpp (`llama-server`), que no se instaló para no meter binarios fuera de PyPI.

## Diagnósticos

El informe JSON de `arxiv` trae una lista de diagnósticos tipados (`diagnostics.py`) y `audit` los muestra por nivel: `error` (`unbalanced-math`, `unresolved-reference`, `dropped-environment`), `warning` (`unknown-math-macro`, citas sin resolver, HTML residual, definiciones omitidas, `lost-text`) e `info`. Cuando pandoc no puede leer un entorno, `pandoc_recovery.py` lo quita, reintenta y deja una nota visible. Un diagnóstico nuevo se añade ahí y a la tabla de `README.md` («Informe y diagnósticos»).

**Trabajo abierto:** `HALLAZGOS_2026-11-29.md` (fallas al convertir 67 artículos nuevos de la biblioteca: tres que pandoc no lee, tablas perdidas en cajas `\sbox`/`\usebox`, teoremas y `\tag` con otro número que el PDF, la ruta JATS de bioRxiv y falsos positivos de `verify`; no urgen), `HALLAZGOS_2026-11-28.md` (revisión de dos `.md` contra su PDF; su §4 dice qué quedó corregido el 2026-11-29 y qué falta: `\autoref`, `\today` en la bibliografía, lo que `fixmarker` no puede reparar) y `HALLAZGOS_2026-11-18.md` (fallas encontradas al reconvertir 158 artículos de la biblioteca, con causa, reproducción y orden sugerido de corrección).

Las citas de los `.md` van en autor-año aunque el PDF las numere (decisión del usuario, `HALLAZGOS_2026-11-28.md` §0): no convertirlas, y `verify` no las cuenta como diferencia.

Fallas conocidas y su estado (macros que pandoc no puede expandir: `\foreach`/`\csname`, `\if…\fi`, `\NewDocumentCommand` con `e_`; falsos positivos de `audit`): `ROADMAP.md` §3. Al corregir una, actualizar `ROADMAP.md` y `CHANGELOG.md`.
