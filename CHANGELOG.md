# Changelog

## References as the PDF prints them, `verify`, and more marker repairs (2026-11-29)
Found checking two library `.md` against their PDFs (`HALLAZGOS_2026-11-28.md`): `su2026opdlm` (arXiv LaTeX) and
`anonymous2026dmopd` (marker). The reconversion of `su2026opdlm` now equals the file corrected by hand.

**arXiv LaTeX**
- **`\cref` prints what the paper set up** (new `preprocess/cleveref.py`, rules of `cleveref.sty`): the options of
  the `\usepackage` line (`capitalise`, `noabbrev`, `nosort`...), `\crefname` / `\Crefname` (each gives the other
  its first letter), `\crefformat`, `\creflabelformat`, `\crefmultiformat`, `\crefrangeformat` and the
  conjunctions; several labels are grouped by type, sorted, and three in a row become a range ("eqs. (1) to (3)").
  The set-up written in the paper's own class and style files is read too (`\crefname{table}{Tab.}{Tabs.}` in
  `cvpr.sty`). Before, every `\cref` printed "Section"/"Figure"/"Eq." whatever the PDF said: "Fig. 2",
  "section 3", "§3", "Tab. 1", "Equation 2" are now right (2,662 references in 101 library files). A document
  without cleveref (its own `\cref` macro) keeps the old names.
- **The type of a label is the one cleveref wrote to the `.aux`**, kept apart from the guess "a section numbered
  with a letter is an appendix": "Section B.1", not "Appendix B.1", when the class does not tell cleveref about
  the appendix. "Appendixs A and B" is gone ("Sections", "§§", "Appendices").
- **A label only cleveref can resolve** (a `\label` in a sub-figure without caption: `\ref` prints ??, `\cref`
  prints the section around it) is resolved for `\cref` ("Section 5.3 reports..."), and still ?? for `\ref`.
- **No `\tag` from a label that does not number the equation**: in `equation*` the label takes the number of the
  section or theorem around it (`\tag{4.2}`). The `.aux` says which counter is behind a label (cleveref's type,
  else hyperref's anchor; `section*`, the anchor of a `\phantomsection`, says nothing), and with mathtools'
  `showonlyrefs` only the labels listed as `\MT@newlabel` are numbered. 36 false tags in 12 library files, all
  checked against the compiled PDFs (`kim2025flexmdm` had 24). The line the label stood on no longer stays empty
  inside the `$$` block (an empty line there also hid the rest of the block from the math clean-up).
- **`2021{\natexlab{2}}`** (a `.bst` that writes a count instead of a letter) gave "(Austin et al., 20212)": the
  works get their letters, "2021a" and "2021b", in the order of the bibliography.
- **One abstract.** A template that typesets the abstract itself (`\textbf{Abstract:}` as its first line,
  `\section*{Abstract}`, "**Abstract.** We ...") left no `## Abstract`, so the abstract of the arXiv metadata was
  added on top of the paper's. The label becomes the heading; an `# Abstract` with nothing under it goes
  (7 library files).
- **`\textsubscript` / `\textsuperscript` are inline math** (`OPDLM$_{\text{off}}$`, `5$^{\text{th}}$`,
  `Name$^{1,2}$`): pandoc's own `~off~` / `^th^` are read by pandoc alone (2,170 in 32 files).
- **`$\sim$<!-- -->60K` → `$\sim$60K`**: the comment pandoc writes between a formula and a digit goes (2,141 in
  132 files). On a line of its own it separates two lists and stays.
- Also found by the full reconversion: `\cref{{key}}` in double braces printed ??; the caption a `figure*`
  carries next to nested `figure`s was dropped (`zhang2025tcsm`, Figure 4); a font switch in a label format
  (`\crefdefaultlabelformat{#2\bfseries(#1)#3}`) ran on into the paragraph.

**?? that the PDF of arXiv does not have** (checked against the PDFs in MarginNote: the "real" ?? of
`arriola2025`, `sahoo2025duo` and `hendrycks2021mmlu` were ours)
- **A label amsmath keeps pending.** The `\label` of a row without number (`\nonumber`, `align*`) is given to the
  next numbered row of an alignment, and `\ref` prints the number of that row (an `equation` or `\[ \]` in
  between discards it; checked with TeX Live 2026). Our own label on that row made amsmath drop the author's
  ("Multiple \label's: label 'X' will be lost"): `(??)` where the PDF prints `(44)`. The labeller now moves the
  author's label onto the row that takes it and adds none of its own there, so the `\tag` also lands on the row
  the PDF numbers (before, on the first row of the `align`). Two set-ups of the paper change this, and
  `labeller_options` reads them from its files: with `autonum` or `showonlyrefs` a row is numbered because it
  carries a cited label, so the labels stay where the author put them (`uno2026`: moved, the restated equation
  took number 8 and the rest shifted); and a macro that hides a `\tag`
  (`\newcommand\numberthis{\addtocounter{equation}{1}\tag{\theequation}}`, `tagging_macros`) reads as `\tag`, so
  the label next to it in an `align*` is the label of that number and not a pending one (`kingma2014vae`: moved,
  "eq. (3)" printed (5)). Not handled: a pending label whose row is in another file (`lin2021limitations`).
- **The figures of the paper were deleted from the build copy** (every `.pdf`, to drop a shipped `main.pdf`):
  LaTeX set an empty box for each, and a `wrapfigure` could end up never set, its `\label` undefined
  ("?? shows" for "Figure 6 shows"). Only the PDF a `.tex` of the same name compiles to is removed now.
- **The cached build repairs itself.** It was kept for good once made, so what an older labeller got wrong stayed
  (the three ?? of `arriola2025` came from a label of 2026-11-16 next to the author's). `stale_labels` labels the
  source again and compares with the build; it also catches a build whose figures were deleted when the log
  shows an undefined reference. A stale build is made again (`"rebuilt"` in the report): 54 of the 425 in the
  cache, on their next conversion.
- **In the library** (365 `.md` from LaTeX, reconverted): the ?? of `arriola2025` (3), `sahoo2025duo` (3) and
  `hendrycks2021mmlu` (2) print the numbers of the PDF; eleven equations the PDF numbers get their `\tag`, in
  six files (`gong2022diffuseq` 17, 25, 26; `bonnaire2025diffusion` 48, 209, 210; `olmo2025olmo3` 1, 2; ...); in
  25 more files the only change is a `\tag` on the row the PDF numbers. Four ?? remain: three the PDF has too (`qian2026ctopd`,
  `zhang2025tcsm`, and the gap of `mirzadeh2019takd`) and `lin2021limitations` (the PDF prints "equation (1)").

**`tex2md verify MD [PDF]`** (new, from the prototypes in `tools/verify_pdf/`): compares any converted `.md` with
the text layer of its PDF, read with pypdfium2 in marker's environment. Checks: `prose` (word by word: words,
hyphens, numbers), `missing` (text of the PDF that is not in the `.md`), `tables` (numbers of each table against
its page), `inline` and `operators` (formulas, for OCR), `inventory` (equation numbers, captions, section titles
of the outline). Citations never count: author-year in the `.md`, numbers in the PDF. A paragraph the PDF cuts
with a figure, a table or a footnote is found again after it. Against their real PDFs the two files corrected
by hand give no error.

**`tex2md fixmarker`**: equation numbers left outside the formula → `\tag{N}`; HTML in the prose → Markdown, and
pseudo-tags (`<think>`) in code spans; empty table columns dropped; paragraphs cut by a page break or a float
joined; captions set as headings → bold. With `--pdf`: hyphens of compounds lost at a line end, and section
titles and levels from the outline for headings printed in capitals. `--dry-run`. Idempotent.

## Display math on its own line, lost tables and failed compiles (2026-11-22)
Found reconverting the PDFs added to the library on 2026-11-19..22 (`HALLAZGOS_2026-11-22.md`).

- **`$$` blocks always start a line.** Pandoc keeps an equation inside its paragraph, and the old clean-up
  (`isolate_display_math`) left alone the ones in a block quote (theorem boxes), a list item or emphasis:
  `> *Let ... $$\begin{equation}...\end{equation}$$*` or `\end{align}$$ They can be...`. MarginNote, Obsidian
  and KaTeX plug-ins do not render those. New Lua pass `displaymath.lua` (last in `tex2md.lua`) splits every
  paragraph at its display equations, closing and reopening the emphasis around them; the writer then prefixes
  the quote and indents the list. Punctuation right after the equation (`\].`) goes inside it.
- **Inline math on one line, no blanks at the ends**: in a quote pandoc put `> ` in the middle of a formula
  written over two lines; `$ x$` / `$x $` lose the blanks (most readers do not take them for math). A TeX
  comment inside the formula is removed first (it would swallow the rest once the formula is one line), and a
  formula that was only a comment (`$% ...$`, marker) is dropped instead of becoming `$$`.
- **`\resizebox{\linewidth}{!}{$\displaystyle ...$}` inside `\[ \]`** (`zekri2026gdds`: 6 `unbalanced-math`):
  the box goes, the formula stays. A class file's `\fitbox{W}{...}` is read as `\resizebox` (`wang2026ludi` lost
  Table 3 and its scaled equations).
- **Tables printed as raw LaTeX or lost**: `tabu`/`longtabu` → `tabular` (`liu2024ddpd`); a float kept in a macro
  without arguments (`\newcommand{\tabSpecifics}{\begin{table}...}`) is expanded where it is used; inside a
  tabular, a blank line, a `\vspace` at the start of a cell and a `\\` inside a brace group are removed;
  `\pbox[t][5ex]{w}{a\\b}` cells become one line; `\multirow{2}*{X}` (bare `*` width) is read
  (`dhariwal2021beat`: Tables 1 and 7). `\hfill` glued to a word keeps a space (`Time steps\hfill$t_i$`).
- **Two rows of minipages, tables first and captions after** (`utpala2026loopedudlm`): each table is paired with
  its caption; before, the first caption took both tables and Table 9 was empty.
- **Teaser drawn by a redefined `\maketitle`** (`\renewcommand{\@maketitle}{...\captionof{figure}{...}}`,
  `\mymaketitle`): its caption becomes a figure after `\maketitle` (Figure 1 of `zhu2026wamdiff2` and
  `yu2026groundanything`).
- **Compilation**: a package that is not installed (`tocstyle`, gone from TeX Live) is dropped from the build
  copy and the paper compiled again (`dropped_packages` in the report; `heusel2017fid` had 47 `??`). A main file
  in a subfolder whose `\input`s are relative to the root of the tree (`latex/acl_latex.tex` with
  `\input{sections/...}`) is compiled from the root (`cheng2026vocalnetmdm`: the `.md` had only the abstract).
  New diagnostic `compile-failed` (warning) when LaTeX gives no PDF.
- **xargs' `\newcommandx`** (optional arguments anywhere; pandoc left every use unexpanded: 866
  `unknown-math-macro` in `gourevitch2026udm`, now 8): only the first optional → a plain `\newcommand` with a
  default; trailing optional ones → each use expanded by the preprocessor. Optional arguments in the middle are
  left as they are.
- **An equation with the author's own `\tag{...}`** gets no second `\tag` from its `\label` (KaTeX refuses two,
  and the `.aux` number `$\tau$-leaping` put a `$` inside the formula: `\tag{$$-leaping}` broke the pairing of
  every `$$` after it in `gourevitch2026udm`). `\tag{\theequation}` (`\numberthis`) does not count.
- `unknown-math-macro` no longer flags commands KaTeX knows (`\frown`, `\mathrlap`, `\blacktriangleleft`...).
- **Float numbers**: `use_long_captions` also looks at earlier floats (the `.aux` is in placement order and a
  float placed before an earlier one kept its short caption), and a `\label` inside the caption gives the
  number when its entry agrees (`heusel2017fid`: Figures 5 and 6 had the same number).

## marker: headings that only label something (2026-11-18)
In a paper whose sections are numbered, `tidy_marker` (and `fixmarker`) turns into paragraphs the headings that
label something instead of opening a section: the author or affiliation line before the first section
(`efron2011tweedie`, `shannon1948`), a label ending in ":" (`Example:`, `Term 1:`), the steps of an algorithm whose
numbers go back ("1. FORWARD PHASE" after section 3.2, and the title just before them: `bengio2003nplm`), short
headings naming a sample, an example or a completion, and every unnumbered heading inside an appendix of samples
(`radford2019gpt2`: 31). Labels become bold paragraphs. Papers without numbered sections are left as they are.

## HTML in tables (2026-11-18)
`audit` counted 32 `html-residue` in the library; none is left.

- **Cells with block content** (lists, a rule, a quote, several paragraphs) are flattened to one line: list items as
  `• item` / `1. item` separated by `<br>`, the line break of a pipe-table cell. pandoc wrote the whole table as HTML.
- **One-column tables whose cells hold more than a line** (a dataset card, a sample of generated text) become their
  blocks, with consecutive code-only cells joined into one code block (`ouyang2022instructgpt`: 16 tables,
  `hoffmann2022`, `wen2025dija`, generated samples in `sahoo2025duo`, `sahoo2025esolm`, `havasi2025editflows`).
- **A rule macro made of primitives** (`\newcommand{\thickhline}{\noalign{...}\hrule height 1pt ...}`) is removed
  and its uses become `\hline`: pandoc printed "height 1pt" in a cell (`hendrycks2021mmlu`).
- **marker tables**: `<b>`, `<i>`, `<u>`, `<sup>`, `<sub>` in table rows become Markdown, Unicode scripts or a
  formula (`tidy_marker`, also through `fixmarker`); `<br>` stays.
- **`html-residue`** no longer counts an escaped tag (`\<table\>`, text of the paper) or one inside code.

## Odd `$`, false `??`, titles and marker output (2026-11-18)
The rest of `HALLAZGOS_2026-11-18.md` §3 and §4.

- **`$x=\ $Forward$(a)$`**: a control space before the closing `$` (pandoc trimmed the math and left `\$`:
  `chen2024dforcing`) becomes a plain space; before an opening `$` (`vs.\ $x$`) it is kept. `$\ $` alone (an empty
  table cell, `li2022universal`) is dropped: pandoc printed `$$`, and that table had rows run together.
- **References**: a `\ref` key with commas is one label when the `.aux` has it (`brown2020gpt3`);
  `\if 0 ... \fi` is `\iffalse` (`golovneva2024reverse` showed the `??` of a switched-off block; `sun2023hollow` showed a paragraph the authors had
  switched off). The other `??`
  of the library are also in the PDF (ROADMAP F14, checked one by one).
- **Titles**: dollars around plain text leave arXiv's title (`$Ψ$-Samplers`); `arxiv --title` sets the title,
  and `tests/regress.py` passes the one of the header, so hand-corrected titles survive a regeneration.
- **`\part`**: a header above the level of `\section` (once a header matched the `.aux` toc) gets no number
  (`\part{Appendix}` came out as `# A Appendix`).
- **marker**: new `tidy_marker`, run on every PDF conversion and, through the new `fixmarker` command, on converted
  `.md`: footnote marks escaped twice (`<sup>&</sup>lt;sup>1</sup>`, 11 library files), the JSTOR cover page
  (`dempster1977em`), heading levels where sections are numbered I., II. with subsections A., B.
  (`bengio1994longterm`), and headings that are a list item, a row of single letters or a sentence.

## Missing captions (2026-11-18)
The 14 library papers whose `.md` lacked captions the `.aux` has (`HALLAZGOS_2026-11-18.md` §3): each had its own
cause. `audit --level error` now shows no float differences in the library. Five new rules (77).

- **`.aux` captions**: the text is the caption group only (a short caption had the page and anchor glued to it), with
  `\hyperref[..]` dropped and `\ref{x}` replaced by its number, as in the Markdown (`allenzhu2023`). A
  `\caption[short]{long}` takes the long form when the short one is shared (`\caption[Caption]{...}` twice:
  `besiroglu2024chinchilla`).
- **References**: wrappers of `\ref`/`\cite` with up to three arguments and through other wrappers are expanded
  (`\figref{x}` -> `\myref{Figure}{x}`); new rule `hyperref-to-text` keeps the text of `\hyperref[x]{...}` (a link to an
  anchor the Markdown does not have; with a `\ref` inside it came out as HTML: 70 links in `allenzhu2023`).
- **Floats pandoc lost**: `wrapstuff` (`bansal2026ttcd`), `teaserfigure` (`chen2026bard`), a caption-less
  `wrapfigure` inside another float, `\twocolumn[\begin{@twocolumnfalse}...]` with a `]` inside (`chang2022maskgit`),
  `floatrow` boxes (`kingma2021vdm`, new rule `floatrow-to-floats`), `ctable` and its `\FL`/`\ML`/`\NN`/`\LL` and a
  `picture` laid out with `\put` (`chen2024dforcing`, new rules `ctable-to-table` and `unwrap-picture-puts`).
- **Several captions in one float**: a captioned block between or under the minipages (`wang2026computegap`), a
  minipage holding two captioned tables (`lu2025adablock`), and two captions left once the sub-figures are flattened
  (`diffusiongemma2026`, new rule `split-multi-caption-floats`).
- **Tables pandoc dropped with their caption**: a column spec shorter than the usual row (`deschenaux2026duo2`:
  `llllc` for 12 cells) grows to fit it (the most frequent row width, not the widest: rows written by a macro, an
  `aligned` in a cell, author-year `&` and `\tabularnewline` were checked against the library); `\strut` is dropped (inside a caption it made pandoc fail on the table:
  `yamabe2025priming`; the CSL bibliography of `lambert2025reinforcemen` now has each number on its entry's line).
- **Sub-figures**: every caption of a panel becomes a sub-caption line (`xie2025dreamcoder` lost its panel (c)).
- **tcolorbox**: boxes defined again inside each figure were cut in the wrong place (positions found once, text
  changed before them: `tae2025tess2`).
- **`audit`**: floats kept out of the `.aux` by an empty short caption (`\caption[]{...}`) are no longer reported
  (`pan2025demasking`, `vonrutte2026scaling`: ROADMAP F7).

## Library reconversion fixes (2026-11-18)
From `HALLAZGOS_2026-11-18.md` (158 library papers reconverted: 4 pandoc failures, 4 conversions that lost content
with the report in `ok`) and from a new diagnostic that found 8 more.

- **Main file**: the `00README.json` (`"usage": "toplevel"`) or `00README.XXX` (`toplevelfile`) of the e-print names
  it; without one, a `.bbl` of the same name and the number of files pulled in beat the name `main.tex`. `subfiles`
  parts and `standalone` figures are not candidates. `chen2026bard` had converted the rebuttal and `sun2023hollow` a
  draft of notes; `2607.14106` also changes (its README names `neurips_2026.tex`).
- **`\subfile{x}`** is expanded (without the preamble of `x`): `he2021exposure` had lost half its sections.
- **New diagnostics**: `missing-sections` (error: numbered sections of the `.aux` table of contents with no heading of
  that number in the Markdown) and `ambiguous-main-file` (warning). The report also records `main`.
- **Section numbers from the table of contents**: the filter gives each header the number of the `.aux` toc entry
  with the same title (in order, keeping the level offset of the first match), before the label and the level
  counters. Headings were unnumbered or misnumbered under a `\part` (`feng2025theory`), with lost labels, custom
  appendix commands (`\beginappendix`: `cheng2025sdar` now has A instead of 10) and IEEE numbers.
- **ACM-Reference-Format `.bbl`**: `\bibitem[label]%` with the key on the next line, `\urldef`/`\showURL`
  (`kuleshov2026modern`: 91 unresolved citations; `kwon2023vllm` and `muennighoff2023` now use their `.bbl`).
- **pandoc failures**: `\texorpdfstring` with one argument (new rule `texorpdfstring`); a hand-made verbatim
  environment built with `\catcode` (`\def\zzz{...}` that makes `\` an ordinary character); a `{` of the preamble never closed
  (`\usepackage{listings}{`, reported as `unbalanced-braces`); environments that write their body to
  `\jobname.vrb` and read it back (`\tcbverbatimwrite`) become `verbatim`.
- **Figures** keep a code block inside a quote (sample texts in a `tcolorbox`), and the math clean-ups leave code
  inside block quotes alone (`$` in those samples gave `unbalanced-math`).
- **References**: a key written with a text macro (`\ref{alg:\framework{}-train}`) is looked up as LaTeX wrote it to
  the `.aux` (`alg:OeMDM{}-train`); the key may hold braces, also in `parse_aux`, which cut it at the first `}`
  (`hong2026oemdm`: 6 `??`).
- **Equation labels** are no longer put inside a macro definition (`\newcommand{\ee}{\end{equation}}`): every
  equation got a second label and amsmath dropped the author's (`kaplan2020`: 32 `??`). Cached builds made with
  the old labeller must be deleted to be recompiled (`~/.cache/tex2md/<id>/build`).
- **A figure captioned with `\captionof{table}`** (a plot beside a table in one `figure` environment) is printed as
  `Tabla N` when its caption is, word for word, that of a table in the `.aux` and of no figure (`wang2026computegap`
  printed its Table 2 as "Figura 2").

## Audit pass (2026-11-17): the library and 65 arXiv papers that were not in it
Method: reconvert the 124 library papers into a scratch folder (the library's `.md` files were not touched), convert
65 more arXiv sources (2012–2025, classics and recent), and look for what pandoc does without saying: text that
disappears, formulas whose `$` do not pair up, numbers of the PDF that are not in the Markdown, captions the `.aux`
numbers and the `.md` does not. Result: 0 float differences against the compiled PDFs in the 65 new papers and one
(known, false) in the library; test suite from 138 to 271 tests.

- **Packaging bug**: `.gitignore` had `build/` and `dist/`, which also hid the package `src/tex2md/build/` (`latex.py`,
  `aux.py`): it was never committed, so a fresh clone failed with `ModuleNotFoundError: tex2md.build`. The patterns are
  anchored (`/build/`, `/dist/`); the new package files still have to be added to git.
- **New diagnostics**: `unbalanced-math` (error: a paragraph whose `$` do not pair up), `lost-text` (warning: runs of
  12+ words of the LaTeX that are nowhere in the Markdown; hidden branches, drawing code, configuration commands and
  author blocks are left out), `unbalanced-braces` (a repaired brace), `dropped-definition`; the `.md` scan also
  finds captions inside list items.
- **Recovery**: besides environments, pandoc's recovery now drops the definition that holds the error
  (`\newcolumntype{..}[1]{#1}`), every definition of a macro that expands into itself ("Loop encountered in expanding
  macro"), and a preamble line it cannot read (`\global\setlength`). An empty pandoc output and PDF wrappers
  (`\includepdf`) give a clear error; plain TeX and LaTeX 2.09 sources are reported as unsupported.
- **Text pandoc used to lose without a warning** (new modules `preprocess/textloss.py`, `comments.py`,
  `environments.py`, `symbols.py`, `braces.py`; rules went from 45 to 71): unknown commands (from a `.sty`)
  swallow all their brace arguments; boxes (`\fbox`, `\framebox`, `\centerline`, `\raisebox`, `\rotatebox`…);
  `\cellcolor{c}{x}` and `\rowcolor`; `\cmidrule` ranges; `\footnotetext`; `\ifthenelse`/`\iftoggle`; NeurIPS
  checklist answers (`\answerYes`); `\acks{}` and `ack`; `\ding`, `\checkmark`, `\cmark`/`\xmark`; listings (`\lstinputlisting`
  and files `\input` that latexpand leaves, `%` inside listings, `DefineVerbatimEnvironment`); `forest`/inline `\tikz`
  code printed as text; `multicols`; `restatable`; `tblr`; glossaries (`\gls`); a `tabular` used as a piecewise
  definition inside a formula; a stray `{` that swallowed the rest of a paper.
- **Floats and numbering**: captions with paragraph breaks, lists or tabulars; several `\caption` in one float;
  sub-captions that the document numbers as figures; `\captionsetup{type=table}` in a figure (also inside the
  blocks of a `figure*`); alternating "table, caption, table, caption" loose captions; `\multicolumn{1}{l}` followed
  by a line break; `NiceTabular`; algorithm numbers from the `loa` list (`A.1`); `\small{…}` font glue and
  `\abovedisplayskip` noise in the `.aux` caption keys; captions of tables wrapped in `\resizebox`.
- **Citations and references**: Unicode accents and letters in a `.bbl` (`{\L}ukasz`, `\'{e}`), `\penalty0`, author-year
  labels, natbib/apacite variants (`\citeyearpar`, `\citeNP`, `\footcite`, `\shortcite`…), `\subref`, `\crefrange`,
  `\labelcref`, `\namecref`.
- **Math**: `$` lost after a comment at the end of a formula (`…}%$`), `|` and `\|` in table cells, code blocks and
  list items left alone by the math clean-ups, display math inside list items and tables, `\nicefrac`/`\sfrac`,
  `\mathbbm`, `\sl`, pictures inside formulas, paired delimiters that glued a command to the next letter,
  algorithm2e `\;` inside `$…$`, `\eIf`, `\lIf`.
- **Lua**: tables that are mostly text count as content; sub-captions kept inside figures; single-cell tables
  unwrapped; header promotion skips blank spacing rows; code listings keep their language and a "Listado N" caption;
  line breaks in cells as `<br>` (14 tables stayed HTML before, 1 does now).
- **Sources and CLI**: e-print unpacked into a temporary folder and moved when complete (an interrupted download no
  longer leaves a half-extracted cache); at least 3 s between requests to the arXiv API across runs, `Retry-After`
  honoured, no retries on 4xx; network errors as one-line messages; `--mn` is validated; `arxiv` exits 1 when
  the conversion failed; JATS CDATA escaped.
- **Library regenerated**: the 124 arXiv-LaTeX `.md` files of the library were rewritten with this version (same
  front matter, MarginNote links included; the previous files were copied outside the library first). Against the
  previous ones: paragraphs with an odd `$` 40 -> 0, decimal numbers of the PDF missing from the text 248 -> 53,
  files with `error` diagnostics 15 -> 4 (the genuine `??`), unnumbered captions 42 -> 21, citations in the PDF's
  own format (author-year where the paper uses it), table values and marks that `\cellcolor` and ✓/✗ used to
  drop, listings as code instead of `#` headings, checklist answers and "Acknowledgments" headings back.
- `tests/regress.py --out DIR` keeps the reconverted files and skips `INDEX.md` and the PDF/JATS conversions.

## 0.1.0 (refactor)
- Package `tex2md` under `src/`; one CLI (`tex2md arxiv|jats|pdf|frontmatter|add-mn|check|index|fixmath|doctor`).
  `tex2md.py`, `papers.py` and `doc2md.py` remain as thin wrappers with the old arguments.
- `convert` split into stages (fetch, compile, flatten, preprocess, pandoc, postprocess, write).
- Preprocessing is an ordered list of 36 named rules (`preprocess/pipeline.py`).
- Lua filter split into modules (`filters/lib/`) with a single entry point (`filters/tex2md.lua`).
- Cache and model weights moved out of the repository (`TEX2MD_CACHE`, `TEX2MD_MODELS`).
- `tex2md doctor`, pytest suite (unit, Lua filter, CLI, golden), ruff, mypy, Makefile.
- Output identical to the pre-refactor version on the 124 LaTeX papers of the library.

## After the refactor: the last 8 missing captions
- `tex2md audit DIR` compares every converted .md with the numbers of its compiled PDF.
- New rules: `unwrap-twocolumn` (teaser figures), `dissolve-multi-caption-floats` (table + figure in one
  `wrapfigure`), `unnest-floats` (figures inside figures), `simplify-longtable-specs` (pandoc-written longtables:
  plain columns, repeated headers and `\endlastfoot` dropped), `simplify-citeproc` (inside tables), `quad-before-digits`
  (`\quad 16 steps` kept its number).
- Lua: tables turned into figures are numbered in the Table pass (document order); a valid `\label` outranks the
  loose substring match of captions that start with a macro.
- `retype-floats` no longer retypes a figure that has its own `\caption`.
- Library: 8 papers gained captions (baek2026, cheng2025, hoogeboom2021, lambert2025, schiff2025, wu2023, zeng2025,
  wang2025 recovered `1)`-style numbers); the rest of the 124 outputs are byte-identical.

## Robustness pass (diagnostics, recovery, no shell)
- `diagnostics.py`: typed diagnostics (code, severity, count, examples) in the conversion report and in
  `audit [--level]`; `audit` exits 1 on float differences or `error` diagnostics.
- `pandoc_recovery.py`: when pandoc cannot parse an environment it is replaced by a visible note (diagnostic
  `dropped-environment`) and the conversion is retried, up to 5 times, instead of aborting.
- `latexmk` runs with `-no-shell-escape` (untrusted source); all 124 papers recompiled with identical output.
- `ROADMAP.md`: what the project does, how, known failures and future work.

## Verification pass over random samples (18 papers read against their PDFs)
- Output is now plain Markdown: `Div`/`Span`/small caps are unwrapped, tables with colspan/rowspan or several header
  rows become pipe tables (math as `$...$`), and no MathML/`<span>`/`<div>` remains (14 tables that hold code
  blocks stay HTML, with their formulas turned back into TeX).
- Lost text recovered: macros whose body used `\text` (method names such as UDLM, Nemotron-Labs-Diffusion), prompts
  and algorithms inside `figure` environments, `algorithm2e` algorithm bodies, proofs written with delimited macros.
- Every numbered equation now carries its real `\tag{N}` (73 papers had equations without number); unresolved
  `(??)` references dropped from 90 to 12.
- Local `.sty` macros are expanded transitively; `\DeclarePairedDelimiter`, `\citeproc` citations, counter hacks
  (`\addtocounter`), `%` comments and back-to-back formulas inside math are handled.
- Float numbering tolerates a `.aux` that lists floats in placement order; longest-prefix caption matching.
- New tools: `tex2md audit DIR`; the golden set has 23 papers.

## Before the refactor (single `tex2md.py`)
- Float numbering from the `.aux` caption lines; recovery of captions lost in `subtable`, `minipage`,
  `parbox`, `captionof`, `SCfigure`, image-only tables and text-only tables.
- `\newcite` author citations, `table*`, `adjustbox`/`resizebox` around loose captions.
