"""The comparisons of a converted ``.md`` with the text layer of its PDF.

Each check takes the Markdown (``MdDoc``) and the PDF (``PdfText``) and returns ``Finding``s. None of them
needs the PDF file itself, only its text: they are plain functions over text.

    prose      .md -> PDF, word by word: a word the PDF writes differently, a lost hyphen, a changed number
    missing    PDF -> .md: lines of the PDF whose words are nowhere in the .md (text lost in the conversion)
    tables     the numbers of each table against the page of the PDF that holds it
    inline     letters and digits of the inline formulas against the PDF (``c_i`` for ``c_j``, ``p_a`` for ``p_θ``)
    operators  how many - + = < > ≤ ≥ × each line has in the .md and in the PDF (a lost minus sign)
    inventory  numbered equations, figures and tables, and the section titles of the PDF outline

Citations never count: the .md keeps author-year where the PDF may print numbers (see ``mdtext``).
"""
from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from tex2md.verify.mdtext import MdDoc, comparable, count_citations, prose_segments, strip_author_year, strip_numeric
from tex2md.verify.pdftext import PdfText, normalise, words

CHECKS = ("prose", "missing", "tables", "inline", "operators", "inventory")


@dataclass
class Finding:
    check: str
    kind: str
    severity: str           # error | warning | info
    md: str = ""            # what the .md has
    pdf: str = ""           # what the PDF has
    line: int | None = None     # line of the .md
    page: int | None = None     # page of the PDF

    def to_dict(self) -> dict:
        return asdict(self)


def numbered_citations(pdf: PdfText) -> bool:
    """True when the PDF cites by number: then the author-year citations of the .md and the "[n]" of the PDF are
    both taken out before comparing. (With an author-year PDF the two texts already agree.)"""
    numeric, author_year = count_citations("\n".join(line for _, line in pdf.lines()))
    return numeric >= 5 and numeric > author_year


# ---------------------------------------------------------------------------------------------------------------
# prose: .md -> PDF
# ---------------------------------------------------------------------------------------------------------------

def _pdf_stream(pdf: PdfText, drop_citations: bool):
    if not drop_citations:
        return pdf.word_stream()
    cleaned = PdfText(pages=[[strip_numeric(ln) for ln in page] for page in pdf.pages], toc=pdf.toc)
    return cleaned.word_stream()


_NUMERIC = re.compile(r"\d[\d.,]*")


def _same_but_hyphens(a: list[str], b: list[str]) -> bool:
    return "".join(a).replace("-", "").lower() == "".join(b).replace("-", "").lower()


def _at_cut(mine: list[str], theirs: list[str], start: bool) -> list[str] | None:
    """The words of the PDF that stand for ``mine`` at the cut end of a stretch (its start when ``start``): the
    PDF goes on with the symbols of the formula there. None when they are the same words."""
    k = len(mine)
    near = theirs[-k:] if start else theirs[:k]
    if len(near) < k:
        return theirs
    ours, pdf = [w.lower() for w in mine], [w.lower() for w in near]
    edge = 0 if start else k - 1            # the word that touches the formula
    glued = pdf[edge].endswith(ours[edge]) if start else pdf[edge].startswith(ours[edge])
    rest_equal = ours[:edge] + ours[edge + 1:] == pdf[:edge] + pdf[edge + 1:]
    return None if glued and rest_equal else near


def _locate(part: list[str], grams: dict) -> int | None:
    """Where a stretch of (lower-case) words starts in the PDF: the offset most of its 3-grams agree on."""
    votes: Counter = Counter()
    for j in range(len(part) - 2):
        for pos in grams.get((part[j], part[j + 1], part[j + 2]), ()):
            votes[pos - j] += 1
    return votes.most_common(1)[0][0] if votes else None


def _is_elsewhere(part: list[str], grams: dict) -> bool:
    """True when at least half the 3-grams of these words are somewhere in the PDF."""
    found = sum((part[j], part[j + 1], part[j + 2]) in grams for j in range(len(part) - 2))
    return len(part) >= 3 and found >= 0.5 * (len(part) - 2)


def check_prose(md: MdDoc, pdf: PdfText) -> list[Finding]:
    """Every stretch of prose of the .md is located in the PDF (by its 3-grams) and compared word by word.

    A PDF sets figures, tables and footnotes where they fall on the page, often in the middle of a paragraph:
    when the two texts run apart for four words or more and those words are found further on, the comparison
    goes on from there instead of reporting the float as a difference."""
    drop = numbered_citations(pdf) and md.latex
    stream, pages, unsure = _pdf_stream(pdf, drop)
    lower = [w.lower() for w in stream]
    grams: dict[tuple, list[int]] = defaultdict(list)
    for i in range(len(lower) - 2):
        grams[(lower[i], lower[i + 1], lower[i + 2])].append(i)
    out: list[Finding] = []
    for line in md.of("prose", "heading"):
        for segment in prose_segments(comparable(md, line, drop)):
            whole = words(segment)
            if len(whole) < 5:
                continue
            todo = [(0, len(whole))]            # the parts of the stretch still to be found in the PDF
            for _ in range(8):
                if not todo:
                    break
                first, last = todo.pop(0)
                sw = whole[first:last]
                sl = [w.lower() for w in sw]
                offset = _locate(sl, grams)
                if offset is None:
                    kind = "not-found" if last - first == len(whole) else "only-md"
                    out.append(Finding("prose", kind, "warning", md=" ".join(sw)[:100], line=line.n))
                    continue
                lo, hi = max(0, offset - 3), min(len(stream), offset + len(sw) + 3)
                ops = difflib.SequenceMatcher(None, sl, lower[lo:hi], autojunk=False).get_opcodes()
                while ops and ops[0][0] == "insert":        # the slack of the window, not a difference
                    ops = ops[1:]
                while ops and ops[-1][0] == "insert":
                    ops = ops[:-1]
                for tag, a1, a2, b1, b2 in ops:
                    mine, theirs = sw[a1:a2], stream[lo + b1:lo + b2]
                    page = pages[lo + b1] if lo + b1 < len(pages) else None
                    if tag == "equal":
                        out += [Finding("prose", "case", "info", x, y, line.n, page) for x, y in zip(mine, theirs)
                                if x != y and not (x.isupper() or y.isupper())]
                        continue
                    if tag != "insert" and 4 <= a2 - a1 < len(sw) and _is_elsewhere(sl[a1:a2], grams):
                        todo.append((first + a1, first + a2))       # the paragraph goes on after a float
                        continue
                    # a number written differently: the same count of words on both sides, and where they differ
                    # both are numbers ("3.781,803" / "3,781,803"). Anything else with digits in it is the two
                    # texts running apart (a footnote, a formula), not a changed number
                    changed_number = tag == "replace" and len(mine) == len(theirs) <= 3 and all(
                        x.lower() == y.lower() or (_NUMERIC.fullmatch(x) and _NUMERIC.fullmatch(y))
                        for x, y in zip(mine, theirs))
                    if tag == "replace" and not changed_number and "-" not in "".join(mine + theirs) \
                            and _alnum("".join(mine)).lower() == _alnum("".join(theirs)).lower():
                        continue        # the same characters cut differently: "2510.06303" as "2510." / "06303"
                    if tag == "replace" and (a1 == 0 or a2 == len(sw)):
                        # the stretch was cut at a formula, a footnote mark or a float, whose text the PDF prints
                        # next to (or glued to) the word at the cut: "OPDLMoff", "sequence1", "xtTis"
                        theirs = _at_cut(mine, theirs, start=a1 == 0 and a2 != len(sw))
                        if theirs is None:
                            continue
                    if tag == "replace" and _same_but_hyphens(mine, theirs):
                        if any(k in unsure for k in range(lo + b1, lo + b2)):
                            continue        # the PDF broke the word at a line end: either spelling may be right
                        kind, severity = "hyphen", "warning"
                    elif changed_number:
                        kind, severity = "number", "error"
                    elif tag != "delete" and len(theirs) >= len(mine) + 5:
                        # a few words of the .md against a long run of the PDF: a footnote or a caption set there
                        kind, severity = "pdf-insert", "info"
                    else:
                        kind, severity = {"replace": "word", "delete": "only-md", "insert": "only-pdf"}[tag], "warning"
                    out.append(Finding("prose", kind, severity, " ".join(mine)[:80], " ".join(theirs)[:80], line.n, page))
    return out


# ---------------------------------------------------------------------------------------------------------------
# missing: PDF -> .md
# ---------------------------------------------------------------------------------------------------------------

def _letters(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]{2,}", normalise(text))]


def check_missing(md: MdDoc, pdf: PdfText) -> list[Finding]:
    """Lines of the PDF most of whose 4-grams of words are nowhere in the .md, joined into blocks. What a
    conversion from LaTeX leaves out on purpose shows up too (the text inside the figures)."""
    drop = numbered_citations(pdf) and md.latex
    body = "\n".join(comparable(md, ln, drop) if ln.kind == "prose" else ln.text for ln in md.lines)
    mw = _letters(re.sub(r"(?<!\\)\$[^$]*\$", " ", body))
    known = set(zip(mw, mw[1:], mw[2:], mw[3:]))
    pairs = set(zip(mw, mw[1:]))
    out: list[Finding] = []
    block: list[str] = []
    block_page = 0
    matched = False         # a line of the PDF was found in the .md: we are past the title block

    def flush():
        if block:
            # (authors and affiliations are in the header of the .md, which is not compared)
            severity = "info" if not matched else "error" if len(block) >= 3 else "warning"
            out.append(Finding("missing", "lost-text" if matched else "title-block", severity,
                               pdf=" / ".join(block)[:300], page=block_page))
            block.clear()
    previous = None
    for n, (page, line) in enumerate(pdf.lines()):
        if _FILE_NAME.fullmatch(line.strip()):
            continue        # the name of a picture the compilation did not find, printed in its place
        w = _letters(strip_numeric(line) if drop else line)
        if len(w) < 6:
            continue
        g = list(zip(w, w[1:], w[2:], w[3:]))
        g2 = list(zip(w, w[1:]))
        # most 4-grams gone and most pairs too: the symbols of a formula between the words of a line break its
        # 4-grams, not its pairs
        gone = sum(x not in known for x in g) / len(g)
        if gone > 0.6 and sum(x not in pairs for x in g2) / len(g2) > 0.5:
            if block and (page != block_page or previous != n - 1):
                flush()
            block.append(line.strip()[:110])
            block_page, previous = page, n
        else:
            flush()
            # (a line of the author block may share names with the bibliography: only a whole line of text counts)
            matched = matched or (gone < 0.2 and len(w) >= 8)
    flush()
    return out


_FILE_NAME = re.compile(r"(?:\S+\.(?:pdf|png|jpe?g|eps|svg))+", re.I)


# ---------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------

_NUMBER = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[str]:
    return [x.replace("−", "-").replace(",", "") for x in _NUMBER.findall(text)]


def md_tables(md: MdDoc) -> list[tuple[int, list[str]]]:
    """(first line, rows) of every pipe table."""
    tables: list[tuple[int, list[str]]] = []
    last = None
    for ln in md.lines:
        if ln.kind == "table":
            if last is not None and ln.n == last + 1:
                tables[-1][1].append(ln.text)
            else:
                tables.append((ln.n, [ln.text]))
            last = ln.n
    return tables


def check_tables(md: MdDoc, pdf: PdfText) -> list[Finding]:
    """The numbers of each table of the .md, in reading order, against those of the page of the PDF that shares
    most of them. A table with fewer than six numbers is not compared."""
    page_numbers = {n: _numbers(pdf.page_text(n, resolve=False)) for n in range(1, len(pdf.pages) + 1)}
    out: list[Finding] = []
    for start, rows in md_tables(md):
        body = [r for r in rows if not re.fullmatch(r"[\s|:\-]+", r)]
        # ("10^{-5}" reads "10-5" like the "10−5" of the PDF: the sign of an exponent is not the sign of a number)
        mine = _numbers(re.sub(r"(?<!\\)\$|\\[a-zA-Z]+", " ", re.sub(r"[\^_{}]", "", " ".join(body))))
        if len(mine) < 6 or not page_numbers:
            continue
        have = Counter(mine)
        page = max(page_numbers, key=lambda n: sum((Counter(page_numbers[n]) & have).values()))
        theirs = page_numbers[page]
        if sum((Counter(theirs) & have).values()) < 0.5 * len(mine):
            out.append(Finding("tables", "not-found", "warning", md=f"{len(mine)} numbers", line=start))
            continue
        ops = [o for o in difflib.SequenceMatcher(None, mine, theirs, autojunk=False).get_opcodes() if o[0] != "equal"]
        while ops and ops[0][0] == "insert":
            ops = ops[1:]
        while ops and ops[-1][0] == "insert":
            ops = ops[:-1]
        absent = have - Counter(theirs)         # numbers of the table that the page does not have at all
        unplaced: Counter = Counter()           # numbers of the table not found where the page has them
        for tag, a1, a2, b1, b2 in ops:
            a, b = mine[a1:a2], theirs[b1:b2]
            if tag == "replace" and len(a) == len(b) <= 3 and all(absent[x] for x in a):
                if all(x.lstrip("-") == y.lstrip("-") for x, y in zip(a, b)):
                    # only the sign: a minus OCR lost; in a .md from LaTeX, a hyphen read as a sign ("44-15=29")
                    out.append(Finding("tables", "sign", "info" if md.latex else "warning", " ".join(a), " ".join(b),
                                       start, page))
                else:
                    # one number where the PDF has another: "3.781" for "3,781", a digit read wrong
                    out.append(Finding("tables", "number", "error", " ".join(a), " ".join(b), start, page))
                absent.subtract(a)
            else:
                unplaced.update(a)
        gone = Counter({k: min(n, absent[k]) for k, n in unplaced.items() if absent[k] > 0})
        if gone:
            out.append(Finding("tables", "only-md", "warning", " ".join(sorted(gone.elements())[:14]), "", start, page))
        # a number that is on the page, elsewhere: the table was read in another order (by columns, a header moved)
        moved = unplaced - gone
        if moved:
            out.append(Finding("tables", "order", "info", " ".join(sorted(moved.elements())[:14]), "", start, page))
    return out


# ---------------------------------------------------------------------------------------------------------------
# inline formulas and operators
# ---------------------------------------------------------------------------------------------------------------

def _alnum(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text)


def _math_alnum(tex: str) -> str:
    """The letters and digits a formula prints: command names are not letters of the formula, except those of the
    operators that print their own name (``\\log``). (Each other command becomes a blank: in "\\sim\\mathcal U"
    the U must not end up as part of a name.)"""
    tex = _NAMED_OPERATOR.sub(lambda m: " " + m.group(1) + " ", tex)
    return _alnum(re.sub(r"\\[A-Za-z]+", " ", tex))


_NAMED_OPERATOR = re.compile(r"\\(log|ln|lg|exp|sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|arcsin|arccos|arctan|max|min|sup"
                             r"|inf|lim|limsup|liminf|arg|det|dim|ker|gcd|deg|hom|Pr|mod)(?![a-zA-Z])")


def _pdf_alnum(pdf: PdfText) -> tuple[str, list[int], str]:
    """(letters and digits of the PDF, index of each in the raw text, the raw text)."""
    raw = "\n".join(line for _, line in pdf.lines())
    index = [k for k, ch in enumerate(raw) if ch.isascii() and ch.isalnum()]
    return "".join(raw[k] for k in index), index, raw


def _anchor(needle: str, haystack: str, size: int = 25) -> int:
    """Where ``needle`` starts in ``haystack``, found by its first stretch of ``size`` characters that occurs."""
    for k in range(0, max(1, len(needle) - size + 1), size):
        pos = haystack.find(needle[k:k + size])
        if pos >= 0:
            return pos - k
    return -1


def check_inline(md: MdDoc, pdf: PdfText) -> list[Finding]:
    """Each line with inline formulas is reduced to its letters and digits and aligned with the PDF: a
    difference that falls inside a formula is reported (a subscript read wrong, a symbol swapped for a letter)."""
    haystack, _, _ = _pdf_alnum(pdf)
    out: list[Finding] = []
    for line in md.of("prose"):
        if "$" not in line.text:
            continue
        text, spans = "", []
        for part in re.split(r"((?<!\\)\$(?:\\.|[^$\\])+\$)", strip_author_year(line.text) if md.latex else line.text):
            if part.startswith("$") and part.endswith("$") and len(part) > 2:
                start = len(text)
                text += _math_alnum(part[1:-1])
                spans.append((start, len(text), part))
            else:
                text += _alnum(re.sub(r"<[^>]+>", "", part))
        if not spans or len(text) < 30:
            continue
        pos = _anchor(text, haystack)
        if pos < 0:
            out.append(Finding("inline", "not-found", "info", md=line.text[:80], line=line.n))
            continue
        window = haystack[max(0, pos - 10):pos + len(text) + 60]
        found = []          # (formula, what the .md has, what the PDF has)
        for tag, a1, a2, b1, b2 in difflib.SequenceMatcher(None, text, window, autojunk=False).get_opcodes():
            if tag == "equal" or (tag == "insert" and (a2 == len(text) or a1 == 0)) or a2 - a1 > 12 or b2 - b1 > 12:
                continue        # (a long stretch is the alignment giving up, not a symbol read wrong)
            hit = [s for s in spans if (a1 < s[1] and a2 > s[0]) or (a1 == a2 and s[0] < a1 < s[1])]
            if hit and not (tag == "insert" and _font_artifact(window[b1:b2], hit[0][2])):
                found.append((hit[0][2], text[a1:a2], window[b1:b2]))
        # a sub- and a superscript print in either order ("x_0^b" is "xb0" in the PDF): the same characters gone
        # from one place of a formula and back in another are no difference
        for formula in dict.fromkeys(f[0] for f in found):
            mine = [f for f in found if f[0] == formula]
            if Counter("".join(f[1] for f in mine)) == Counter("".join(f[2] for f in mine)):
                continue
            out += [Finding("inline", "symbols", "warning", f"{a or '∅'}  in {formula[:70]}", b or "∅", line.n)
                    for _, a, b in mine]
    return out


# the letter the text layer has where a font of TeX without Unicode names draws a big operator or a wide accent
_FONT_LETTERS = {"P": r"\\sum", "Q": r"\\prod", "R": r"\\int", "b": r"\\(?:wide)?hat", "e": r"\\(?:wide)?tilde",
                 "S": r"\\bigcup", "T": r"\\bigcap", "L": r"\\bigoplus", "N": r"\\bigotimes", "p": r"\\sqrt"}


def _font_artifact(extra: str, formula: str) -> bool:
    return bool(extra) and all(ch in _FONT_LETTERS and re.search(_FONT_LETTERS[ch], formula) for ch in extra)


_OPERATORS = "−+=<>≤≥×"


def _md_operators(tex: str) -> Counter:
    tex = re.sub(r"\\(?:text[a-z]*|mathrm|operatorname)\s*\{[^{}]*\}", "", tex)
    c: Counter = Counter()
    c["−"] = tex.count("-")
    c["+"] = tex.count("+")
    c["="] = len(re.findall(r"(?<![<>!\\])=", tex))
    c["<"] = len(re.findall(r"<(?!=)", tex)) + len(re.findall(r"\\lt(?![a-zA-Z])", tex))
    c[">"] = len(re.findall(r">(?!=)", tex)) + len(re.findall(r"\\gt(?![a-zA-Z])", tex))
    c["≤"] = len(re.findall(r"\\leq?(?![a-zA-Z])|<=|≤", tex))
    c["≥"] = len(re.findall(r"\\geq?(?![a-zA-Z])|>=|≥", tex))
    c["×"] = len(re.findall(r"\\times(?![a-zA-Z])|×", tex))
    return c


def check_operators(md: MdDoc, pdf: PdfText) -> list[Finding]:
    """The operators of every line with formulas, counted in the .md and in the stretch of the PDF it matches.
    A minus sign the conversion lost shows as one "−" less. Noisy: a fraction bar or a hyphen in the PDF count
    too, so read each finding against the page."""
    haystack, index, raw = _pdf_alnum(pdf)
    out: list[Finding] = []
    for line in md.of("prose", "math"):
        if "$" not in line.text:
            continue
        text = ""
        mine: Counter = Counter()
        for part in re.split(r"((?<!\\)\$\$.+?\$\$|(?<!\\)\$(?:\\.|[^$\\])+\$)", line.text):
            if part.startswith("$") and len(part) > 2:
                tex = part.strip("$")
                tex = re.sub(r"\\tag\{[^{}]*\}|\\(?:begin|end)\{[^{}]*\}", "", tex)
                text += _math_alnum(tex)
                mine += _md_operators(tex)
            else:
                text += _alnum(re.sub(r"<[^>]+>", "", part))
                mine["−"] += part.count("−")
                mine["×"] += part.count("×")
        if len(text) < 8:
            continue
        pos = _anchor(text, haystack, 20)
        if pos < 0 or pos + len(text) > len(index):
            continue
        a, b = index[max(0, pos)], index[min(len(index) - 1, pos + len(text) - 1)] + 1
        theirs = Counter({k: raw[a:b].count(k) for k in _OPERATORS})
        theirs["−"] += raw[a:b].count("-") if line.kind == "math" else 0
        diff = {k: (mine[k], theirs[k]) for k in _OPERATORS if mine[k] != theirs[k]}
        if diff:
            # fewer minus signs than the PDF is what OCR does to a formula; the rest is mostly the stretch of
            # the PDF not being exactly that of the line
            lost_minus = "−" in diff and diff["−"][0] < diff["−"][1]
            out.append(Finding("operators", "minus" if lost_minus else "count", "warning" if lost_minus else "info",
                               " ".join(f"{k}{v[0]}" for k, v in diff.items()),
                               " ".join(f"{k}{v[1]}" for k, v in diff.items()), line.n))
    return out


# ---------------------------------------------------------------------------------------------------------------
# inventory
# ---------------------------------------------------------------------------------------------------------------

_EQUATION_AT_END = re.compile(r"\((\d{1,3}[a-z]?|[A-Z]\.\d+(?:\.\d+)*[a-z]?|\d{1,2}\.\d{1,3}[a-z]?)\)\s*$")
_EQUATION_AT_START = re.compile(r"\((\d{1,3}[a-z]?|[A-Z]\.\d+(?:\.\d+)*[a-z]?|\d{1,2}\.\d{1,3}[a-z]?)\)(?:\s|$)")
_PDF_CAPTION = re.compile(r"^\s*(Figure|Fig\.|Table|Algorithm)\s+([A-Z]?\.?\d+(?:\.\d+)*)\s*[:.|]")
_MD_CAPTION = re.compile(r"^\s*(?:>\s*)*(?:\*\*)?(Figura|Figure|Fig\.|Tabla|Table|Algoritmo|Algorithm)\s+([A-Z]?\.?\d+(?:\.\d+)*)\s*[:.|]")
_KIND = {"Figura": "figure", "Figure": "figure", "Fig.": "figure", "Tabla": "table", "Table": "table",
         "Algoritmo": "algorithm", "Algorithm": "algorithm"}


def _heading_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", normalise(text).lower())


def check_inventory(md: MdDoc, pdf: PdfText) -> list[Finding]:
    """What is numbered in one and not in the other: equation numbers (``\\tag{N}`` against a line of the PDF
    that ends in "(N)"), captions of figures, tables and algorithms, and the section titles of the PDF outline."""
    out: list[Finding] = []
    body = md.text()
    tags = re.findall(r"\\tag\{([^{}]*)\}", body)
    printed = {m.group(1) for _, line in pdf.lines() if (m := _EQUATION_AT_END.search(line.strip()))}
    # a class that numbers on the left (amsart, leqno) prints "(12) X = ..."; so does a list item, which is why
    # these only count as printed, not as equations that lack their tag
    on_the_left = {m.group(1) for _, line in pdf.lines() if (m := _EQUATION_AT_START.match(line.strip()))}
    simple = [t for t in tags if re.fullmatch(r"[A-Z0-9.]+[a-z]?", t)]
    for t in sorted(set(simple) - printed - on_the_left, key=simple.index):
        out.append(Finding("inventory", "equation-not-in-pdf", "error", md=f"\\tag{{{t}}}"))
    for t in sorted({t for t in simple if simple.count(t) > 1}, key=simple.index):
        out.append(Finding("inventory", "equation-repeated", "error", md=f"\\tag{{{t}}} x{simple.count(t)}"))
    plain = [p for p in printed if p.isdigit()]
    if plain and tags:
        # only the run 1..N the paper really numbers: a "(12)" that ends a sentence is not an equation
        top = max([int(t) for t in tags if t.isdigit()] or [0]) + 3
        absent = [str(n) for n in range(1, top + 1) if str(n) in printed and str(n) not in tags]
        if absent and len(absent) <= max(3, top // 2):
            out.append(Finding("inventory", "equation-without-tag", "warning", pdf="(" + "), (".join(absent[:30]) + ")"))
    whole_pdf = "\n".join(line for _, line in pdf.lines())
    mine: dict[str, list[str]] = defaultdict(list)
    for ln in md.of("prose"):
        m = _MD_CAPTION.match(ln.text)
        if m:
            mine[_KIND[m.group(1)]].append(m.group(2))
    theirs: dict[str, list[str]] = defaultdict(list)
    for _, line in pdf.lines():
        m = _PDF_CAPTION.match(line)
        if m and m.group(2) not in theirs[_KIND[m.group(1)]]:
            theirs[_KIND[m.group(1)]].append(m.group(2))
    for kind in ("figure", "table", "algorithm"):
        gone = [n for n in theirs[kind] if n not in mine[kind]]
        words_of = {"figure": "Figure|Fig\\.", "table": "Table", "algorithm": "Algorithm"}[kind]
        extra = [n for n in dict.fromkeys(mine[kind]) if n not in theirs[kind]
                 and not re.search(r"(?:" + words_of + r")\s+" + re.escape(n) + r"\s*[:.]", whole_pdf)]
        if gone and (mine[kind] or kind != "algorithm"):
            out.append(Finding("inventory", f"{kind}-not-in-md", "error", pdf=", ".join(gone)))
        if extra and theirs[kind]:
            out.append(Finding("inventory", f"{kind}-not-in-pdf", "warning", md=", ".join(extra)))
    if pdf.toc:
        headings = {_heading_key(re.sub(r"^#+\s+(?:[A-Z0-9]+(?:\.[0-9]+)*\.?\s+)?", "", ln.text)): ln for ln in md.of("heading")}
        for item in pdf.toc:
            key = _heading_key(item["title"])
            heading = headings.get(key)
            if not key:
                continue
            if heading is None:
                out.append(Finding("inventory", "section-not-in-md", "warning", pdf=item["title"], page=item.get("page")))
                continue
            shown = re.sub(r"^#+\s+(?:[A-Z0-9]+(?:\.[0-9]+)*\.?\s+)?", "", heading.text).strip()
            if shown.isupper() and not item["title"].isupper():
                out.append(Finding("inventory", "heading-case", "warning", shown, item["title"], heading.n,
                                   item.get("page")))
    return out


_RUN = {"prose": check_prose, "missing": check_missing, "tables": check_tables, "inline": check_inline,
        "operators": check_operators, "inventory": check_inventory}


def default_checks(md: MdDoc) -> tuple[str, ...]:
    """The checks that make sense for a .md: the formulas of one converted from LaTeX are the source itself, so
    reading them against the PDF (``inline``, ``operators``) only finds noise; those two are for OCR."""
    return tuple(c for c in CHECKS if c not in ("inline", "operators")) if md.latex else CHECKS


def run_checks(md: MdDoc, pdf: PdfText, only: tuple[str, ...] | None = None) -> list[Finding]:
    wanted = only or default_checks(md)
    out: list[Finding] = []
    for name in CHECKS:
        if name in wanted:
            out += _RUN[name](md, pdf)
    return out
