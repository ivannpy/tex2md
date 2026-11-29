r"""Repairs to the Markdown marker writes that need no second run of marker (``tex2md fixmarker``).

Two kinds. Those that only read the text are part of ``tidy_marker``: equation numbers left outside their
formula, HTML in the prose, table columns that are empty in every row, a paragraph cut in two by a page break or
a float, captions set as headings. Those that need the PDF (``repair_with_pdf``) read its text layer and its
outline: the hyphen of a compound lost at a line end, and the section titles a small-caps template prints in
capitals.

Every repair leaves alone what is already right: running them on a repaired (or hand-corrected) file changes
nothing.
"""
from __future__ import annotations

import re

from tex2md.postprocess.markdown import math_spans

# ---------------------------------------------------------------------------------------------------------------
# equation numbers
# ---------------------------------------------------------------------------------------------------------------

_NUMBER = r"\d{1,3}[a-z]?|[A-Z]\.\d{1,3}[a-z]?"
_NUMBER_LINE = re.compile(r"\s*\((" + _NUMBER + r")\)\s*")
_NUMBER_BLOCK = re.compile(r"\s*\$\$\s*\((" + _NUMBER + r")\)\s*\$\$\s*")
# "... = 0. (22)$$", "..., \qquad (24)$$": the number typed inside the formula, after a blank
_NUMBER_INSIDE = re.compile(r"(?:\s|\\q?quad)+\((" + _NUMBER + r")\)\s*\$\$\s*$")


def equation_tags(body: str) -> str:
    r"""The number of a display equation goes into it as ``\tag{N}``: marker leaves it on a line of its own
    after the block ("(7)"), as a block of its own ("$$(21)$$") or at the end of the formula ("... (22)$$").
    Outside the formula no viewer aligns it, and a search for "(7)" finds a paragraph instead of the equation."""
    lines = body.split("\n")
    out: list[str] = []
    for line in lines:
        m = _NUMBER_LINE.fullmatch(line) or _NUMBER_BLOCK.fullmatch(line)
        if m:
            k = len(out) - 1
            while k >= 0 and not out[k].strip():
                k -= 1
            if k >= 0 and out[k].rstrip().endswith("$$") and out[k].strip() != "$$" and "\\tag" not in _block(out, k):
                out[k] = out[k].rstrip()[:-2].rstrip() + " \\tag{" + m.group(1) + "}$$"
                del out[k + 1:]
                continue
        out.append(line)
    for k, line in enumerate(out):
        m = _NUMBER_INSIDE.search(line)
        if m and "\\tag" not in _block(out, k) and _closes_block(out, k):
            out[k] = line[:m.start()] + " \\tag{" + m.group(1) + "}$$"
    return "\n".join(out)


def _block(lines: list[str], last: int) -> str:
    """The display block that ends at line ``last``."""
    first = last
    while first > 0 and not lines[first].lstrip().startswith("$$"):
        first -= 1
    return "\n".join(lines[first:last + 1])


def _closes_block(lines: list[str], k: int) -> bool:
    """True when the ``$$`` at the end of line ``k`` closes a display block (one that opens at the start of a line)."""
    text = "\n".join(lines[:k + 1])
    return any(end == len(text.rstrip()) and display and (start == 0 or text[start - 1] == "\n")
               for start, end, display in math_spans(text))


# ---------------------------------------------------------------------------------------------------------------
# HTML in the prose
# ---------------------------------------------------------------------------------------------------------------

_HTML = frozenset([
    "a", "abbr", "b", "blockquote", "br", "caption", "code", "col", "colgroup", "dd", "del", "details", "div", "dl",
    "dt", "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img", "ins", "kbd", "li", "mark", "math", "ol", "p",
    "pre", "q", "s", "small", "span", "strike", "strong", "sub", "summary", "sup", "table", "tbody", "td", "tfoot",
    "th", "thead", "tr", "u", "ul"])
_TAG = re.compile(r"</?([A-Za-z][A-Za-z0-9+_.:-]*)>")
_INLINE_CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)")
_SUP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SUB = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")


def _script(m: re.Match) -> str:
    """``<sup>x</sup>`` / ``<sub>x</sub>``: Unicode when every character has a raised or lowered form, a formula
    otherwise."""
    tag, x = m.group(1), m.group(2)
    table, mark = (_SUP, "^") if tag == "sup" else (_SUB, "_")
    if tag == "sup" and re.fullmatch(r"\d{1,3}\.", x):
        x = x[:-1]                      # the mark of a footnote written "1."
    plain = x.translate(table)
    if x and all(c != o for c, o in zip(plain, x)):
        return plain
    if not x or re.search(r"[$\\{}]", x):
        return m.group(0)
    if re.fullmatch(r"[\d\s,.+*-]+", x):
        return "$" + mark + "{" + x + "}$"      # the marks of the affiliations: "1,2"
    return "$" + mark + "{\\text{" + x + "}}$"


def _outside_code_and_math(line: str, fix) -> str:
    """Apply ``fix`` to the stretches of a line that are neither inline code nor a formula."""
    spans = [(m.start(), m.end()) for m in _INLINE_CODE.finditer(line)]
    spans += [(s, e) for s, e, _ in math_spans(line) if not any(a <= s < b for a, b in spans)]
    out, pos = [], 0
    for s, e in sorted(spans):
        if s < pos:
            continue
        out.append(fix(line[pos:s]) + line[s:e])
        pos = e
    out.append(fix(line[pos:]))
    return "".join(out)


def _prose_html(text: str) -> str:
    # a power of a number is a formula ("10<sup>-5</sup>" -> $10^{-5}$); a footnote mark stands apart from its text
    text = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)<sup>([-+−]?\d+)</sup>", r"$\1^{\2}$", text)
    text = re.sub(r"^(<sup>\d{1,3}</sup>)(?=[^\s<])", r"\1 ", text)
    text = re.sub(r"<(su[pb])>([^<]*)</\1>", _script, text)
    text = re.sub(r"<code>(.*?)</code>", lambda m: "`" + m.group(1) + "`", text)
    text = re.sub(r"<(b|strong)>(.*?)</\1>", r"**\2**", text)
    text = re.sub(r"<(i|em)>(.*?)</\1>", r"*\2*", text)
    text = re.sub(r"</?u>", "", text)
    return pseudo_tags(text)


def pseudo_tags(text: str) -> str:
    """What looks like a tag and is not HTML is text of the paper (``<think>``, ``<mask>``, ``<U+C30D>``): in a
    code span, or a viewer hides it."""
    return _TAG.sub(lambda m: m.group(0) if m.group(1).lower() in _HTML else "`" + m.group(0) + "`", text)


def prose_html(body: str) -> str:
    """HTML outside tables and code: ``<sup>1</sup>`` -> ¹, ``<code>x</code>`` -> a code span, ``<b>``/``<i>`` ->
    Markdown, and a pseudo-tag the paper writes about (``<think>``, ``<mask>``) in a code span, so that it shows.
    (Table rows are done by ``tidy_marker``; a ``<br>`` is how a table cell breaks a line.)"""
    out, fenced = [], False
    for line in body.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and "<" in line and not line.startswith("|"):
            line = _outside_code_and_math(line, _prose_html)
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------

def _cells(row: str) -> list[str]:
    return re.split(r"(?<!\\)\|", row.strip())[1:-1]


def drop_empty_columns(body: str) -> str:
    """Columns that are empty in every row of a table (marker reads a ruled gap between two columns as a
    column) go."""
    lines = body.split("\n")
    out, i = [], 0
    while i < len(lines):
        if not lines[i].startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        rows = [_cells(r) for r in lines[i:j]]
        width = max(len(r) for r in rows)
        keep = [k for k in range(width)
                if any(k < len(r) and r[k].strip() and not re.fullmatch(r":?-+:?", r[k].strip()) for r in rows)]
        if 0 < len(keep) < width and all(len(r) == width for r in rows):
            out += ["|" + "|".join(r[k] for k in keep) + "|" for r in rows]
        else:
            out += lines[i:j]
        i = j
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------
# paragraphs
# ---------------------------------------------------------------------------------------------------------------

_CAPTION = re.compile(r"(?:\*\*)?(?:Figure|Fig\.|Table|Algorithm|Listing)\s+[A-Z]?\.?\d+(?:\.\d+)*[:.]")
_LIST_ITEM = re.compile(r"\s*(?:[-*+•]|\(?(?:\d+|[a-zA-Z]|[ivx]+)[.)])\s")


def _is_prose(par: str) -> bool:
    s = par.strip()
    return bool(s) and "\n" not in s and not s.startswith(("#", "|", "$$", "```", ">", "<", "[^")) \
        and not _CAPTION.match(s) and not _LIST_ITEM.match(s) and not re.fullmatch(r"\*\*.+\*\*", s)


def _is_float(par: str) -> bool:
    s = par.strip()
    return bool(_CAPTION.match(s)) or all(ln.startswith("|") for ln in s.split("\n"))


def join_split_paragraphs(body: str) -> str:
    """A paragraph that stops in the middle of a sentence and goes on, in lower case, in the next one (a page
    break) or after the caption or table that marker put in between: one paragraph again, the float after it.
    A word cut at the break ("one-" / "step generators") is joined at its hyphen."""
    lead = body[:len(body) - len(body.lstrip("\n"))]        # (the blank lines at both ends are not ours to change)
    tail_blank = body[len(body.rstrip("\n")):]
    pars = re.split(r"\n{2,}", body.strip("\n"))
    if len(pars) < 2:
        return body
    known = {w.lower() for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", body)}
    count = len(pars)
    i = 0
    while i < len(pars):
        par = pars[i]
        # a paragraph with a whole sentence in it that stops at a letter or a comma (a title page line has no
        # sentence; "et al." and the like end in a point)
        if _is_prose(par) and len(par) >= 60 and re.search(r"[A-Za-z,;]-?$", par.rstrip()) \
                and re.search(r"[.!?][\"”)]?\s", par):
            j = i + 1
            while j < len(pars) and _is_float(pars[j]):
                j += 1
            nxt = pars[j].lstrip() if j < len(pars) else ""
            if j - i <= 4 and _is_prose(nxt) and len(nxt) >= 20 and re.match(r"[a-z]", nxt) \
                    and not re.match(r"(?:https?:|www\.|doi:|arxiv:)", nxt, re.I):
                head = par.rstrip()
                if head.endswith("-"):
                    # a word cut at the break: one word when the text writes it so elsewhere ("perfor-" /
                    # "mance"), else the hyphen is kept ("one-" / "step generators")
                    first = re.search(r"[A-Za-z]+-$", head)
                    second = re.match(r"[a-z]+", nxt)
                    if first and second and (first.group(0)[:-1] + second.group(0)).lower() in known:
                        head = head[:-1]
                    joined = head + nxt
                else:
                    joined = head + " " + nxt
                # the floats go after the paragraph, which is looked at again: it may be cut once more
                pars[i:j + 1] = [joined] + pars[i + 1:j]
                continue
        i += 1
    if len(pars) == count:
        return body                 # nothing joined: the text stays byte for byte
    return lead + "\n\n".join(pars) + tail_blank


# ---------------------------------------------------------------------------------------------------------------
# headings that are not sections
# ---------------------------------------------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def caption_headings(body: str) -> str:
    """A heading that is the title of a float ("#### Algorithm 1: Training cycle") is a bold line, and
    "# Anonymous authors" (the author line of a paper under review) a plain one."""
    out = []
    for line in body.split("\n"):
        m = _HEADING.match(line)
        if m and _CAPTION.match(m.group(2)):
            line = "**" + re.sub(r"\*\*", "", m.group(2)) + "**"
        elif m and re.fullmatch(r"(?i)anonymous authors?\.?", m.group(2)):
            line = m.group(2)
        out.append(line)
    return "\n".join(out)


_FENCED = re.compile(r"(?ms)^(```+)[^\n]*\n.*?^\1[ \t]*$")


def _outside_fences(body: str, fix) -> str:
    """Apply ``fix`` to the text between the fenced code blocks: nothing inside a listing is Markdown."""
    out, pos = [], 0
    for m in _FENCED.finditer(body):
        out.append(fix(body[pos:m.start()]) + m.group(0))
        pos = m.end()
    out.append(fix(body[pos:]))
    return "".join(out)


def text_repairs(body: str) -> str:
    """The repairs that only need the text, in order (a number goes into its formula before paragraphs are joined)."""
    return _outside_fences(body, lambda text: join_split_paragraphs(
        drop_empty_columns(prose_html(caption_headings(equation_tags(text))))))


# ---------------------------------------------------------------------------------------------------------------
# with the PDF
# ---------------------------------------------------------------------------------------------------------------

def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


_NUMBERED = re.compile(r"^((?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?)\s+(.*)$")
_FRONT_NAMES = ("abstract", "references", "bibliography", "acknowledgments", "acknowledgements", "appendix")


def headings_from_outline(body: str, toc: list[dict]) -> str:
    """Headings printed in capitals because the template sets them in small caps take the title and the level the
    outline of the PDF gives them ("# 2 BACKGROUND AND RELATED WORK" -> "# 2 Background and Related Work",
    "#### B PRACTICAL RECIPE" -> "# B Practical Recipe"). Only headings in capitals are touched."""
    titles: dict[str, tuple[str, int]] = {}
    for item in toc:
        title = re.sub(r"^(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s+", "", item.get("title", "").strip())
        if _key(title) and not title.isupper():
            titles.setdefault(_key(title), (title, int(item.get("level", 0))))
    if not titles:
        return body
    lines = body.split("\n")
    renamed = 0
    for k, line in enumerate(lines):
        m = _HEADING.match(line)
        if not m:
            continue
        num = _NUMBERED.match(m.group(2))
        number, text = (num.group(1) + " ", num.group(2)) if num else ("", m.group(2))
        letters = re.sub(r"[^A-Za-z]", "", text)
        if len(letters) < 3 or not letters.isupper() or _key(text) not in titles:
            continue
        title, level = titles[_key(text)]
        lines[k] = "#" * min(level + 1, 6) + " " + number + title
        renamed += 1
    if renamed >= 3:        # a small-caps template: its unnumbered front and back matter is in capitals too
        for k, line in enumerate(lines):
            m = _HEADING.match(line)
            if m and m.group(2).isupper() and m.group(2).lower() in _FRONT_NAMES:
                lines[k] = m.group(1) + " " + m.group(2).capitalize()
    return "\n".join(lines)


def restore_hyphens(body: str, pdf) -> str:
    """Compounds that lost their hyphen where the PDF breaks the line ("fresh on-" / "policy samples" came out as
    "onpolicy"). A word is repaired only when the PDF settles it: it prints the two halves with a hyphen away
    from any line break, and never as one word. A word TeX hyphenated ("distil-" / "lation") is one word."""
    wanted: dict[str, str] = {}
    for first, second in pdf.broken_words():
        word, known = pdf.join(first, second)
        if known and "-" in word:
            wanted.setdefault((first + second).lower(), (first + "-" + second).lower())
    if not wanted:
        return body
    pattern = re.compile(r"(?<![\w-])(?:[\w]+-)*(" + "|".join(sorted(map(re.escape, wanted), key=len, reverse=True))
                         + r")(?:-[\w]+)*(?![\w])", re.I)

    def fix(m: re.Match) -> str:
        whole, joined = m.group(0), m.group(1)
        hyphenated = wanted[joined.lower()]
        cut = hyphenated.index("-")
        return whole.replace(joined, joined[:cut] + "-" + joined[cut:])
    out, fenced = [], False
    for line in body.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and not line.startswith(("|", "#")):
            line = _outside_code_and_math(line, lambda text: pattern.sub(fix, text))
        out.append(line)
    return "\n".join(out)


def repair_with_pdf(body: str, pdf) -> str:
    """The repairs that read the PDF (a ``tex2md.verify.pdftext.PdfText``): hyphens of compounds, section titles."""
    return headings_from_outline(restore_hyphens(body, pdf), pdf.toc)
