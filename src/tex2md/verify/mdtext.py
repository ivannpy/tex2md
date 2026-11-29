"""A converted ``.md`` as the checks read it: its lines by kind, without the header this package writes.

Citations are a difference of format and never an error: the library keeps them as author-year ("(Nie et al.,
2025)", "Zhou et al. (2026)") even when the PDF numbers them ("[32]"). ``strip_author_year`` and
``strip_numeric`` take both forms out before a comparison.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_YEAR = r"(?:1[89]|20)\d\d[a-z]?"
# "(Ho et al., 2020; Song and Ermon, 2019)", "(see Vaswani, 2017, Section 3)", "(Zhang and Math-AI Team, 2024)"
_PARENTHETICAL = re.compile(r"\(([^()]{3,600})\)")
_ITEM = re.compile(r".*?[A-Z].*?,?\s" + _YEAR + r"(?:,\s*" + _YEAR + r")*(?:,[^;]{0,40})?", re.S)
# "Zhou et al. (2026)", "Song and Ermon (2019, 2020)", "Vaswani (2017)"
_TEXTUAL = re.compile(r"((?:[A-Z][\w'’-]+)(?:\s+et al\.|(?:\s+(?:and|&)\s+[A-Z][\w'’-]+)+)?)\s\(" + _YEAR
                      + r"(?:[,;]\s*" + _YEAR + r")*(?:,[^()]{0,40})?\)")
_NUMERIC = re.compile(r"\[\d+(?:\s*[,–-]\s*\d+)*\]")


def strip_author_year(text: str) -> str:
    """The text without its author-year citations: a parenthetical one goes, a textual one keeps its authors."""
    def parenthetical(m):
        items = [x.strip() for x in m.group(1).split(";")]
        return " " if all(_ITEM.fullmatch(x) for x in items) else m.group(0)
    return _TEXTUAL.sub(r"\1", _PARENTHETICAL.sub(parenthetical, text))


def strip_numeric(text: str) -> str:
    """The text without numeric citations ("[32]", "[3, 12–14]")."""
    return _NUMERIC.sub(" ", text)


def count_citations(text: str) -> tuple[int, int]:
    """(numeric, author-year) citations of some text: which style a PDF uses."""
    author_year = sum(1 for m in _PARENTHETICAL.finditer(text)
                      if all(_ITEM.fullmatch(x.strip()) for x in m.group(1).split(";")))
    return len(_NUMERIC.findall(text)), author_year + len(_TEXTUAL.findall(text))


@dataclass
class MdLine:
    n: int              # line of the file (1-based) where it starts
    kind: str           # prose | heading | table | math | code
    text: str           # (a display equation written over several lines is one "math" line)


@dataclass
class MdDoc:
    lines: list[MdLine] = field(default_factory=list)
    latex: bool = False                  # written by ``tex2md arxiv`` (else marker or JATS)
    references_at: int | None = None     # line of the "References" heading

    def of(self, *kinds: str) -> list[MdLine]:
        return [ln for ln in self.lines if ln.kind in kinds]

    def text(self, *kinds: str) -> str:
        return "\n".join(ln.text for ln in (self.of(*kinds) if kinds else self.lines))


_NOTE = re.compile(r"^> Convertido desde ")
_REFERENCES = re.compile(r"(?i)^#{1,6}\s+(?:\d+\.?\s+)?(?:references|bibliography)\s*$")
# the label this package puts in front of each entry of the bibliography: "Austin et al. (2021a). " or "[12]. "
_ENTRY_LABEL = re.compile(r"^(?:[^()\n]{1,160}\(" + _YEAR + r"\)|\\?\[\d+\\?\])\.\s+")
_CAPTION = re.compile(r"^(\s*(?:>\s*)*)\*\*(Figura|Tabla|Algoritmo|Listado)( [A-Z0-9.]+)?\.\*\*")
_CAPTION_WORD = {"Figura": "Figure", "Tabla": "Table", "Algoritmo": "Algorithm", "Listado": "Listing"}


def read_md(text: str) -> MdDoc:
    """Split a converted .md into lines by kind. The YAML front matter and the header written by this package
    (title, authors, the "Convertido desde ..." note) are not the paper's text and are left out."""
    lines = text.split("\n")
    start = 0
    if lines and lines[0].strip() == "---":
        start = next((i + 1 for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
    front = "\n".join(lines[:start])
    doc = MdDoc(latex='source: "arXiv LaTeX' in front)
    note = next((i for i in range(start, min(len(lines), start + 40)) if _NOTE.match(lines[i])), None)
    if note is not None:
        start = note + 1
        while start < len(lines) and lines[start].startswith(">"):
            start += 1
    i = start
    while i < len(lines):
        line, s = lines[i], lines[i].strip()
        if s.startswith("```"):
            fence = s[:3]
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith(fence):
                j += 1
            doc.lines.append(MdLine(i + 1, "code", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        if s.startswith("$$"):
            j = i
            if not (len(s) > 4 and s.endswith("$$")):
                j = i + 1
                while j < len(lines) and not lines[j].rstrip().endswith("$$"):
                    j += 1
            doc.lines.append(MdLine(i + 1, "math", " ".join(x.strip() for x in lines[i:j + 1])))
            i = j + 1
            continue
        if s.startswith("|"):
            doc.lines.append(MdLine(i + 1, "table", line))
        elif re.match(r"#{1,6}\s", s):
            if _REFERENCES.match(s) and doc.references_at is None:
                doc.references_at = i + 1
            doc.lines.append(MdLine(i + 1, "heading", line))
        elif s:
            doc.lines.append(MdLine(i + 1, "prose", line))
        i += 1
    return doc


def comparable(doc: MdDoc, line: MdLine, drop_citations: bool) -> str:
    """The text of a prose line as the PDF would print it: caption labels in English ("**Figura 2.**" is this
    package's own wording for "Figure 2:"), no bibliography label, and optionally no citations."""
    text = _CAPTION.sub(lambda m: m.group(1) + _CAPTION_WORD[m.group(2)] + (m.group(3) or ""), line.text)
    if doc.references_at and line.n > doc.references_at and doc.latex:
        text = _ENTRY_LABEL.sub("", text)
    return strip_author_year(text) if drop_citations else text


_INLINE_MATH = re.compile(r"(?<!\\)\$(?:\\.|[^$\\])+\$")


def prose_segments(text: str) -> list[str]:
    """The stretches of words of a prose line: inline formulas cut it, mark-up goes."""
    text = re.sub(r"\$\$.*?\$\$", "\x00", text)
    text = _INLINE_MATH.sub("\x00", text)
    text = _HTML_TAG.sub(" ", text)
    text = re.sub(r"\[\^[^\]\s]+\]:?", "\x00", text)          # a footnote mark: the PDF glues it to the word
    text = re.sub(r"\]\([^)\s]*\)", "]", text)                # the target of a link
    text = re.sub(r"\\([_*#$&%\[\]<>~^`|])", r"\1", text)     # Markdown escapes
    return text.split("\x00")


# (only real mark-up: "<think>" in a paper about reasoning models is text)
_HTML_TAG = re.compile(r"</?(?:br|sup|sub|b|i|u|em|strong|span|div|p|a|code|pre|small|mark)\b[^>\n]*>", re.I)
