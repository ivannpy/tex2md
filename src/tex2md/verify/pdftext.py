"""The text layer of a PDF as plain data.

In a PDF compiled with LaTeX the text layer is exact (it is the text TeX typeset), which makes it the reference
a converted ``.md`` can be checked against. It is read with pypdfium2, which lives in marker's environment:
``read_pdf`` runs ``_dump.py`` there and everything else in this package works on the result, a ``PdfText``.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from tex2md.config import MARKER

_DUMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_dump.py")
HYPHEN = "\x02"         # pdfium's mark for a hyphen at the end of a line


def marker_python() -> list[str]:
    """The Python of marker's environment: its own interpreter when the environment exists, else through uv
    (which creates it)."""
    for exe in (os.path.join(MARKER, ".venv", "bin", "python"), os.path.join(MARKER, ".venv", "Scripts", "python.exe")):
        if os.path.exists(exe):
            return [exe]
    return ["uv", "run", "--project", MARKER, "python"]


def read_pdf(path: str) -> PdfText:
    if not os.path.isfile(path):
        raise SystemExit(f"no such PDF: {path}")
    try:
        p = subprocess.run(marker_python() + ["-I", _DUMP, os.path.abspath(path)], capture_output=True, text=True,
                           timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        raise SystemExit(f"cannot read the PDF (marker's environment, see `tex2md doctor`): {e}") from None
    if p.returncode != 0:
        raise SystemExit("cannot read the PDF: " + p.stderr.strip()[-600:])
    data = json.loads(p.stdout)
    return PdfText.from_raw(data["pages"], data.get("toc", []))


_ONLY_NUMBER = re.compile(r"\s*\d{1,4}\s*")


def _line_key(line: str) -> str:
    """A line without its digits: "Page 3 of 12" and "Page 4 of 12" are the same running head."""
    return re.sub(r"\d+", "#", " ".join(line.split()))


def running_lines(pages: list[list[str]]) -> set[str]:
    """Lines printed at the top or the bottom of most pages (running heads, "Under review as a conference paper",
    "Published as ..."), as ``_line_key`` forms."""
    if len(pages) < 4:
        return set()
    seen: Counter = Counter()
    for lines in pages:
        text = [ln for ln in lines if ln.strip()]
        seen.update({_line_key(ln) for ln in text[:2] + text[-2:] if len(ln.strip()) > 3})
    return {key for key, n in seen.items() if n >= max(3, 0.4 * len(pages))}


def normalise(text: str) -> str:
    """One spelling for the characters a PDF and a Markdown file write differently (ligatures, quotes)."""
    return unicodedata.normalize("NFKC", text).translate(_QUOTES)


_QUOTES = {ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"', 0xAD: None}


_WORD = re.compile(r"\d[\d.,]*\d|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def words(text: str) -> list[str]:
    """Words and numbers of some text. A number is one token with its separators ("3,781,803", "0.50005"): a
    point typed for a thousands comma is a difference. Hyphenated compounds are one word."""
    return _WORD.findall(normalise(text))


@dataclass
class PdfText:
    """Pages of a PDF as lists of lines, without what is not the paper's text: the line numbers of a review copy
    (a line that is only a number) and the running heads."""
    pages: list[list[str]]                       # lines of each page; a hyphen at a line end is still "\x02"
    toc: list[dict] = field(default_factory=list)       # [{level, title, page}] (level 0 = section)
    _vocabulary: Counter | None = field(default=None, repr=False)
    _parts: tuple | None = field(default=None, repr=False)

    @classmethod
    def from_raw(cls, raw_pages: list[str], toc: list[dict] | None = None) -> PdfText:
        pages = [[ln for ln in re.split(r"\r?\n", page) if not _ONLY_NUMBER.fullmatch(ln)] for page in raw_pages]
        heads = running_lines(pages)
        pages = [[ln for ln in lines if _line_key(ln) not in heads] for lines in pages]
        return cls(pages=pages, toc=list(toc or []))

    # ---- hyphens at line ends -------------------------------------------------------------------------------
    @property
    def vocabulary(self) -> Counter:
        """Every word of the document as it is written away from a line break (lower case)."""
        if self._vocabulary is None:
            text = "\n".join("\n".join(lines) for lines in self.pages)
            # the two halves of a word broken at a line end are not words of their own
            self._vocabulary = Counter(w.lower() for w in words(re.sub(r"\w+" + HYPHEN + r"\s*\w+", " ", text)))
        return self._vocabulary

    @property
    def _compounds(self) -> tuple[set[str], set[tuple[str, str]]]:
        """(every word and every part of a hyphenated word, the pairs of parts a hyphen joins), away from line
        breaks: "non-thinking-trained" gives the pairs (non, thinking) and (thinking, trained)."""
        if self._parts is None:
            parts: set[str] = set()
            pairs: set[tuple[str, str]] = set()
            for word in self.vocabulary:
                pieces = word.split("-")
                parts.update(pieces)
                pairs.update(zip(pieces, pieces[1:]))
            self._parts = (parts, pairs)
        return self._parts

    def join(self, first: str, second: str) -> tuple[str, bool]:
        """A word broken as ``first-`` / ``second`` at a line end: (how it is written, True when that is known).
        "on-" / "policy" is "on-policy" when the document writes it so elsewhere and never "onpolicy"; it is
        "distil" + "lation" when "distillation" is a word of the document. Otherwise TeX hyphenated a word
        (the common case): joined, but not known."""
        parts, pairs = self._compounds
        joined = (first + second).lower()
        if (first.lower(), second.lower()) in pairs and joined not in parts:
            return first + "-" + second, True
        if joined in parts:
            return first + second, True
        return first + second, False

    def broken_words(self):
        """(first, second) of every word broken at a line end."""
        for page in self.pages:
            for m in _BROKEN.finditer("\n".join(page)):
                yield m.group(1), m.group(2)

    def page_text(self, n: int, resolve: bool = True) -> str:
        """Text of page ``n`` (1-based) with its line-end hyphens resolved (or just removed)."""
        text = "\n".join(self.pages[n - 1])
        if not resolve:
            return text.replace(HYPHEN, "")
        return _BROKEN.sub(lambda m: self.join(m.group(1), m.group(2))[0], text).replace(HYPHEN, "")

    def word_stream(self) -> tuple[list[str], list[int], set[int]]:
        """(words, page of each word, positions of the words whose hyphen is a guess) for the whole document."""
        out: list[str] = []
        pages: list[int] = []
        unsure: set[int] = set()
        for n in range(1, len(self.pages) + 1):
            # (a hyphen the paper wrote, at the end of a line: "non-" / "thinking-trained" is one word)
            text = re.sub(r"(?<=\w)-\n(?=\w)", "-", "\n".join(self.pages[n - 1]))
            pieces: list[tuple[str, bool]] = []       # (text, True when it is a broken word joined by guess)
            pos = 0
            for m in _BROKEN.finditer(text):
                word, known = self.join(m.group(1), m.group(2))
                pieces += [(text[pos:m.start()], False), (word, not known)]
                pos = m.end()
            pieces.append((text[pos:], False))
            for piece, guessed in pieces:
                found = words(piece.replace(HYPHEN, ""))
                if guessed and found:
                    unsure.add(len(out) + len(found) - 1)
                out += found
                pages += [n] * len(found)
        return out, pages, unsure

    def lines(self):
        """(page, line) for every line, hyphen marks removed."""
        for n, page in enumerate(self.pages, 1):
            for line in page:
                yield n, line.replace(HYPHEN, "")


_BROKEN = re.compile(r"(\w+)" + HYPHEN + r"\s*(\w+)")
