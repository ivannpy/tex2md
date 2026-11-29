"""Number every numbered equation: give the ones without ``\\label`` a label of our own *before* compiling.

LaTeX writes the number of each labelled equation to the .aux, nothing else. Unlabelled equations are
numbered too, so their numbers would be lost. ``label_numbered_equations`` adds ``\\label{tex2md-eq-N}``
to every numbered equation (and every numbered row of an ``align``); the .aux then carries all the
numbers and ``filters/lib/equations.lua`` turns the labels into ``\\tag{number}``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from tex2md.util.tex import balanced_end, protected_spans, span_at

SINGLE = ("equation", "multline")                       # one number for the whole environment
MULTI = ("align", "gather", "flalign", "alignat", "eqnarray")   # one number per row
NUMBERED = "|".join(SINGLE + MULTI)

# every display amsmath sets, numbered or not: a label left pending is taken by the next one of them
_DISPLAY = re.compile(r"\\begin\{(" + NUMBERED + r")(\*)?\}(\{\d+\})?|(?<!\\)\\\[")
_ROW_END = re.compile(r"\\\\\*?(?:\[[^\]]*\])?")
_UNNUMBERED = re.compile(r"\\(?:nonumber|notag)\b")
_LABEL = re.compile(r"\\label\b")
_LABEL_ARG = re.compile(r"\\label\s*\{[^{}]*\}")
_HELD = "\x00tex2md-label-%d\x00"         # stands where a pending label was until its equation is known


def _split_rows(body: str) -> list[tuple[int, int]]:
    """Where the rows of an alignment environment end: (start, end) of each ``\\\\`` outside nested groups
    (with its optional ``*`` / ``[..]``), then the end of the body."""
    cuts: list[tuple[int, int]] = []
    depth, i = 0, 0
    while i < len(body):
        c = body[i]
        if c == "\\" and body[i + 1:i + 2] == "\\" and depth == 0:
            m = _ROW_END.match(body, i)
            end = m.end() if m else i + 2
            cuts.append((i, end))
            i = end
            continue
        if c == "\\":
            m = re.compile(r"\\(begin|end)\{[^}]*\}").match(body, i)
            if m:
                depth += 1 if m.group(1) == "begin" else -1
                i = m.end()
                continue
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    cuts.append((len(body), len(body)))
    return cuts


def _blank_comments(text: str) -> str:
    """The text with every TeX comment overwritten by blanks (same length): what TeX itself reads."""
    return re.sub(r"(?<!\\)%[^\n]*", lambda m: " " * len(m.group(0)), text)


_IN_DEFINITION = re.compile(r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand|[gex]?def|newenvironment)"
                            r"(?![a-zA-Z@])")


_DEFINES = re.compile(r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand)\*?\s*\{?\s*\\([A-Za-z]+)(?![A-Za-z@])\s*\}?"
                      r"\s*(?:\[[^\]]*\]\s*)*(?=\{)|\\[gex]?def\s*\\([A-Za-z]+)(?![A-Za-z@])[^{}\n]*(?=\{)")
_TAG = r"\\tag(?![A-Za-z@])"


def tagging_macros(text: str) -> set[str]:
    r"""The macros a paper defines to number a row by hand, such as
    ``\newcommand\numberthis{\addtocounter{equation}{1}\tag{\theequation}}``: a row that uses one has a number
    of its own, also in ``align*``, and its ``\label`` is the label of that number."""
    seen, names = _blank_comments(text), set()
    for m in _DEFINES.finditer(seen):
        end = balanced_end(seen, m.end())
        if end > 0 and re.search(_TAG, seen[m.end():end]):
            names.add(m.group(1) or m.group(2))
    return names


def label_numbered_equations(text: str, prefix: str = "tex2md-eq", start: int = 1,
                             pending_labels: bool = True, tagging: Iterable[str] = ()) -> tuple[str, int]:
    r"""Return (text with labels, next free counter). Comments are not read: a commented-out ``\begin{align}``
    is no environment, and a ``\\`` or a ``\label`` inside a comment is neither a row end nor a label.

    amsmath keeps the ``\label`` of a row it does not number (``\nonumber``, ``align*``) and gives it to the
    next numbered row of an alignment: ``\ref`` then prints the number of that row (checked with TeX Live 2026;
    an ``equation`` or ``\[ \]`` in between discards the label, and the reference prints ??). A label of ours on
    that row would make amsmath drop the author's ("Multiple \label's ... will be lost") and the reference
    print ?? where the PDF has a number. So the row that takes a pending label gets none of ours, and the
    author's label is moved onto it: LaTeX numbers it the same, and the ``\tag`` lands on the row the PDF numbers.

    ``pending_labels=False`` leaves the author's labels where they are: with ``autonum`` or mathtools'
    ``showonlyrefs`` a row is numbered because it carries a label that is cited, and moving one would number
    another equation (``uno2026``).

    ``tagging`` names the macros of the paper that hide a ``\tag`` (see ``tagging_macros``): they are read as
    ``\tag``, so the label next to one is not taken for a pending one (``kingma2014vae``)."""
    seen = _blank_comments(text)      # same offsets as ``text``
    tags = "|".join(["tag", *sorted(map(re.escape, set(tagging)))])
    tag = re.compile(r"\\(?:" + tags + r")\b")
    own = re.compile(r"\\(?:label|" + tags + r")\b")                    # a number or a label of the author's
    blocker = re.compile(r"\\(?:label|notag|nonumber|" + tags + r")\b")
    verbatim = protected_spans(text, math=False)
    out: list[str] = []
    pos, n = 0, start
    held: list[str] = []              # what goes where each pending label was: the label again, or nothing
    pending: int | None = None        # index in ``held`` of the author's label that waits for the next display

    def hold(body: str, visible: str) -> tuple[str, int | None]:
        """Take the only ``\\label{..}`` of an unnumbered row (or starred environment) out of ``body``, leaving a
        mark where it was. Returns (body, index of the label) or (body, None) when there is not exactly one."""
        found = list(_LABEL_ARG.finditer(visible))
        if len(found) != 1:
            return body, None
        a, b = found[0].span()
        held.append(body[a:b])
        return body[:a] + _HELD % (len(held) - 1) + body[b:], len(held) - 1

    def take() -> str:
        """The pending label, to be written on the equation that numbers it."""
        nonlocal pending
        label, held[pending] = held[pending], ""        # type: ignore[index]
        pending = None
        return label

    def finish() -> tuple[str, int]:
        done = "".join(out)
        # a label that stood on a line of its own and has moved takes its line with it: an empty line inside an
        # alignment is a paragraph break, which TeX does not accept there
        done = re.sub(r"(?m)^[ \t]*\x00tex2md-label-(\d+)\x00[ \t]*\n",
                      lambda k: k.group(0) if held[int(k.group(1))] else "", done)
        return re.sub(r"\x00tex2md-label-(\d+)\x00", lambda k: held[int(k.group(1))], done), n

    while True:
        m = _DISPLAY.search(seen, pos)
        if not m:
            out.append(text[pos:])
            return finish()
        if not m.group(1):            # \[ ... \]: a pending label is discarded here
            pending = None
            out.append(text[pos:m.end()])
            pos = m.end()
            continue
        env, starred = m.group(1), bool(m.group(2))
        end = re.compile(r"\\end\{" + env + (r"\*" if starred else "") + r"\}").search(seen, m.end())
        if not end:
            out.append(text[pos:])
            return finish()
        line = seen[seen.rfind("\n", 0, m.start()) + 1:m.start()]
        if span_at(verbatim, m.start()) or _IN_DEFINITION.search(line):
            # LaTeX shown as an example in a listing, or the body of a macro (\newcommand{\be}{\begin{equation}}
            # with \ee = \end{equation}: a label put there is repeated in every equation and amsmath drops the
            # author's own ones, "Multiple \label's")
            out.append(text[pos:end.start()])
            pos = end.start()
            continue
        body, visible = text[m.end():end.start()], seen[m.end():end.start()]
        if starred:
            # align* and the like number nothing, so a label in them is left pending; equation* discards one
            if env in SINGLE:
                pending = None
            elif pending_labels and _LABEL.search(visible) and not tag.search(visible):
                body, pending = hold(body, visible)
        elif env in SINGLE:
            pending = None            # an equation discards a pending label: it never gets a number
            if not blocker.search(visible):
                body += f"\\label{{{prefix}-{n}}}"
                n += 1
        else:
            # (with an author's label and a \nonumber in the same environment amsmath moves the label around:
            # none of ours there, as before)
            hands_off = bool(own.search(visible)) and bool(_UNNUMBERED.search(visible))
            parts, row_start = [], 0
            for cut, after in _split_rows(visible):
                content, row = body[row_start:cut], visible[row_start:cut]
                # (a row never ends inside a comment: the cut was found in the text without comments)
                if row.strip():
                    if _UNNUMBERED.search(row):
                        if pending_labels and _LABEL.search(row):
                            content, pending = hold(content, row)
                    elif pending is not None:
                        if own.search(row):
                            pending = None
                        else:
                            content += take()               # the pending label takes the number of this row
                    elif not hands_off and not blocker.search(row):
                        content += f"\\label{{{prefix}-{n}}}"
                        n += 1
                parts.append(content + body[cut:after])
                row_start = after
            body = "".join(parts)
        out.append(text[pos:m.end()] + body)
        pos = end.start()
