r"""cleveref as the paper set it up: what ``\cref`` and ``\Cref`` print in front of a number.

The PDF says "Fig. 2", "section 3" or "§3" depending on the options the package was loaded with
(``capitalise``, ``noabbrev``) and on the paper's own ``\crefname`` / ``\Crefname`` / ``\crefformat``. The
defaults and the rules below are those of ``cleveref.sty`` (English): the type of every label comes from the
``.aux`` (``build.aux.parse_aux``), the words from here.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from tex2md.util.io import read
from tex2md.util.tex import group, skip_ws, strip_comments

# type -> (abbreviated singular, plural, spelled-out singular, plural). Only equation and figure are abbreviated.
_DEFAULTS = {
    "equation": ("eq.", "eqs.", "equation", "equations"),
    "figure": ("fig.", "figs.", "figure", "figures"),
    "table": ("table", "tables"), "page": ("page", "pages"), "part": ("part", "parts"),
    "chapter": ("chapter", "chapters"), "section": ("section", "sections"),
    "appendix": ("appendix", "appendices"), "enumi": ("item", "items"), "footnote": ("footnote", "footnotes"),
    "theorem": ("theorem", "theorems"), "lemma": ("lemma", "lemmas"), "corollary": ("corollary", "corollaries"),
    "proposition": ("proposition", "propositions"), "definition": ("definition", "definitions"),
    "result": ("result", "results"), "example": ("example", "examples"), "remark": ("remark", "remarks"),
    "note": ("note", "notes"), "algorithm": ("algorithm", "algorithms"), "listing": ("listing", "listings"),
    "line": ("line", "lines"),
}
# a type without words of its own uses those of its parent (\@crefcopyformats, and the aliases cleveref sets for
# algorithmic, algorithm2e and listings); the last row is not cleveref's: types only hyperref's anchors name
_PARENT = {
    "subsection": "section", "subsubsection": "subsection", "subappendix": "appendix",
    "subsubappendix": "subappendix", "subsubsubappendix": "subsubappendix", "subfigure": "figure",
    "subtable": "table", "subequation": "equation", "enumii": "enumi", "enumiii": "enumii", "enumiv": "enumiii",
    "enumv": "enumiv", "algocf": "algorithm", "algocfline": "line", "AlgoLine": "line", "ALG@line": "line",
    "ALC@line": "line", "ALC@unique": "line", "lstlisting": "listing", "lstnumber": "line",
    "IEEEsubequation": "subequation",
    "paragraph": "subsubsection", "subparagraph": "paragraph", "AMS": "equation", "align": "equation",
    "parentequation": "equation", "Item": "enumi",
}
_CONJUNCTIONS = {"range": " to~", "pair": " and~", "middle": ", ", "last": " and~",
                 "pairgroup": " and~", "middlegroup": ", ", "lastgroup": ", and~"}

_LOAD = re.compile(r"\\(?:usepackage|RequirePackage)\s*(?:\[([^\]]*)\])?\s*\{([^{}]*)\}")
_PASSED = re.compile(r"\\PassOptionsToPackage\s*\{([^{}]*)\}\s*\{\s*cleveref\s*\}")
# command -> (number of arguments, where it is kept)
_COMMANDS = {
    "crefname": (3, "names"), "Crefname": (3, "cap_names"), "crefformat": (2, "formats"),
    "Crefformat": (2, "cap_formats"), "creflabelformat": (2, "label_formats"),
    "crefmultiformat": (5, "multi_formats"), "Crefmultiformat": (5, "cap_multi_formats"),
    "crefrangeformat": (2, "range_formats"), "Crefrangeformat": (2, "cap_range_formats"),
    "crefdefaultlabelformat": (1, "default_label"),
}
_SETUP = re.compile(r"\\(" + "|".join(sorted(_COMMANDS, key=len, reverse=True)) + r")(?![a-zA-Z@])\s*")
_CONJUNCTION = re.compile(r"\\(?:(?:re)?newcommand\*?\s*\{?|def\s*)\\cref(range|pair|middle|last|pairgroup|middlegroup"
                          r"|lastgroup)conjunction\}?\s*(?=\{)")


@dataclass
class Cleveref:
    loaded: bool = False
    capitalise: bool = False
    abbrev: bool = True
    sort: bool = True
    compress: bool = True
    names: dict[str, tuple] = field(default_factory=dict)             # \crefname{type}{singular}{plural}
    cap_names: dict[str, tuple] = field(default_factory=dict)         # \Crefname
    formats: dict[str, tuple] = field(default_factory=dict)           # \crefformat{type}{..#2#1#3..}
    cap_formats: dict[str, tuple] = field(default_factory=dict)       # \Crefformat
    label_formats: dict[str, tuple] = field(default_factory=dict)     # \creflabelformat{type}{(#2#1#3)}
    multi_formats: dict[str, tuple] = field(default_factory=dict)     # \crefmultiformat{type}{first}{second}{middle}{last}
    cap_multi_formats: dict[str, tuple] = field(default_factory=dict)
    range_formats: dict[str, tuple] = field(default_factory=dict)     # \crefrangeformat{type}{..#3#1#4 to #5#2#6..}
    cap_range_formats: dict[str, tuple] = field(default_factory=dict)
    default_label: str = "#2#1#3"                                     # \crefdefaultlabelformat
    conjunctions: dict[str, str] = field(default_factory=lambda: dict(_CONJUNCTIONS))

    # ---- the words ------------------------------------------------------------------------------------------
    def name(self, typ: str, capital: bool = False, plural: bool = False) -> str:
        """The word for one type: "fig.", "Figures", "Sec.". A type nobody named prints as itself ("assumption")."""
        k = 1 if plural else 0
        chain = _chain(typ)
        for t in chain:
            low, cap = self.names.get(t), self.cap_names.get(t)
            if capital and cap:
                return cap[k]
            if capital and low:
                return _first(low[k], str.upper)
            if low:
                return low[k]
            if cap:
                return cap[k] if self.capitalise else _first(cap[k], str.lower)
        for t in chain:
            words = _DEFAULTS.get(t)
            if words:
                word = words[k + 2] if len(words) > 2 and (capital or not self.abbrev) else words[k]
                return _first(word, str.upper) if capital or self.capitalise else word
        return _first(typ, str.upper) if capital or self.capitalise else typ

    def label(self, typ: str, num: str) -> str:
        """The number as cleveref prints it: equations in parentheses unless the paper says otherwise."""
        chain = _chain(typ)
        for t in chain:
            if t in self.label_formats:
                return _fill(self.label_formats[t][0], num)
        if "equation" in chain:
            return num if num.startswith("(") else f"({num})"
        return _fill(self.default_label, num)

    def _own(self, lower: dict, upper: dict, typ: str, capital: bool) -> tuple | None:
        r"""The paper's own format of one kind (``\crefformat``, ``\crefmultiformat``, ...) for a type: the variant
        asked for, else the other one with the case of its first letter changed, as cleveref derives it."""
        for t in _chain(typ):
            low, cap = lower.get(t), upper.get(t)
            if capital and cap:
                return cap
            if capital and low:
                return (_first(low[0], str.upper), *low[1:])
            if low:
                return low
            if cap:
                return cap if self.capitalise else (_first(cap[0], str.lower), *cap[1:])
            if t in self.names or t in self.cap_names:
                return None      # the type has words of its own: its formats are built from them, not inherited
        return None

    # ---- a whole \cref{a,b,c} -------------------------------------------------------------------------------
    def refs(self, labs: list[dict | None], capital: bool = False) -> str:
        r"""What ``\cref{a,b,c}`` prints for these labels (None: a key that is not in the .aux). References of
        one type are gathered ("figs. 1 and 3"), sorted, and three in a row become a range ("eqs. (1) to (3)")."""
        groups: list[tuple[object, list[dict]]] = []      # (what tells the group apart, its labels)
        for lab in labs:
            if lab is None:
                groups.append((None, []))
                continue
            key = self._kind(cref_type(lab))
            if self.sort and any(g[0] == key for g in groups):
                next(g for g in groups if g[0] == key)[1].append(lab)
            elif not self.sort and groups and groups[-1][0] == key:
                groups[-1][1].append(lab)
            else:
                groups.append((key, [lab]))
        parts = []
        for n, (key, members) in enumerate(groups):
            if key is None:
                parts.append("??")
                continue
            # (only the first group of a \Cref is capitalised)
            parts.append(self._group(cref_type(members[0]), members, capital and n == 0))
        return self._join(parts, "pairgroup", "middlegroup", "lastgroup")

    def _kind(self, typ: str):
        """Two types print as one group when a reference to either reads the same: a section and a subsection are
        both "section N" (cleveref compares the formats, not the names of the types)."""
        return self._own(self.formats, self.cap_formats, typ, False) or (self.name(typ), self.label(typ, "#1"))

    def _group(self, typ: str, members: list[dict], capital: bool) -> str:
        if len(members) == 1:
            fmt = self._own(self.formats, self.cap_formats, typ, capital)
            if fmt:
                return _fill(fmt[0], members[0]["num"])
            return self.name(typ, capital) + "~" + self.label(typ, members[0]["num"])
        if self.sort and all(_order(m) is not None for m in members):
            members = sorted(members, key=_order)
        multi = self._own(self.multi_formats, self.cap_multi_formats, typ, capital)
        if multi:
            first, second, middle, last = multi
            nums = [m["num"] for m in members]
            if len(nums) == 2:
                return _fill(first, nums[0]) + _fill(second, nums[1])
            return _fill(first, nums[0]) + "".join(_fill(middle, n) for n in nums[1:-1]) + _fill(last, nums[-1])
        items, i = [], 0
        while i < len(members):
            j = i
            while self.compress and j + 1 < len(members) and _consecutive(members[j], members[j + 1]):
                j += 1
            if j - i >= 2:
                items.append(self.label(typ, members[i]["num"]) + self.conjunctions["range"]
                             + self.label(typ, members[j]["num"]))
            else:
                items += [self.label(typ, m["num"]) for m in members[i:j + 1]]
            i = j + 1
        return self.name(typ, capital, True) + "~" + self._join(items, "pair", "middle", "last")

    def _join(self, items: list[str], pair: str, middle: str, last: str) -> str:
        c = self.conjunctions
        if len(items) <= 1:
            return "".join(items)
        if len(items) == 2:
            return items[0] + c[pair] + items[1]
        return c[middle].join(items[:-1]) + c[last] + items[-1]

    def labels_only(self, labs: list[dict | None]) -> str:
        r"""``\labelcref{a,b}``: the numbers alone, joined the same way."""
        items = [self.label(cref_type(lab), lab["num"]) if lab else "??" for lab in labs]
        return self._join(items, "pair", "middle", "last")

    def range(self, a: dict, b: dict, capital: bool = False) -> str:
        r"""``\crefrange{a}{b}``: "eqs. (1) to (3)", or the paper's own ``\crefrangeformat``."""
        typ = cref_type(a)
        fmt = self._own(self.range_formats, self.cap_range_formats, typ, capital)
        if fmt:
            return _fill(fmt[0], a["num"], b["num"])
        return (self.name(typ, capital, True) + "~" + self.label(typ, a["num"]) + self.conjunctions["range"]
                + self.label(cref_type(b), b["num"]))


def cref_type(lab: dict) -> str:
    """cleveref's type of a label; without cleveref data, the kind of object the .aux reader worked out."""
    return lab.get("cref") or lab.get("type") or ""


def _chain(typ: str) -> list[str]:
    chain = [typ]
    while chain[-1] in _PARENT and _PARENT[chain[-1]] not in chain:
        chain.append(_PARENT[chain[-1]])
    return chain


def _first(text: str, change) -> str:
    """Change the case of the first letter, as cleveref derives ``\\Cref`` from ``\\cref`` ("\\S" has none)."""
    return change(text[0]) + text[1:] if text[:1].isalpha() else text


def _fill(template: str, num: str, second: str = "") -> str:
    """``#2#1#3`` -> the number (the other parameters are the ends of the hyperlinks; in a range format ``#1`` and
    ``#2`` are its two numbers). A command right before a number gets ``{}``: in ``\\S#1`` TeX sees two tokens, but
    the text "\\SA" (appendix A) would be one unknown command."""
    values = {"1": num, "2": second} if second else {"1": num}
    template = re.sub(r"#([1-6])", lambda m: m.group(0) if m.group(1) in values else "", template)
    out = re.sub(r"(\\[a-zA-Z]+)?#([1-6])",
                 lambda m: (m.group(1) + "{}" if m.group(1) else "") + values[m.group(2)], template)
    # cleveref typesets the format in a group: a font switch in it (\bfseries) must not run on into the text
    return "{" + out + "}" if _FONT_SWITCH.search(template) else out


_FONT_SWITCH = re.compile(r"\\(?:bfseries|mdseries|itshape|upshape|slshape|scshape|rmfamily|sffamily|ttfamily|normalfont"
                          r"|em|bf|it|rm|sc|sf|tt|sl|color|tiny|scriptsize|footnotesize|small|large|Large)(?![a-zA-Z])")


def _order(lab: dict):
    """Sort key of a label inside its type: the enclosing counters, then its own. None if not numeric."""
    try:
        prefix = [int(x) for x in lab.get("prefix", "").split(",") if x.strip()]
        return prefix, int(lab["count"])
    except (KeyError, ValueError):
        return None


def _consecutive(a: dict, b: dict) -> bool:
    ka, kb = _order(a), _order(b)
    return ka is not None and kb is not None and ka[0] == kb[0] and kb[1] == ka[1] + 1


def _arguments(text: str, i: int, n: int) -> tuple[list[str], int] | None:
    """The ``n`` brace groups that start at ``i`` and the position after them; None if they are not all there."""
    args = []
    for _ in range(n):
        i = skip_ws(text, i)
        if i >= len(text) or text[i] != "{":
            return None
        arg, i = group(text, i)
        args.append(arg)
    return args, i


def _setup_commands(text: str):
    r"""(command, arguments, source text) of every cleveref set-up command of ``text`` that names a type. One
    written inside the definition of a macro (``\crefname{#1}{..}{..}``) is not a setting."""
    for m in _SETUP.finditer(text):
        nargs = _COMMANDS[m.group(1)][0]
        found = _arguments(text, m.end(), nargs)
        if not found:
            continue
        args, end = found
        typ = args[0].strip()
        if nargs > 1 and (not typ or "#" in typ or "\\" in typ):
            continue
        yield m.group(1), args, text[m.start():end]


def parse_cleveref(text: str) -> Cleveref:
    r"""The cleveref set-up of a document: the options of its ``\usepackage`` line and every ``\crefname``,
    ``\Crefname``, ``\crefformat``, ``\creflabelformat``, ``\crefmultiformat``, ``\crefrangeformat`` and
    conjunction it defines."""
    text = strip_comments(text)
    cfg = Cleveref()
    options: list[str] = []
    for m in _LOAD.finditer(text):
        if "cleveref" in [n.strip() for n in m.group(2).split(",")]:
            cfg.loaded = True
            options += (m.group(1) or "").split(",")
    for m in _PASSED.finditer(text):
        options += m.group(1).split(",")
    for opt in (o.strip() for o in options):
        if opt in ("capitalise", "capitalize"):
            cfg.capitalise = True
        elif opt == "noabbrev":
            cfg.abbrev = False
        elif opt in ("sort", "compress", "sort&compress", "nosort"):
            cfg.sort, cfg.compress = opt in ("sort", "sort&compress"), opt in ("compress", "sort&compress")
    for command, args, _ in _setup_commands(text):
        where = _COMMANDS[command][1]
        if where == "default_label":
            cfg.default_label = args[0]
        else:
            getattr(cfg, where)[args[0].strip()] = tuple(a.strip() if where.endswith("names") else a for a in args[1:])
    for m in _CONJUNCTION.finditer(text):
        value, _ = group(text, m.end())
        cfg.conjunctions[m.group(1)] = value.replace("\\nobreakspace", "~").replace("\\ ", " ")
    return cfg


_LOADED_FILES = re.compile(r"\\(?:usepackage|RequirePackage|documentclass|LoadClass)\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}")


def _setup_lines(sty: str) -> list[str]:
    """The cleveref commands of a style file, each with its arguments."""
    out = []
    for m in _LOAD.finditer(sty):
        if "cleveref" in [n.strip() for n in m.group(2).split(",")]:
            out.append("\\usepackage" + (f"[{m.group(1)}]" if m.group(1) else "") + "{cleveref}")
    out += [m.group(0) for m in _PASSED.finditer(sty)]
    out += [source for _, _, source in _setup_commands(sty) if "@" not in source]
    for m in _CONJUNCTION.finditer(sty):
        found = _arguments(sty, m.end(), 1)
        if found and "#" not in found[0][0] and "@" not in found[0][0]:
            out.append(sty[m.start():found[1]])
    return out


def local_cleveref_setup(text: str, bdir: str) -> str:
    r"""The cleveref set-up written in the paper's own class and style files (``\RequirePackage[capitalise]{cleveref}``
    in ``mystyle.cls``, the ``\crefname{table}{Tab.}{Tabs.}`` of a conference style): pandoc never opens those
    files, and the reference rule reads the set-up from the document. Returns the lines to put in its preamble."""
    lines: list[str] = []
    seen: set[str] = set()
    queue = [text]
    while queue:
        source = strip_comments(queue.pop(0))
        for names in _LOADED_FILES.findall(source):
            for name in (n.strip() for n in names.split(",")):
                for ext in (".sty", ".cls"):
                    path = os.path.join(bdir, name + ext)
                    if name and path not in seen and os.path.isfile(path):
                        seen.add(path)
                        sty = strip_comments(read(path))
                        lines += _setup_lines(sty)
                        queue.append(sty)
    return "\n".join(lines)
