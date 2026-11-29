"""PDF -> Markdown body with marker, run in its own isolated uv project (see ``tex2md.config``)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from tex2md.config import MARKER, MODELS
from tex2md.sources.marker_repairs import _outside_code_and_math, _script, pseudo_tags, repair_with_pdf, text_repairs


def marker_body(pdf, mode):
    env = dict(os.environ, MODEL_CACHE_DIR=MODELS,
               HF_HOME=os.path.join(MODELS, "hf"))
    with tempfile.TemporaryDirectory() as tmp:
        # marker 1.x (pure PyTorch; 2.x needs an external llama.cpp server).
        # balanced = OCR every page (better math); fast = OCR only where the text layer is bad.
        cmd = ["uv", "run", "--project", MARKER, "marker_single", pdf, "--output_dir", tmp,
               "--disable_image_extraction"] + (["--force_ocr"] if mode == "balanced" else [])
        p = subprocess.run(cmd, cwd=MARKER, env=env, capture_output=True, text=True)
        mds = [os.path.join(dp, f) for dp, _, fns in os.walk(tmp) for f in fns if f.endswith(".md")]
        if p.returncode != 0 or not mds:
            raise SystemExit("marker failed: " + p.stderr[-800:])
        body = Path(mds[0]).read_text(encoding="utf-8")
    # marker leaves empty image links when image extraction is off
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)\n?", "", body)
    body = re.sub(r"<span id=\"page-\d+-\d+\"></span>", "", body)
    body = re.sub(r"(?m)^(#+) \*\*(.+?)\*\*\s*$", r"\1 \2", body)

    def level(m):
        # marker guesses heading levels; numbered headings get theirs from the number
        text = re.sub(r"\*\*([0-9A-Z][0-9.]*)\*\*", r"\1", m.group(2)).strip()
        n = re.match(r"^([0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[0-9]+)+)\.?\s+\S", text)
        depth = n.group(1).count(".") + 1 if n else None
        if depth:
            return "#" * min(depth, 4) + " " + text
        if re.match(r"(?i)^(abstract|references|bibliography|acknowledge?ments?|appendix)\b", text):
            return "# " + text
        return m.group(1) + " " + text
    body = tidy_marker(re.sub(r"(?m)^(#+) (.+)$", level, body))
    try:
        # the text layer of the same PDF settles what OCR cannot: hyphens at line ends, titles in small caps
        from tex2md.verify.pdftext import read_pdf
        return repair_with_pdf(body, read_pdf(pdf))
    except SystemExit as e:
        print("warning: no repairs from the text of the PDF:", e, file=sys.stderr)
        return body


_ROMAN = re.compile(r"^(?=[IVXL]+\.)(L?X{0,3})(IX|IV|V?I{0,3})\.\s+\S")


def _false_heading(text):
    """Text marker set as a heading because it is large or bold: a list item, a row of single letters (a sample of a
    source), or a whole sentence."""
    words = text.split()
    single = sum(len(w) == 1 for w in words)
    return text[:1] in "•·-" or (len(words) >= 4 and single / len(words) >= 0.6) or len(words) > 14


def _table_html(line):
    """The HTML marker writes inside a table row: bold, italics and underline as Markdown, scripts as text."""
    line = re.sub(r"<br\s*/>", "<br>", line)
    line = re.sub(r"<b>(.*?)</b>", r"**\1**", line)
    line = re.sub(r"<i>(.*?)</i>", r"*\1*", line)
    line = re.sub(r"<u>(.*?)</u>", r"\1", line)
    # (a script right after a formula goes into it: "$x$<sup>2</sup>" -> "$x^{2}$", not "$x$$^{..}$")
    line = re.sub(r"\$([^$]+)\$<(su[pb])>([^<$\\]*)</\2>",
                  lambda m: "$" + m.group(1) + ("^" if m.group(2) == "sup" else "_") + "{" + m.group(3) + "}$", line)
    line = re.sub(r"<(su[pb])>([^<]*)</\1>", _script, line)
    return _outside_code_and_math(line, pseudo_tags)       # "<think>" in a cell is text, not a tag


def tidy_marker(body):
    """What marker 1.x gets wrong in its Markdown, fixable without running it again (also on converted .md):
    ``<sup>&</sup>lt;sup>1</sup>`` (a footnote mark escaped twice), the cover page JSTOR adds to its PDFs, heading
    levels taken from the font size where the sections are numbered I., II. with subsections A., B., false
    headings (a list item, a sample of letters, a sentence), and HTML tags in tables (``<b>``, ``<sup>``...; a
    ``<br>`` stays: it is how a Markdown table cell breaks a line)."""
    body = re.sub(r"<(su[pb])>&</\1>lt;\1>", r"<\1>", body)
    head = body[:4000]
    end = head.rfind("JSTOR is an independent not-for-profit")
    if "Stable URL" in head and end >= 0:
        stop = body.find("\n\n", end)
        body = body[stop if stop >= 0 else len(body):].lstrip("\n")
    lines = body.split("\n")
    texts = [re.sub(r"^#+ ", "", ln) for ln in lines]
    roman = sum(1 for ln, t in zip(lines, texts) if ln.startswith("#") and _ROMAN.match(t))
    out, in_roman = [], False
    for ln, t in zip(lines, texts):
        if ln.startswith("|"):
            ln = _table_html(ln)
        if ln.startswith("#") and re.match(r"^#+ ", ln):
            if _false_heading(t):
                ln = t                          # a paragraph again
            elif roman >= 2 and _ROMAN.match(t):
                ln, in_roman = "# " + t, True
            elif roman >= 2 and in_roman and re.match(r"^[A-H]\.\s+\S", t):
                ln = "## " + t
            elif re.match(r"(?i)^(references|bibliography|acknowledge?ments?)\b", t):
                in_roman = False
        out.append(ln)
    return re.sub(r"\n{3,}", "\n\n", text_repairs("\n".join(_label_headings(out))))


_SECTION_NAME = re.compile(r"(?i)^(abstract|references|bibliography|acknowledge?ments?|appendi(x|ces)|contents|summary|"
                           r"discussion|introduction|conclusions?|notation|exercises|funding|limitations|part\b|chapter\b)")
_AUTHOR = re.compile(r"^By\s|\b(University|Institute|Laboratories|College|Inc\.)\b|@")
_LABEL = re.compile(r"(?i)\b(samples?|completions?|examples?)\b")


def _number(text):
    """The leading section number of a heading (``3.2 Results`` -> (3, 2)), or None."""
    m = re.match(r"^([0-9]+(?:\.[0-9]+)*)\.?\s+\S", re.sub(r"\*+", "", text))
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def _label_headings(lines):
    """In a paper whose sections are numbered, headings that label something instead of opening a section: an author
    or affiliation line before the first section, a label ending in ":", a numbered step that goes back in the
    numbering (pseudocode: "1. FORWARD PHASE" after section 3.2, and the unnumbered title just before it), and in an
    appendix of samples the labels of the samples ("Small model completion", "Outfit 2: High End"). They become
    paragraphs, in bold when they were labels."""
    heads = [i for i, ln in enumerate(lines) if re.match(r"^#+ ", ln)]
    texts = {i: re.sub(r"^#+ ", "", lines[i]).strip() for i in heads}
    if sum(1 for i in heads if _number(texts[i])) < 3:
        return lines
    plain = {i: re.sub(r"\\?\*+", "", texts[i]).strip() for i in heads}

    def bold(i):
        return "**" + plain[i] + "**"
    started, top, prev_unnumbered, samples, stepping = False, 0, None, None, False
    for i in heads:
        t, num = plain[i], _number(texts[i])
        level = len(lines[i]) - len(lines[i].lstrip("#"))
        if num is None and re.match(r"^[A-Z](?:\.[0-9]+)+\.?\s+\S|^[A-Z]\.?\s+[A-Z][a-z]", t):
            continue                                # an appendix (sub)section (B.5.6 Samples, E Inference Examples)
        if num:
            # a step of an algorithm, not a section: back in the numbering, or not ahead of the step before it
            if started and (num[0] < top or (stepping and len(num) == 1 and num[0] <= top)):
                lines[i] = bold(i)
                if prev_unnumbered is not None:
                    lines[prev_unnumbered] = bold(prev_unnumbered)
                prev_unnumbered, stepping = None, True
                continue
            started, top, prev_unnumbered, stepping = True, num[0], None, False
            if samples is not None and level <= samples:
                samples = None
            if re.search(r"(?i)\bsamples?\b|\bexamples\b", t):
                samples = level
            continue
        if _SECTION_NAME.match(t):
            started = started or not re.match(r"(?i)^abstract", t) or started
            prev_unnumbered, samples = None, (None if re.match(r"(?i)^(references|bibliography)", t) else samples)
            continue
        if not started and _AUTHOR.search(t):
            lines[i] = plain[i]                             # the author line of the title page
        elif t.endswith(":") or samples is not None or (_LABEL.search(t) and len(t.split()) <= 5):
            lines[i] = bold(i)
        else:
            prev_unnumbered = i
    return lines



def tidy_marker_md(text, pdf=None):
    """``tidy_marker`` on a converted .md: only the body marker wrote, after the front matter and the header this
    package adds (title, authors, the "Convertido desde el PDF con marker" note); and without the repeated title the
    JSTOR cover hid from the first conversion. With the text of its PDF (``pdf``, a ``PdfText``) also the repairs
    that need it: hyphens of compounds lost at a line end, section titles from the outline."""
    m = re.search(r"(?m)^> Convertido desde el PDF con marker.*\n(?:>.*\n)*\n", text)
    if not m:
        return text
    title = re.search(r'^title: "((?:[^"\\]|\\.)*)"$', text, re.M)
    body = tidy_marker(text[m.end():])
    if pdf is not None:
        body = repair_with_pdf(body, pdf)
    if title:
        body = re.sub(r"\A\s*#+ " + re.escape(title.group(1)) + r"\s*\n", "", body, flags=re.I)
    return text[:m.end()] + body.lstrip("\n")


def cmd_fixmarker(a):
    """``--pdf`` alone takes the PDF each file names in its front matter (its MarginNote path); ``--pdf FILE`` is
    for one .md. ``--dry-run`` prints what would change and writes nothing."""
    import difflib

    from tex2md.verify.cli import pdf_for
    from tex2md.verify.pdftext import read_pdf
    wants_pdf = getattr(a, "pdf", None)
    if wants_pdf not in (None, "") and len(a.files) > 1:
        raise SystemExit("--pdf FILE goes with one .md (use --pdf alone to take each PDF from the front matter)")
    changed = 0
    for f in a.files:
        t = Path(f).read_text(encoding="utf-8")
        pdf = None
        if wants_pdf is not None:
            path = wants_pdf or pdf_for(f, t)[0]
            if not path:
                print("no PDF found for", f, "(text-only repairs)")
            else:
                pdf = read_pdf(path)
        new = tidy_marker_md(t, pdf)
        if new == t:
            continue
        changed += 1
        if getattr(a, "dry_run", False):
            diff = difflib.unified_diff(t.splitlines(), new.splitlines(), f, f + " (fixed)", lineterm="", n=0)
            print("\n".join(line[:240] for line in diff))
        else:
            Path(f).write_text(new, encoding="utf-8")
            print("fixed", f)
    if getattr(a, "dry_run", False):
        print(f"{changed} of {len(a.files)} file(s) would change")
    return 0
