"""``tex2md verify MD [PDF]``: compare a converted .md with the text layer of its PDF.

Works for any converted .md: from arXiv LaTeX, from JATS or from marker. Without a PDF argument it takes the one
the front matter points to in MarginNote (``marginnote: path``), else, for an arXiv paper, the PDF this
package compiled in its cache. The checks are those of ``tex2md.verify.checks``.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from tex2md.config import CACHE, MN_ROOT
from tex2md.diagnostics import SEVERITIES
from tex2md.verify.checks import CHECKS, Finding, run_checks
from tex2md.verify.mdtext import read_md
from tex2md.verify.pdftext import read_pdf

_TITLES = {
    "prose": ".md -> PDF, word by word",
    "missing": "PDF -> .md: text of the PDF that is not in the .md",
    "tables": "numbers of each table against its page",
    "inline": "letters and digits of the inline formulas",
    "operators": "operators per line (noisy: read each one against the page)",
    "inventory": "numbered equations, figures, tables and section titles",
}


def pdf_for(md_path: str, text: str) -> tuple[str | None, str]:
    """(path, where it comes from) of the PDF a .md was converted from, as far as its front matter tells."""
    front = text.split("\n---\n", 1)[0]
    for path in re.findall(r'^\s+path: ("(?:[^"\\]|\\.)*")\s*$', front, re.M):
        pdf = os.path.join(MN_ROOT, json.loads(path))
        if os.path.isfile(pdf):
            return pdf, "MarginNote"
    aid = re.search(r'^arxiv: "([^"]+)"', front, re.M)
    ver = re.search(r'^arxiv_version: "([^"]+)"', front, re.M)
    if aid:
        work = os.path.join(CACHE, (aid.group(1) + (ver.group(1) if ver else "")).replace("/", "_"))
        report = os.path.join(work, "report.json")
        if os.path.isfile(report):
            main = json.loads(Path(report).read_text(encoding="utf-8")).get("main", "")
            base = os.path.splitext(main)[0] + ".pdf"
            for pdf in (os.path.join(work, "build", base), os.path.join(work, "build", os.path.basename(base))):
                if os.path.isfile(pdf):
                    return pdf, "compiled from the arXiv source (cache)"
    return None, ""


def _row(f: Finding) -> str:
    where = (f"L{f.line}" if f.line else "") + (f" p{f.page}" if f.page else "")
    sides = "  ".join(x for x in (f"md=[{f.md}]" if f.md else "", f"pdf=[{f.pdf}]" if f.pdf else "") if x)
    return f"  {f.severity:<7} {f.kind:<22} {where:<12} {sides}"


def report(findings: list[Finding], level: str = "warning", limit: int = 40) -> list[str]:
    """The lines ``verify`` prints: for each check, its findings down to ``level`` (at most ``limit`` each)."""
    shown = SEVERITIES[:SEVERITIES.index(level) + 1]
    out = []
    for check in CHECKS:
        mine = [f for f in findings if f.check == check]
        if not mine:
            continue
        counts = Counter(f.kind for f in mine)
        out.append(f"== {check}: {_TITLES[check]}  ({', '.join(f'{k} {n}' for k, n in counts.most_common())})")
        visible = [f for f in mine if f.severity in shown]
        visible.sort(key=lambda f: SEVERITIES.index(f.severity))
        out += [_row(f) for f in (visible[:limit] if limit else visible)]
        if limit and len(visible) > limit:
            out.append(f"  ... {len(visible) - limit} more (--max 0 shows all)")
    return out


def cmd_verify(a) -> int:
    """Exit status 1 when a finding of severity ``error`` appears."""
    text = Path(a.md).read_text(encoding="utf-8")
    pdf, origin = (a.pdf, "given") if a.pdf else pdf_for(a.md, text)
    if not pdf:
        raise SystemExit("no PDF given, and none found from the front matter (MarginNote path or arXiv cache)")
    only = tuple(c.strip() for c in a.only.split(",")) if a.only else None
    unknown = [c for c in only or () if c not in CHECKS]
    if unknown:
        raise SystemExit(f"unknown check: {', '.join(unknown)} (choose from {', '.join(CHECKS)})")
    findings = run_checks(read_md(text), read_pdf(pdf), only)
    errors = sum(f.severity == "error" for f in findings)
    if a.json:
        print(json.dumps({"md": a.md, "pdf": pdf, "pdf_from": origin,
                          "counts": dict(Counter(f.severity for f in findings)),
                          "findings": [f.to_dict() for f in findings]}, ensure_ascii=False, indent=1))
        return 1 if errors else 0
    print(f"{os.path.basename(a.md)}  against  {pdf}  ({origin})")
    for line in report(findings, a.level, a.max):
        print(line)
    by_severity = Counter(f.severity for f in findings)
    print("totals: " + ", ".join(f"{by_severity[s]} {s}" for s in SEVERITIES))
    return 1 if errors else 0
