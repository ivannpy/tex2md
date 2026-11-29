"""Command line: ``tex2md <command>``.

    arxiv        arXiv LaTeX source -> Markdown
    jats         publisher / PubMed Central JATS XML -> Markdown
    pdf          PDF -> Markdown (marker, OCR)
    frontmatter  prepend YAML front matter to a .md
    add-mn       add a MarginNote document to a .md front matter
    check        list .md whose MarginNote PDF no longer exists
    index        rebuild INDEX.md of a library directory
    audit        compare figures/tables of each .md with the compiled PDF
    fixmath      re-run the math clean-up on converted .md
    fixmarker    repair what marker gets wrong in converted .md
    verify       compare a converted .md with the text of its PDF
    doctor       verify the external tools and data directories
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error

from tex2md import __version__
from tex2md.library import audit, papers


def _mn(values):
    """``BOOKMD5::PATH`` arguments -> [(bookmd5, path)]. Checked here, before any work is done."""
    pairs = []
    for value in values:
        book, sep, path = value.partition("::")
        if not sep or not book.strip() or not path.strip():
            raise SystemExit(f"--mn expects BOOKMD5::PATH, got: {value}")
        pairs.append((book.strip(), path))
    return pairs


def _writable(out):
    """Fail before a long conversion, not after it, when the output cannot be written."""
    folder = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(folder):
        raise SystemExit(f"output directory does not exist: {folder}")
    return os.path.abspath(out)


def cmd_arxiv(a):
    from tex2md.convert import convert
    report = convert(a.arxiv, _writable(a.out), _mn(a.mn), a.title)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report.get("ok") else 1


def cmd_external(a):
    """jats / pdf: papers without LaTeX source; metadata from Crossref or the flags."""
    from tex2md.sources.external import crossref, external_frontmatter, external_header
    if a.doi:
        meta = crossref(a.doi)
    else:
        if not (a.title and a.authors and a.year):
            raise SystemExit("without --doi, --title, --authors and --year are required")
        meta = {"title": a.title, "authors": [x.strip() for x in a.authors.split(";")], "year": a.year}
    if a.venue:
        meta["venue"] = a.venue
    mn = _mn(a.mn)
    _writable(a.out)
    if a.command == "jats":
        from tex2md.sources.jats import jats_body
        body = jats_body(a.src)
        source = "JATS XML (" + (a.src if re.match(r"https?://", a.src) else os.path.basename(a.src)) + "), pandoc"
        note = "Convertido desde el XML JATS de la editorial con pandoc. Las figuras se reducen a su leyenda. Ante cualquier duda, el PDF es la referencia."
    else:
        from tex2md.sources.pdf import marker_body
        body = marker_body(a.src, a.mode)
        source = f"PDF, marker ({a.mode})"
        note = ("Convertido desde el PDF con marker (OCR + modelo de diseño): puede haber errores de reconocimiento, "
                "sobre todo en ecuaciones y tablas. Sin figuras. Ante cualquier duda, el PDF es la referencia.")
    # marker repeats the title as the first heading
    body = re.sub(r"\A\s*#+ " + re.escape(meta["title"]) + r"\s*\n", "", body, flags=re.I)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(external_frontmatter(meta, mn, source) + "\n" + external_header(meta, note) + "\n" + body.strip() + "\n")
    print(json.dumps({"out": a.out, "words": len(body.split()), "title": meta["title"]}, ensure_ascii=False))
    return 0


def cmd_fixmath(a):
    from tex2md.postprocess.fixmath import cmd_fixmath as run
    return run(a)


def cmd_fixmarker(a):
    from tex2md.sources.pdf import cmd_fixmarker as run
    return run(a)


def cmd_verify(a):
    from tex2md.verify.cli import cmd_verify as run
    return run(a)


def cmd_doctor(a):
    from tex2md.doctor import run_doctor
    return run_doctor()


def build_parser():
    ap = argparse.ArgumentParser(prog="tex2md", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version="tex2md " + __version__)
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("arxiv", help="arXiv LaTeX source -> Markdown")
    p.add_argument("arxiv", help="arXiv id, optionally with version (2603.23507v1)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--mn", action="append", default=[], metavar="BOOKMD5::PATH",
                   help="MarginNote document id and its path under the MN Documents folder")
    p.add_argument("--title", help="title to use instead of arXiv's (e.g. that of the published PDF)")
    p.set_defaults(fn=cmd_arxiv)

    for kind, text in (("jats", "publisher / PubMed Central JATS XML -> Markdown"),
                       ("pdf", "PDF -> Markdown with marker (OCR)")):
        p = sub.add_parser(kind, help=text)
        p.add_argument("src", help="XML file or URL" if kind == "jats" else "PDF file")
        p.add_argument("-o", "--out", required=True)
        p.add_argument("--doi")
        p.add_argument("--title")
        p.add_argument("--authors", help='"First Last; First Last"')
        p.add_argument("--year")
        p.add_argument("--venue")
        p.add_argument("--mn", action="append", default=[], metavar="BOOKMD5::PATH")
        if kind == "pdf":
            p.add_argument("--mode", default="balanced", choices=["fast", "balanced"])
        p.set_defaults(fn=cmd_external)

    p = sub.add_parser("index", help="rebuild INDEX.md of a library directory")
    p.add_argument("dir")
    p.set_defaults(fn=papers.cmd_index)
    p = sub.add_parser("check", help="list .md whose MarginNote PDF no longer exists")
    p.add_argument("dir")
    p.set_defaults(fn=papers.cmd_check)
    p = sub.add_parser("frontmatter", help="prepend YAML front matter to a .md")
    p.add_argument("file")
    p.add_argument("--arxiv", required=True)
    p.add_argument("--mn", action="append", default=[])
    p.add_argument("--source", default="arXiv LaTeX, pandoc")
    p.set_defaults(fn=papers.cmd_frontmatter)
    p = sub.add_parser("add-mn", help="add a MarginNote document to a .md front matter")
    p.add_argument("file")
    p.add_argument("entry", metavar="BOOKMD5::PATH")
    p.set_defaults(fn=papers.cmd_add_mn)
    p = sub.add_parser("audit", help="compare figures/tables of each .md with the compiled PDF")
    p.add_argument("dir")
    p.add_argument("--level", choices=["error", "warning", "info"], default="warning",
                   help="lowest severity to print (default: warning)")
    p.set_defaults(fn=audit.cmd_audit)
    p = sub.add_parser("fixmath", help="re-run the math clean-up on converted .md")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_fixmath)
    p = sub.add_parser("fixmarker", help="repair what marker gets wrong in converted .md (equation numbers, HTML, "
                                         "headings, split paragraphs; with --pdf also hyphens and section titles)")
    p.add_argument("files", nargs="+")
    p.add_argument("--pdf", nargs="?", const="", metavar="FILE",
                   help="also the repairs that read the PDF; without FILE, the PDF of each front matter (MarginNote)")
    p.add_argument("--dry-run", action="store_true", help="print the changes, write nothing")
    p.set_defaults(fn=cmd_fixmarker)
    p = sub.add_parser("verify", help="compare a converted .md with the text of its PDF")
    p.add_argument("md")
    p.add_argument("pdf", nargs="?", help="default: the MarginNote PDF of the front matter, else the PDF compiled "
                                          "in the arXiv cache")
    p.add_argument("--only", metavar="CHECKS", help="comma-separated: prose,missing,tables,inline,operators,inventory")
    p.add_argument("--level", choices=["error", "warning", "info"], default="warning",
                   help="lowest severity to print (default: warning)")
    p.add_argument("--max", type=int, default=40, metavar="N", help="findings printed per check (0: all; default 40)")
    p.add_argument("--json", action="store_true", help="print every finding as JSON")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("doctor", help="verify external tools and data directories")
    p.set_defaults(fn=cmd_doctor)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        rc = a.fn(a)
    except urllib.error.HTTPError as e:
        hint = " (the server is rate limiting this machine: wait a few minutes and try again)" if e.code == 429 else ""
        raise SystemExit(f"network error: HTTP {e.code} from {e.url}{hint}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"network error: {getattr(e, 'reason', e)}") from None
    return rc if isinstance(rc, int) else 0


def legacy(command, argv=None):
    """Entry point of the old scripts (tex2md.py, papers.py, doc2md.py): same arguments as before."""
    argv = sys.argv[1:] if argv is None else argv
    return main(([command] if command else []) + argv)


if __name__ == "__main__":
    raise SystemExit(main())
