import gzip
import io
import os
import shutil
import tarfile
import urllib.error

import pytest

from tex2md.sources import arxiv
from tex2md.util import io as util_io


def tarball(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_the_source_is_unpacked_in_one_piece(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "http_get", lambda url: tarball({"main.tex": "\\documentclass{article}", "a/b.tex": "x"}))
    assert arxiv.fetch_source("2001.00001", str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["src"]                      # no ".partial" left behind
    assert (tmp_path / "src" / "a" / "b.tex").read_text() == "x"


def test_an_interrupted_unpacking_is_not_taken_for_the_whole_source(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "http_get", lambda url: tarball({"main.tex": "x"}))

    def boom(self, path, **kw):
        os.makedirs(os.path.join(path, "half"))
        raise OSError("disk full")
    monkeypatch.setattr(tarfile.TarFile, "extractall", boom)
    with pytest.raises(OSError):
        arxiv.fetch_source("2001.00001", str(tmp_path))
    assert not (tmp_path / "src").exists()        # the next run downloads again instead of using half a tree


def test_a_single_gzipped_tex_file_and_a_pdf_only_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "http_get", lambda url: gzip.compress(b"\\documentclass{article}"))
    assert arxiv.fetch_source("2001.00001", str(tmp_path / "one"))
    assert (tmp_path / "one" / "src" / "main.tex").read_bytes() == b"\\documentclass{article}"
    monkeypatch.setattr(arxiv, "http_get", lambda url: b"%PDF-1.5 ...")
    assert arxiv.fetch_source("2001.00002", str(tmp_path / "two")) is False
    assert not (tmp_path / "two" / "src").exists()


def test_a_not_found_is_not_retried(monkeypatch):
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
    monkeypatch.setattr(util_io.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(util_io.time, "sleep", lambda s: pytest.fail("slept before giving up on a 404"))
    with pytest.raises(urllib.error.HTTPError):
        util_io.http_get("https://example.org/x")
    assert len(calls) == 1


def test_a_server_error_is_retried(monkeypatch):
    calls = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, None)
        return Reply()
    monkeypatch.setattr(util_io.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(util_io.time, "sleep", lambda s: None)
    assert util_io.http_get("https://example.org/x") == b"ok" and len(calls) == 3


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_jats_text_with_cdata_keeps_its_less_than_and_ampersands(tmp_path):
    from tex2md.sources.jats import jats_body
    xml = tmp_path / "a.xml"
    xml.write_text("<article><body><sec><title>Intro</title><p><![CDATA[We need p < 0.05 & q > 2 here]]></p></sec></body></article>")
    body = jats_body(str(xml))
    assert "p < 0.05 & q > 2" in body.replace("\\<", "<").replace("\\>", ">").replace("\\&", "&")


def test_the_equation_labeller_keeps_the_bytes_of_a_latin1_source(tmp_path):
    from tex2md.convert import Workspace, label_equations
    build = tmp_path / "build"
    build.mkdir()
    raw = b"caf\xe9 \\begin{equation}x\\end{equation}"
    (build / "a.tex").write_bytes(raw)
    label_equations(Workspace(work=str(tmp_path), src=str(tmp_path / "src"), build=str(build)))
    assert (build / "a.tex").read_bytes() == b"caf\xe9 \\begin{equation}x\\label{tex2md-eq-1}\\end{equation}"


def test_a_build_labelled_by_an_earlier_labeller_is_stale(tmp_path):
    # arriola2025, sahoo2025duo: "??" in the .md where the PDF of arXiv prints "(3)", "(44)": the build in the cache
    # had a label of ours where it made amsmath drop the author's, and a build is kept for good
    import shutil

    from tex2md.convert import Workspace, drop_package, label_equations, stale_labels
    src, build = tmp_path / "src", tmp_path / "build"
    (src / "sec").mkdir(parents=True)
    (src / "main.tex").write_text("\\usepackage[a,\n b]{tocstyle}\n\\begin{equation}x\\end{equation}\n\\input{sec/m}\n")
    (src / "sec" / "m.tex").write_text("\\begin{align}\\label{eq:a} a \\nonumber \\\\ b \\end{align}\n"
                                       "\\begin{align} c \\\\ d \\end{align}\n")
    ws = Workspace(work=str(tmp_path), src=str(src), build=str(build))
    assert not stale_labels(ws)                                    # no build yet
    shutil.copytree(src, build)
    label_equations(ws)
    assert not stale_labels(ws)                                    # labelled by this version
    # ... also after a package that is not installed was taken out of the build copy
    main = build / "main.tex"
    main.write_text(drop_package(main.read_text(), "tocstyle"))
    assert "% tex2md:" in main.read_text() and not stale_labels(ws)
    # as an earlier version did it: the author's label left on the row without number, ours on the next equation
    (build / "sec" / "m.tex").write_text("\\begin{align}\\label{eq:a} a \\nonumber \\\\ b \\end{align}\n"
                                         "\\begin{align} c \\label{tex2md-eq-7}\\\\ d \\label{tex2md-eq-8}\\end{align}\n")
    assert stale_labels(ws)
    # with autonum the author's label is left on its row (the labelling of before is the right one there)
    for folder in (src, build):
        (folder / "main.tex").write_text("\\usepackage{autonum}\n\\begin{equation}x\\end{equation}\n\\input{sec/m}\n")
    (build / "main.tex").write_text("\\usepackage{autonum}\n\\begin{equation}x\\label{tex2md-eq-1}\\end{equation}\n\\input{sec/m}\n")
    assert not stale_labels(ws)


def test_the_labeller_is_set_up_from_the_files_of_the_paper(tmp_path):
    # kingma2014vae: the macro that numbers a row of align* is defined in shared/commands.tex and used in another
    # file. Its label stays on that row, and the equation after it gets a label of ours
    from tex2md.convert import Workspace, label_equations, labeller_options
    build = tmp_path / "build"
    (build / "shared").mkdir(parents=True)
    (build / "shared" / "commands.tex").write_text("\\newcommand{\\eqnr}{\\addtocounter{equation}{1}\\tag{\\theequation}}\n")
    body = ("\\begin{align*} L &= -D + E \\eqnr\\label{eq:bound}\\end{align*}\n"
            "\\begin{align} a &= b \\end{align}\n")
    (build / "main.tex").write_text("\\input{shared/commands}\n" + body)
    assert labeller_options(str(build)) == {"pending_labels": True, "tagging": frozenset({"eqnr"})}
    label_equations(Workspace(work=str(tmp_path), src=str(tmp_path / "src"), build=str(build)))
    assert (build / "main.tex").read_text() == "\\input{shared/commands}\n" + body.replace("b \\end", "b \\label{tex2md-eq-1}\\end")
    # a paper that numbers only what is cited: no label is moved
    (build / "main.tex").write_text("\\usepackage[showonlyrefs]{mathtools}\n")
    assert labeller_options(str(build))["pending_labels"] is False
    (build / "main.tex").write_text("% \\usepackage{autonum}\n\\usepackage{amsmath}\n")
    assert labeller_options(str(build))["pending_labels"] is True


def test_labelling_a_build_keeps_the_figures_and_drops_only_what_a_compile_writes(tmp_path):
    # hendrycks2021mmlu: every .pdf of the build was deleted, the figures too; its wrapfigure was never set and
    # "Figure 6 shows" came out as "?? shows"
    import shutil

    from tex2md.convert import Workspace, label_equations, stale_labels
    src, build = tmp_path / "src", tmp_path / "build"
    (src / "figures").mkdir(parents=True)
    (src / "main.tex").write_text("\\begin{equation}x\\end{equation}\n")
    for name in ("main.pdf", "main.aux", "figures/merged_results.pdf"):
        (src / name).write_bytes(b"%PDF")
    shutil.copytree(src, build)
    ws = Workspace(work=str(tmp_path), src=str(src), build=str(build))
    label_equations(ws)
    assert (build / "figures" / "merged_results.pdf").exists()
    assert not (build / "main.pdf").exists() and not (build / "main.aux").exists()      # shipped by the authors
    assert not stale_labels(ws)
    # a build of before: the figure is gone, and the log says a reference paid for it
    (build / "figures" / "merged_results.pdf").unlink()
    (build / "main.log").write_text("! Package pdftex.def Error: File `figures/merged_results.pdf' not found: using draft setting.\n")
    assert not stale_labels(ws)                 # an empty box for a figure numbers the same: not worth a compile
    (build / "main.log").write_text("File `figures/merged_results.pdf' not found: using draft setting.\n"
                                    "LaTeX Warning: Reference `fig:fullresults' on page 1 undefined on input line 11.\n")
    assert stale_labels(ws)


def test_a_rate_limited_answer_waits_as_long_as_the_server_asks(monkeypatch):
    waits = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "42"}, None)
        return Reply()
    monkeypatch.setattr(util_io.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(util_io.time, "sleep", waits.append)
    assert util_io.http_get("https://example.org/x") == b"ok" and waits == [42]


def test_the_command_line_says_what_went_wrong_instead_of_printing_a_traceback(monkeypatch):
    import argparse

    from tex2md.cli import main

    def rate_limited(a):
        raise urllib.error.HTTPError("https://export.arxiv.org/api/query", 429, "Too Many Requests", {}, None)

    class Parser:
        def parse_args(self, argv):
            return argparse.Namespace(fn=rate_limited)
    monkeypatch.setattr("tex2md.cli.build_parser", Parser)
    with pytest.raises(SystemExit) as e:
        main(["anything"])
    assert "HTTP 429" in str(e.value) and "rate limiting" in str(e.value)


def test_api_requests_keep_the_gap_arxiv_asks_for_even_across_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "CACHE", str(tmp_path))
    (tmp_path / "meta").mkdir()
    now = [1000.0]
    waits = []
    monkeypatch.setattr(arxiv.time, "time", lambda: now[0])
    monkeypatch.setattr(arxiv.time, "sleep", lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)))
    arxiv._pace_api()                       # the first request of all: no wait
    now[0] += 1.0
    arxiv._pace_api()                       # one second later: waits the other two
    now[0] += 10.0
    arxiv._pace_api()                       # long after: no wait
    assert waits == [2.0]


def test_dollars_around_plain_text_leave_the_title():
    from tex2md.sources.arxiv import plain_title
    assert plain_title("The Diffusion Duality, Chapter II: $Ψ$-Samplers") == "The Diffusion Duality, Chapter II: Ψ-Samplers"
    assert plain_title("Scaling $\\alpha$ and $x^2$ laws") == "Scaling $\\alpha$ and $x^2$ laws"


def test_tidy_marker_repairs_what_marker_gets_wrong():
    from tex2md.sources.pdf import tidy_marker
    body = ("<sup>&</sup>lt;sup>1</sup>Nyquist, H.\n\n# A B B A B A B A\n\n## I. INTRODUCTION\n\ntext\n\n"
            "#### II. METHOD\n\n# A. Analysis\n\n#### B. Results\n\n# • Setting 4: separate LRs.\n\n# REFERENCES\n")
    out = tidy_marker(body)
    assert out.startswith("¹ Nyquist, H.")      # (the mark of the footnote, no longer HTML)
    assert [ln for ln in out.split("\n") if ln.startswith("#")] == \
        ["# I. INTRODUCTION", "# II. METHOD", "## A. Analysis", "## B. Results", "# REFERENCES"]
    assert "\nA B B A B A B A\n" in out and "\n• Setting 4: separate LRs.\n" in out
    assert tidy_marker(out) == out


def test_tidy_marker_md_drops_the_jstor_cover_and_keeps_the_header():
    from tex2md.sources.pdf import tidy_marker_md
    md = ('---\ntitle: "Maximum Likelihood"\n---\n\n# Maximum Likelihood\n\n**Autores:** A\n\n'
          "> Sin DOI.\n> Convertido desde el PDF con marker (OCR).\n\n"
          "A. P. Dempster\n\n### Stable URL:\n\nhttp://links.jstor.org/x\n\n"
          "JSTOR is an independent not-for-profit organization.\n\n# Maximum Likelihood\n\nBy A. P. DEMPSTER\n")
    out = tidy_marker_md(md)
    assert "JSTOR" not in out and out.count("# Maximum Likelihood") == 1 and "**Autores:** A" in out
    assert out.endswith("> Convertido desde el PDF con marker (OCR).\n\nBy A. P. DEMPSTER\n")
    assert tidy_marker_md(out) == out


def test_tidy_marker_writes_the_html_of_table_rows_as_markdown():
    from tex2md.sources.pdf import tidy_marker
    out = tidy_marker("| 10<sup>9</sup> | <b>Ours</b> | $a$<sup>2</sup> | <u>u</u><br/>z | <think> |\n\nText <b>bold</b>.\n")
    assert out == "| 10⁹ | **Ours** | $a^{2}$ | u<br>z | `<think>` |\n\nText **bold**.\n"


def test_tidy_marker_turns_labels_into_paragraphs_in_numbered_papers():
    from tex2md.sources.pdf import tidy_marker
    body = ("# Bradley Efron\\* Stanford University\n\n# Abstract\n\n# 1 Introduction\n\n# 2 Model\n\n## 2.1 Data\n\n"
            "## **COMPUTATION FOR PROCESSOR** *i*\n\n# 1. FORWARD PHASE\n\n# 2. BACKWARD PHASE\n\n### Term 1:\n\n"
            "# 3 Results\n\n# Conditional generation sample\n\n## Results across sample sizes on many datasets\n\n"
            "# References\n\n# 4. Appendix A: Samples\n\n### Small model completion\n\n# Pinky\n\n## B.2 Samples\n")
    heads = [ln for ln in tidy_marker(body).split("\n") if ln.startswith("#")]
    assert heads == ["# Abstract", "# 1 Introduction", "# 2 Model", "## 2.1 Data", "# 3 Results",
                     "## Results across sample sizes on many datasets", "# References", "# 4. Appendix A: Samples",
                     "## B.2 Samples"]
    out = tidy_marker(body)
    assert out.startswith("Bradley Efron Stanford University\n") and "\n**1. FORWARD PHASE**\n" in out
    assert "\n**COMPUTATION FOR PROCESSOR i**\n" in out and "\n**Pinky**\n" in out and "\n**Term 1:**\n" in out


def test_an_appendix_named_examples_is_a_section_not_a_label():
    from tex2md.sources.pdf import tidy_marker
    # kuiper2025lad: "# E Inference Examples" (an appendix with its letter) was taken for the label of a sample
    body = "# 1 Introduction\n\n# 2 Method\n\n# 3 Results\n\n# References\n\n# E Inference Examples\n\n### Small model example\n"
    assert tidy_marker(body) == body.replace("### Small model example", "**Small model example**")


def test_tidy_marker_leaves_unnumbered_papers_alone():
    from tex2md.sources.pdf import tidy_marker
    body = "# NVIDIA H100\n\n#### Ready for Enterprise AI?\n\n## Example:\n"
    assert tidy_marker(body) == body
