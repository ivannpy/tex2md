"""``tex2md verify``: each check on small texts (the PDF side is given as the text pdfium would return)."""
import json
import os
import shutil
import subprocess

import pytest

from tex2md.verify.checks import (
    check_inline,
    check_inventory,
    check_missing,
    check_operators,
    check_prose,
    check_tables,
    default_checks,
    run_checks,
)
from tex2md.verify.cli import pdf_for, report
from tex2md.verify.mdtext import count_citations, read_md, strip_author_year, strip_numeric
from tex2md.verify.pdftext import PdfText, read_pdf, words

LATEX_HEAD = ('---\ntitle: "T"\narxiv: "2606.06712"\narxiv_version: "v1"\nsource: "arXiv LaTeX, tex2md 0.1"\n---\n\n'
              "# T\n\n**Autores:** A\n\n> arXiv:2606.06712v1\n> Convertido desde la fuente LaTeX de arXiv con tex2md (pandoc).\n\n")
MARKER_HEAD = ('---\ntitle: "T"\nsource: "PDF, marker (balanced)"\n---\n\n# T\n\n> Sin DOI.\n'
               "> Convertido desde el PDF con marker (OCR + modelo de diseño).\n\n")


def pdf(*pages, toc=None):
    return PdfText.from_raw(["\r\n".join(p) if isinstance(p, list | tuple) else p for p in pages], toc or [])


def kinds(findings):
    return [(f.kind, f.md, f.pdf) for f in findings]


# ---- the two texts -----------------------------------------------------------------------------------------------

def test_the_header_this_package_writes_is_not_the_text_of_the_paper():
    doc = read_md(LATEX_HEAD + "## Abstract\n\nWe study models.\n\n$$\na = b\n\\tag{1}\n$$\n\n| a | b |\n|---|---|\n\n```\ncode\n```\n")
    assert doc.latex and [ln.kind for ln in doc.lines] == ["heading", "prose", "math", "table", "table", "code"]
    assert doc.lines[0].n == 15 and doc.lines[2].text == "$$ a = b \\tag{1} $$"
    assert not read_md(MARKER_HEAD + "Text.\n").latex


def test_citations_are_a_difference_of_format_not_an_error():
    text = ("to text (Austin et al., 2021a), as in Zhou et al. (2026) and (Ho et al., 2020; Song and Ermon, 2019); "
            "see (Zhang and Math-AI Team, 2024) but keep (the reverse process) and f(x, 2020).")
    assert strip_author_year(text) == ("to text  , as in Zhou et al. and  ; see   but keep (the reverse process) "
                                       "and f(x, 2020).")
    assert strip_numeric("to text [3], as in Zhou et al. [57] and [22, 44–46]; x[0] stays") \
        == "to text  , as in Zhou et al.   and  ; x  stays"
    assert count_citations("see [1], [2, 3] and (Ho et al., 2020)") == (2, 1)


def test_numbers_are_one_token_with_their_separators():
    assert words("none of the 3,781,803 events; cosine 1.00000000 (on-policy)") == \
        ["none", "of", "the", "3,781,803", "events", "cosine", "1.00000000", "on-policy"]


def test_the_pdf_text_drops_line_numbers_and_running_heads_and_joins_broken_words():
    head = "Under review as a conference paper at ICLR 2027"
    doc = pdf([head, "052", "fresh on" + "\x02", "policy samples and on-policy data", "053", "1"],
              [head, "the distil" + "\x02", "lation of models; distillation works", "2"],
              [head, "a per" + "\x02", "block objective", "3"], [head, "last page of the paper", "4"])
    assert head not in doc.pages[0] and "052" not in doc.pages[0]
    # "on-policy" is written so elsewhere; "distillation" is a word of the document; "perblock" is a guess
    assert doc.join("on", "policy") == ("on-policy", True) and doc.join("distil", "lation") == ("distillation", True)
    assert doc.join("per", "block") == ("perblock", False)
    stream, pages, unsure = doc.word_stream()
    assert stream[:5] == ["fresh", "on-policy", "samples", "and", "on-policy"] and pages[0] == 1
    assert [stream[k] for k in unsure] == ["perblock"]


# ---- prose -----------------------------------------------------------------------------------------------------------

PAGE = ["Converting strong autoregressive models into diffusion language models promises parallel generation",
        "while retaining their capabilities. Each update refreshes the model with fresh on-policy samples,",
        "and none of the 3,781,803 recorded joint events exceeds the bound on the quality–speed frontier."]


def test_prose_reports_a_lost_hyphen_a_changed_number_and_a_different_word():
    md = read_md(MARKER_HEAD + "Converting strong autoregressive models into diffusion language models promises parallel "
                 "generation while retaining their abilities. Each update refreshes the model with fresh onpolicy samples, "
                 "and none of the 3.781,803 recorded joint events exceeds the bound on the quality-speed frontier.\n")
    found = kinds(check_prose(md, pdf(PAGE)))
    assert ("word", "abilities", "capabilities") in found
    assert ("hyphen", "onpolicy", "on-policy") in found
    assert ("number", "3.781,803", "3,781,803") in found
    # marker writes the dash of "quality–speed" as a hyphen
    assert ("hyphen", "quality-speed", "quality speed") in found
    assert [f.severity for f in check_prose(md, pdf(PAGE)) if f.kind == "number"] == ["error"]


def test_prose_is_cut_at_formulas_and_footnote_marks_without_false_alarms():
    page = ["We introduce an intermediate baseline, OPDLMoff, which keeps the reverse diffusion on-policy and",
            "corrupts a clean sequence1 x0 ∼ pdata with |x0| ≤ L before the forward process runs independently."]
    md = read_md(LATEX_HEAD + "We introduce an intermediate baseline, **OPDLM$_{\\text{off}}$**, which keeps the reverse "
                 "diffusion on-policy and corrupts a clean sequence[^1] $x_0 \\sim p_{data}$ with $|x_0| \\le L$ before "
                 "the forward process runs independently.\n")
    assert check_prose(md, pdf(page)) == []


def test_a_float_set_in_the_middle_of_a_paragraph_is_not_a_difference():
    # the PDF of arXiv prints a caption (or a footnote) where it falls on the page: the paragraph goes on after it
    first = "In autoregressive settings on-policy distillation offers a useful template for reducing exposure bias"
    second = "by training the student on states sampled from its own generation process rather than from the data"
    page = [first, "Figure 2: Overview of the training loop. The student is conditioned on the corresponding causal prefix",
            "of the terminal sequence, and for simplicity the figure shows a single block of size four.", second + "."]
    md = read_md(LATEX_HEAD + first + " " + second + ".\n\n**Figura 2.** Overview of the training loop. The student is "
                 "conditioned on the corresponding causal prefix of the terminal sequence, and for simplicity the figure "
                 "shows a single block of size four.\n")
    assert [f for f in check_prose(md, pdf(page)) if f.severity != "info"] == []
    # ... and a word changed after the float is still found
    changed = read_md(LATEX_HEAD + first + " " + second.replace("generation process", "sampling process") + ".\n")
    assert [(f.kind, f.md, f.pdf) for f in check_prose(changed, pdf(page)) if f.severity != "info"] == \
        [("word", "sampling", "generation")]


def test_author_year_citations_of_the_md_match_the_numbers_of_the_pdf():
    page = ["Diffusion models extend generative modeling from images and video [22, 44] to text [3]. A prominent",
            "class of these models has recently shown competitive performance [41], as Zhou et al. [57] report,",
            "and [1], [2], [5], [6], [7] study related questions about masked diffusion language models."]
    md = read_md(LATEX_HEAD + "Diffusion models extend generative modeling from images and video (Ho et al., 2020; Song "
                 "and Ermon, 2019) to text (Austin et al., 2021a). A prominent class of these models has recently shown "
                 "competitive performance (Sahoo et al., 2024), as Zhou et al. (2026) report, and (A, 2020), (B, 2021), "
                 "(C, 2022), (D, 2023), (E, 2024) study related questions about masked diffusion language models.\n")
    assert check_prose(md, pdf(page)) == [] and check_missing(md, pdf(page)) == []


# ---- text of the PDF that is not in the .md ----------------------------------------------------------------------------

def test_missing_reports_the_lines_of_the_pdf_that_the_md_lacks():
    body = ["The first paragraph of the paper explains what the method does and why it matters here.",
            "This appendix reports held-out teacher and auxiliary diagnostics for every checkpoint we trained,",
            "frozen-checkpoint gradient agreement measurements, early-stage guard dynamics during training,",
            "and the full ablation suite with all the controls described in the experimental section above.",
            "The closing paragraph of the paper sums up the results and lists the limitations we found."]
    md = read_md(MARKER_HEAD + body[0] + "\n\n" + body[4] + "\n")
    found = check_missing(md, pdf(["Jane Doe and John Roe of the University of Somewhere in the North"] + body))
    assert [(f.kind, f.severity) for f in found] == [("title-block", "info"), ("lost-text", "error")]
    assert found[1].pdf.startswith("This appendix reports") and found[1].page == 1
    # a line with the symbols of a formula between its words is still found
    md = read_md(LATEX_HEAD + "**Input:** frozen teacher $p_{T}$; student model $p_\\theta$; sampler $S$ for the rollout\n")
    assert check_missing(md, pdf(["1: Input: frozen teacher pT; student model pθ; sampler S for the rollout"])) == []


# ---- tables ------------------------------------------------------------------------------------------------------------

def test_tables_compare_their_numbers_with_the_page_that_holds_them():
    table = ("| Model | A | B | C |\n|---|---|---|---|\n| Ours | 87.6 | 72.8 | $14.4 \\pm 3.7$ |\n"
             "| Base | 86.0 | 71.6 | $1\\times10^{-5}$ |\n| Other | 12.5 | 3.781 | 59.0 |\n")
    md = read_md(MARKER_HEAD + "Table 1: Results.\n\n" + table)
    page = ["Table 1: Results.", "Model A B C", "Ours 87.6 72.8 14.4 ± 3.7", "Base 86.0 71.6 1 × 10−5", "Other 12.5 3,781 59.0"]
    found = check_tables(md, pdf(["An unrelated page 1 2 3."], page))
    assert kinds(found) == [("number", "3.781", "3781")] and found[0].page == 2 and found[0].line == 13
    # read by columns instead of rows: the same numbers in another order are not an error
    columns = ["Model Ours Base Other", "A 87.6 86.0 12.5", "B 72.8 71.6 3.781", "C 14.4 ± 3.7 1 × 10−5 59.0"]
    assert [f.severity for f in check_tables(md, pdf(columns))] in ([], ["info"])


# ---- formulas (OCR) ----------------------------------------------------------------------------------------------------

def test_inline_and_operators_find_what_ocr_changed_in_a_formula():
    page = ["Each block return is Rb = ∑j∈Vb dj where the log-ratio dj = log qj − log pj scores the final text",
            "under the teacher and the auxiliary model after the rollout has finished decoding all blocks."]
    good = ("Each block return is $R_b = \\sum_{j \\in V_b} d_j$ where the log-ratio $d_j = \\log q_j - \\log p_j$ scores "
            "the final text under the teacher and the auxiliary model after the rollout has finished decoding all blocks.\n")
    assert check_inline(read_md(MARKER_HEAD + good), pdf(page)) == []
    assert [f for f in check_operators(read_md(MARKER_HEAD + good), pdf(page)) if f.severity != "info"] == []
    bad = good.replace("\\sum_{j \\in V_b} d_j", "\\sum_{i \\in V_b} d_i").replace("q_j - \\log", "q_j \\log")
    symbols = check_inline(read_md(MARKER_HEAD + bad), pdf(page))
    assert {(f.md.split()[0], f.pdf) for f in symbols} == {("i", "j")}
    minus = [f for f in check_operators(read_md(MARKER_HEAD + bad), pdf(page)) if f.kind == "minus"]
    assert len(minus) == 1 and minus[0].md == "−0" and minus[0].pdf == "−1"


def test_what_the_fonts_of_tex_leave_in_the_text_layer_is_not_a_symbol_read_wrong():
    # the PDF of DM-OPD: a sum is "P" in the text layer, an integral "R", a hat "b"
    page = ["The auxiliary estimate satisfies E[bg] = −∇θJ and the mean is µA = N−1 P j Araw j over all the scored",
            "tokens of the batch, which the policy update then uses as its baseline for the next cycle."]
    md = read_md(MARKER_HEAD + "The auxiliary estimate satisfies $\\mathbb{E}[\\hat{g}] = -\\nabla_{\\theta}J$ and the mean is "
                 "$\\mu_A = N^{-1} \\sum_j A_j^{\\text{raw}}$ over all the scored tokens of the batch, which the policy "
                 "update then uses as its baseline for the next cycle.\n")
    assert [f for f in check_inline(md, pdf(page)) if "∅" in f.md and f.pdf in ("P", "b")] == []


def test_formulas_are_only_read_against_the_pdf_when_they_come_from_ocr():
    assert default_checks(read_md(LATEX_HEAD)) == ("prose", "missing", "tables", "inventory")
    assert default_checks(read_md(MARKER_HEAD)) == ("prose", "missing", "tables", "inline", "operators", "inventory")
    bad = "Each block return is $R_b = \\sum_{i} d_i$ where the log-ratio is used to score the final text.\n"
    page = ["Each block return is Rb = ∑j dj where the log-ratio is used to score the final text."]
    assert [f.check for f in run_checks(read_md(LATEX_HEAD + bad), pdf(page))] == []
    assert {f.check for f in run_checks(read_md(LATEX_HEAD + bad), pdf(page), ("inline",))} == {"inline"}


# ---- inventory ---------------------------------------------------------------------------------------------------------

def test_inventory_of_equations_floats_and_sections():
    page = ["1 INTRODUCTION", "Some text about the objective.", "L = E[x] . (1)", "J = E[y] , (2)", "K = E[z] (3)",
            "Figure 1: Overview of the method.", "Table 1: Main results.", "Table 2: Ablations."]
    toc = [{"level": 0, "title": "Introduction", "page": 1}, {"level": 0, "title": "Limitations", "page": 9}]
    md = read_md(LATEX_HEAD + "# 1 INTRODUCTION\n\nSome text about the objective.\n\n$$L = E[x] \\tag{1}$$\n\n"
                 "$$J = E[y] \\tag{4.2}$$\n\n**Figura 1.** Overview of the method.\n\n**Tabla 1.** Main results.\n")
    found = {f.kind: f for f in check_inventory(md, pdf(page, toc=toc))}
    # su2026opdlm: the number of the subsection as the \tag of an unnumbered equation
    assert found["equation-not-in-pdf"].md == "\\tag{4.2}" and found["equation-not-in-pdf"].severity == "error"
    assert found["equation-without-tag"].pdf == "(2), (3)"
    assert found["table-not-in-md"].pdf == "2" and "figure-not-in-md" not in found
    assert (found["heading-case"].md, found["heading-case"].pdf) == ("INTRODUCTION", "Introduction")
    assert found["section-not-in-md"].pdf == "Limitations"
    # a marker .md: captions as the PDF prints them
    marker = read_md(MARKER_HEAD + "Figure 1: Overview of the method.\n\nTable 1: Main results.\n\nTable 2: Ablations.\n")
    assert [f.kind for f in check_inventory(marker, pdf(page))] == []
    # a "(362)" that ends a line is a token id, not equation 362; a caption printed after other text exists
    ids = ["L = E[x] . (1)", "the token (362)", "(a) Left (b) Right Figure 4: Two panels."]
    with_tag = read_md(MARKER_HEAD + "$$L = E[x] \\tag{1}$$\n\nFigure 4: Two panels.\n")
    assert check_inventory(with_tag, pdf(ids)) == []
    # a class that prints the numbers on the left (amsart): "(12) X = ..." is printed too
    left = read_md(LATEX_HEAD + "$$X = Y \\tag{12}$$\n\n$$Z = W \\tag{13}$$\n")
    assert [f.md for f in check_inventory(left, pdf(["for all t we have", "(12) X = Y + Z", "and nothing else"]))] == ["\\tag{13}"]


def test_a_sign_is_not_a_changed_number_and_arxiv_ids_are_not_numbers_that_changed():
    table = "| run | a | b | c |\n|---|---|---|---|\n| x | -5 | 12 | 44 |\n| y | 7 | 8 | 9 |\n"
    page = ["run a b c", "x 5 12 44", "y 7 8 9"]
    assert [(f.kind, f.severity) for f in check_tables(read_md(MARKER_HEAD + table), pdf(page))] == [("sign", "warning")]
    assert [(f.kind, f.severity) for f in check_tables(read_md(LATEX_HEAD + table), pdf(page))] == [("sign", "info")]
    # an arXiv id the PDF breaks at a line end is not "2109.00698 changed into 2109"
    md = read_md(LATEX_HEAD + "Scaling laws for language models were studied in the preprint arXiv 2109.00698 by the same group.\n")
    broken = ["Scaling laws for language models were studied in the preprint arXiv 2109.", "00698 by the same group."]
    assert [f for f in check_prose(md, pdf(broken)) if f.kind == "number"] == []


# ---- the command -------------------------------------------------------------------------------------------------------

def test_the_report_groups_the_findings_by_check_and_severity():
    md = read_md(MARKER_HEAD + "Each update refreshes the model with fresh onpolicy samples of the 3.781,803 events.\n")
    findings = run_checks(md, pdf(["Each update refreshes the model with fresh on-policy samples of the 3,781,803 events."]),
                          ("prose",))
    lines = report(findings, "warning")
    assert lines[0].startswith("== prose:") and "hyphen 1" in lines[0] and "number 1" in lines[0]
    assert lines[1].split()[:2] == ["error", "number"] and "md=[3.781,803]" in lines[1] and "pdf=[3,781,803]" in lines[1]
    assert len(report(findings, "error")) == 2


def test_the_pdf_is_found_from_the_front_matter(tmp_path, monkeypatch):
    from tex2md.verify import cli
    monkeypatch.setattr(cli, "MN_ROOT", str(tmp_path / "mn"))
    monkeypatch.setattr(cli, "CACHE", str(tmp_path / "cache"))
    text = ('---\ntitle: "T"\narxiv: "2606.06712"\narxiv_version: "v1"\nmarginnote:\n  - bookmd5: abc\n'
            '    path: "PCIC/Tesis/A paper.pdf"\nsource: "arXiv LaTeX, tex2md 0.1"\n---\n\nBody\n')
    assert pdf_for("x.md", text) == (None, "")
    build = tmp_path / "cache" / "2606.06712v1" / "build"
    build.mkdir(parents=True)
    (build / "main.pdf").write_bytes(b"%PDF")
    (tmp_path / "cache" / "2606.06712v1" / "report.json").write_text(json.dumps({"main": "main.tex"}))
    assert pdf_for("x.md", text) == (str(build / "main.pdf"), "compiled from the arXiv source (cache)")
    (tmp_path / "mn" / "PCIC" / "Tesis").mkdir(parents=True)
    (tmp_path / "mn" / "PCIC" / "Tesis" / "A paper.pdf").write_bytes(b"%PDF")
    assert pdf_for("x.md", text) == (str(tmp_path / "mn" / "PCIC" / "Tesis" / "A paper.pdf"), "MarginNote")


@pytest.mark.slow
def test_read_pdf_gives_the_text_and_the_outline_of_a_real_pdf(tmp_path):
    """The whole path through marker's environment, on a PDF compiled here."""
    from tex2md.config import MARKER
    if not shutil.which("pdflatex") or not os.path.isdir(os.path.join(MARKER, ".venv")):
        pytest.skip("needs pdflatex and marker's environment (TEX2MD_MARKER)")
    (tmp_path / "a.tex").write_text(
        "\\documentclass{article}\\usepackage{hyperref}\\begin{document}\\section{Introduction}\n"
        "Fresh on-policy samples are drawn at every update of the model.\n"
        "\\begin{equation}a=b\\end{equation}\\section{Method}Text.\\end{document}\n")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "a.tex"], cwd=tmp_path, capture_output=True, timeout=120)
    doc = read_pdf(str(tmp_path / "a.pdf"))
    assert "Fresh on-policy samples are drawn at every update of the model." in doc.page_text(1)
    assert [(t["level"], t["title"], t["page"]) for t in doc.toc] == [(0, "Introduction", 1), (0, "Method", 1)]
