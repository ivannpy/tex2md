"""``tex2md fixmarker``: the repairs found correcting anonymous2026dmopd.md by hand against its PDF."""
from tex2md.sources.marker_repairs import (
    caption_headings,
    drop_empty_columns,
    equation_tags,
    headings_from_outline,
    join_split_paragraphs,
    prose_html,
    repair_with_pdf,
    restore_hyphens,
    text_repairs,
)
from tex2md.sources.pdf import tidy_marker, tidy_marker_md
from tex2md.verify.pdftext import PdfText

HEAD = ('---\ntitle: "T"\nsource: "PDF, marker (balanced)"\n---\n\n# T\n\n> Sin DOI.\n'
        "> Convertido desde el PDF con marker (OCR + modelo de diseño).\n\n")


def pdf(*pages, toc=None):
    return PdfText.from_raw(["\r\n".join(p) for p in pages], toc or [])


# ---- equation numbers ------------------------------------------------------------------------------------------------

def test_a_number_left_after_its_equation_becomes_its_tag():
    body = ("$$A_b = \\log \\frac{q}{p}.$$\n(2)\n\nText.\n\n$$L = -E[x].$$\n (5)\n\n$$g = \\frac{a}{2}(d - r).$$\n\n$$(21)$$\n\n"
            "$$b_{\\star} \\simeq .9882280100. (22)$$\n\n$$\\lambda_{b} = b_{\\star}(1-b_{\\star}), \\qquad (24)$$\n")
    out = equation_tags(body)
    assert out == ("$$A_b = \\log \\frac{q}{p}. \\tag{2}$$\n\nText.\n\n$$L = -E[x]. \\tag{5}$$\n\n"
                   "$$g = \\frac{a}{2}(d - r). \\tag{21}$$\n\n$$b_{\\star} \\simeq .9882280100. \\tag{22}$$\n\n"
                   "$$\\lambda_{b} = b_{\\star}(1-b_{\\star}), \\tag{24}$$\n")
    assert equation_tags(out) == out


def test_a_number_that_is_not_the_number_of_an_equation_stays():
    for body in ("Some text.\n\n(2)\n",                                 # no equation before it
                 "$$a = b \\tag{7}$$\n\n(8)\n",                         # the equation has its number
                 "$$y = f(2)$$\n", "$$x = g(a) (b)$$\n",                # an argument, not a number
                 "The value is $f(x)$ (3)$$ not math\n",
                 "$$\n\\begin{aligned} a &= b \\\\ c &= d \\end{aligned}\n$$\n"):
        assert equation_tags(body) == body
    # a block written over several lines takes it on its last line
    assert equation_tags("$$\\begin{aligned}\na &= b\n\\end{aligned}$$\n\n(9)\n") == \
        "$$\\begin{aligned}\na &= b\n\\end{aligned} \\tag{9}$$\n"


# ---- HTML ------------------------------------------------------------------------------------------------------------

def test_html_in_the_prose_becomes_markdown_and_pseudo_tags_show():
    body = ("from the script,<sup>1</sup> row <code>169-180</code>, rate 10<sup>-5</sup>, H<sub>2</sub>O, "
            "NELBO<sup>Uniform</sup>, Ana<sup>1,2</sup>, <b>bold</b> <i>it</i> <u>under</u>\n\n"
            "outputs open a <think> block without a closing </think> delimiter; <UNK> and <U+C30D>\n\n"
            "<sup>1</sup>OPDLM script, commit 3bb8bf60.\n\n<sup>3.</sup> The biases are additive.\n")
    out = prose_html(body)
    assert out == ("from the script,¹ row `169-180`, rate $10^{-5}$, H₂O, NELBO$^{\\text{Uniform}}$, Ana$^{1,2}$, "
                   "**bold** *it* under\n\n"
                   "outputs open a `<think>` block without a closing `</think>` delimiter; `<UNK>` and `<U+C30D>`\n\n"
                   "¹ OPDLM script, commit 3bb8bf60.\n\n³ The biases are additive.\n")
    assert prose_html(out) == out


def test_html_like_text_in_code_and_formulas_is_left_alone():
    body = ("a `<think>` tag, a formula $a<b>c$ and $x_{<i}$, a break<br>here\n\n```\n<think> in a listing </think>\n```\n\n"
            "| a<br>b | <sup>1</sup> |\n")
    assert prose_html(body) == body
    assert text_repairs("```\n(3)\n| a |  |\n|---|---|\ncut here\n\nand on\n```\n") == "```\n(3)\n| a |  |\n|---|---|\ncut here\n\nand on\n```\n"


# ---- tables ----------------------------------------------------------------------------------------------------------

def test_columns_that_are_empty_in_every_row_go():
    table = "| Model |  | Score |  |\n|---|---|---|---|\n| A |  | 1.5 |  |\n| B |  | 2.5 |  |\n"
    assert drop_empty_columns(table) == "| Model | Score |\n|---|---|\n| A | 1.5 |\n| B | 2.5 |\n"
    kept = "| Model |  | Score |\n|---|---|---|\n| A | x | 1.5 |\n"
    assert drop_empty_columns(kept) == kept
    ragged = "| a |  |\n|---|---|\n| b |\n"          # not a table we understand: left as it is
    assert drop_empty_columns(ragged) == ragged


# ---- paragraphs ------------------------------------------------------------------------------------------------------

A = "Distillation is widely used for language models. Recent work distills masked diffusion models into one"
B = "generators by matching token conditionals with an auxiliary denoiser."


def test_a_paragraph_cut_in_two_is_one_again():
    assert join_split_paragraphs(A + "\n\n" + B + "\n") == A + " " + B + "\n"
    # ... with the caption and the table marker put in between moved after it
    float_between = A + "\n\nFigure 3: The pipeline.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n" + B + "\n\nNext paragraph.\n"
    assert join_split_paragraphs(float_between) == \
        A + " " + B + "\n\nFigure 3: The pipeline.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nNext paragraph.\n"
    # a word cut at the break keeps its hyphen, unless the text writes it as one word elsewhere
    assert join_split_paragraphs(A + "-\n\nstep " + B + "\n") == A + "-step " + B + "\n"
    cut = "Performance matters. A transformer-based model showed strong perfor-\n\nmance in machine translation and summarization.\n"
    assert join_split_paragraphs(cut) == \
        "Performance matters. A transformer-based model showed strong performance in machine translation and summarization.\n"
    # three pieces
    assert join_split_paragraphs(A + "\n\nstep generators that we then use as\n\nthe starting point of every later run.\n") == \
        A + " step generators that we then use as the starting point of every later run.\n"


def test_paragraphs_that_only_look_cut_stay_apart():
    for body in (
        A + ".\n\n" + B + "\n",                                           # the first one ends its sentence
        A + "\n\n$$x = y$$\n\nwhere $x$ is the input of the model here.\n",   # an equation in between: "where ..."
        A + "\n\nhttps://github.com/codelucas/newspaper is the tool.\n",  # a footnote with a URL
        A + "\n\ndoi:10.1088/1742-6596/2858/1/012048\n",
        A + "\n\nand\n",                                                  # a connective between two equations
        "A Dissertation Presented in Partial Fulfillment of the Requirements for the Degree of Doctor\n\n"
        "by Subham Sekhar Sahoo, May 2026, all rights reserved here\n",   # title page: no sentence in it
        "# 1 Introduction\n\ntext that starts in lower case after a heading here\n",
        "- an item of a list that does not end with a full stop but is long enough, see. Yes\n\nanother line in lower case\n",
        A + "\n\n- an item\n", A + "\n\n" + B.capitalize() + "\n",
    ):
        assert join_split_paragraphs(body) == body


# ---- headings --------------------------------------------------------------------------------------------------------

def test_captions_and_the_anonymous_author_line_are_not_headings():
    body = "# Anonymous authors\n\n#### Algorithm 1: DM-OPD: training cycle\n\n### Table 2: Results\n\n## 4.2 Method\n"
    assert caption_headings(body) == ("Anonymous authors\n\n**Algorithm 1: DM-OPD: training cycle**\n\n"
                                      "**Table 2: Results**\n\n## 4.2 Method\n")


TOC = [{"level": 0, "title": "Background and Related Work", "page": 2},
       {"level": 1, "title": "Estimating completed-text feedback", "page": 4},
       {"level": 1, "title": "Quality–efficiency frontier", "page": 8},
       {"level": 0, "title": "Practical Recipe and Reproducibility", "page": 20},
       {"level": 0, "title": "Reproducibility Statement", "page": 10}]


def test_headings_in_capitals_take_the_title_and_the_level_of_the_outline():
    body = ("# ABSTRACT\n\n# 2 BACKGROUND AND RELATED WORK\n\n## 4.2 ESTIMATING COMPLETED-TEXT FEEDBACK\n\n"
            "## 5.2 QUALITY-EFFICIENCY FRONTIER\n\n#### B PRACTICAL RECIPE AND REPRODUCIBILITY\n\n"
            "#### REPRODUCIBILITY STATEMENT\n\n## B.3 Managing training—inference mismatch\n\n# NOT IN THE OUTLINE\n")
    out = headings_from_outline(body, TOC)
    assert out == ("# Abstract\n\n# 2 Background and Related Work\n\n## 4.2 Estimating completed-text feedback\n\n"
                   "## 5.2 Quality–efficiency frontier\n\n# B Practical Recipe and Reproducibility\n\n"
                   "# Reproducibility Statement\n\n## B.3 Managing training—inference mismatch\n\n# NOT IN THE OUTLINE\n")
    assert headings_from_outline(out, TOC) == out
    # a heading already in mixed case (corrected by hand) is not touched, whatever the outline says
    mine = "### 2 Background and related work\n"
    assert headings_from_outline(mine, TOC) == mine and headings_from_outline(body, []) == body


# ---- hyphens ---------------------------------------------------------------------------------------------------------

def test_a_compound_gets_its_hyphen_back_when_the_pdf_settles_it():
    doc = pdf(["Each update refreshes the model with fresh on" + "\x02", "policy samples. On-policy data helps,",
               "and our non-thinking" + "\x02", "trained student beats the non-thinking-trained baseline. The distil" + "\x02",
               "lation of models (distillation) is cheap, and the eight" + "\x02", "benchmark mean is high."])
    body = ("with fresh onpolicy samples and Onpolicy data; our non-thinkingtrained student; the distillation; "
            "the eightbenchmark mean; `onpolicy` in code and $onpolicy$ in math\n\n| onpolicy |\n\n# onpolicy heading\n")
    out = restore_hyphens(body, doc)
    assert out == ("with fresh on-policy samples and On-policy data; our non-thinking-trained student; the distillation; "
                   "the eightbenchmark mean; `onpolicy` in code and $onpolicy$ in math\n\n| onpolicy |\n\n# onpolicy heading\n")
    assert restore_hyphens(out, doc) == out
    assert repair_with_pdf("with fresh onpolicy samples\n\n# 2 BACKGROUND AND RELATED WORK\n", pdf(doc.pages[0], toc=TOC)) \
        == "with fresh on-policy samples\n\n# 2 Background and Related Work\n"


# ---- the command -----------------------------------------------------------------------------------------------------

BODY = ("# Anonymous authors\nPaper under double-blind review\n\n# ABSTRACT\n\n" + A + "\n\n" + B + "\n\n"
        "$$A_b = \\log q.$$\n(2)\n\nopen a <think> block<sup>1</sup> with fresh onpolicy samples.\n\n"
        "| Model |  | Score |\n|---|---|---|\n| A |  | 1.5 |\n\n# 2 BACKGROUND AND RELATED WORK\n\nText.\n")
FIXED = ("Anonymous authors\nPaper under double-blind review\n\n# ABSTRACT\n\n" + A + " " + B + "\n\n"
         "$$A_b = \\log q. \\tag{2}$$\n\nopen a `<think>` block¹ with fresh onpolicy samples.\n\n"
         "| Model | Score |\n|---|---|\n| A | 1.5 |\n\n# 2 BACKGROUND AND RELATED WORK\n\nText.\n")


def test_fixmarker_repairs_a_converted_file_and_a_second_run_changes_nothing():
    assert tidy_marker(BODY) == FIXED and tidy_marker(FIXED) == FIXED
    out = tidy_marker_md(HEAD + BODY)
    assert out == HEAD + FIXED and tidy_marker_md(out) == out
    doc = pdf(["fresh on" + "\x02", "policy samples and on-policy data"], toc=TOC + [
        {"level": 0, "title": "Third", "page": 3}, {"level": 0, "title": "Fourth", "page": 4}])
    with_pdf = tidy_marker_md(HEAD + BODY, doc)
    assert "fresh on-policy samples" in with_pdf and "# 2 Background and Related Work" in with_pdf
    assert tidy_marker_md(with_pdf, doc) == with_pdf
    # a file that did not come from marker is not touched
    assert tidy_marker_md("---\nsource: \"arXiv LaTeX\"\n---\n\n" + BODY) == "---\nsource: \"arXiv LaTeX\"\n---\n\n" + BODY


def test_fixmarker_dry_run_writes_nothing_and_pdf_is_taken_from_the_argument(tmp_path, monkeypatch, capsys):
    from tex2md.cli import main
    from tex2md.verify import pdftext
    f = tmp_path / "paper.md"
    f.write_text(HEAD + BODY, encoding="utf-8")
    assert main(["fixmarker", "--dry-run", str(f)]) == 0
    assert f.read_text(encoding="utf-8") == HEAD + BODY
    shown = capsys.readouterr().out
    assert "\\tag{2}" in shown and "1 of 1 file(s) would change" in shown
    seen = []
    monkeypatch.setattr(pdftext, "read_pdf", lambda path: seen.append(path) or pdf(
        ["fresh on" + "\x02", "policy samples and on-policy data"]))
    assert main(["fixmarker", str(f), "--pdf", "paper.pdf"]) == 0
    assert seen == ["paper.pdf"] and "fresh on-policy samples" in f.read_text(encoding="utf-8")
