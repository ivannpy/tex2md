r"""cleveref as each paper sets it up: the words \cref prints must be those of the PDF."""
from tex2md.preprocess.cleveref import local_cleveref_setup, parse_cleveref
from tex2md.preprocess.references import resolve_refs


def lab(num, cref, count=None, prefix="", **more):
    return {"num": num, "type": cref, "cref": cref, "count": str(count if count is not None else num), "prefix": prefix, **more}


LABELS = {
    "sec:a": lab("3", "section"), "sec:b": lab("3.1", "subsection", 1, "3"), "app:b": lab("B.1", "subsection", 1, "2"),
    "app:c": lab("C", "appendix", 3),
    "fig:1": lab("1", "figure"), "fig:2": lab("2", "figure"), "fig:3": lab("3", "figure"), "fig:5": lab("5", "figure"),
    "tab:1": lab("1", "table"), "eq:1": lab("1", "equation"), "eq:2": lab("2", "equation"), "eq:3": lab("3", "equation"),
    "alg:1": lab("1", "algorithm"), "asm:1": lab("1", "assumption"),
    # a \label in a sub-figure without caption: LaTeX has no number for it, cleveref prints the section around it
    "fig:panel": {"num": "5.3", "type": "subsection", "cref": "subsection", "count": "3", "prefix": "5", "only": "cref",
                  "tag": False},
}


def run(preamble, text):
    stats = {"unresolved_refs": 0, "unresolved_cites": 0}
    out = resolve_refs(preamble + "\n" + text, LABELS, stats)
    return out[len(preamble) + 1:], stats["unresolved_refs"]


def test_without_options_the_names_are_lower_case_and_abbreviated():
    pre = r"\usepackage{cleveref}"
    assert run(pre, r"\cref{sec:a}, \cref{fig:2}, \cref{eq:1}, \cref{tab:1}") == ("section~3, fig.~2, eq.~(1), table~1", 0)
    # at the start of a sentence: capital and spelled out
    assert run(pre, r"\Cref{fig:2}. \Cref{eq:1}. \Cref{sec:b}.") == ("Figure~2. Equation~(1). Section~3.1.", 0)


def test_capitalise_and_noabbrev_are_read_from_the_usepackage_line():
    assert run(r"\usepackage[capitalise,nameinlink]{cleveref}", r"\cref{fig:2} \cref{sec:a} \cref{eq:1} \cref{alg:1}") \
        == ("Fig.~2 Section~3 Eq.~(1) Algorithm~1", 0)
    assert run(r"\usepackage[capitalize, noabbrev]{cleveref}", r"\cref{fig:2} \cref{eq:1}") == ("Figure~2 Equation~(1)", 0)
    assert run(r"\usepackage[noabbrev]{cleveref}", r"\cref{fig:2} \cref{eq:1}") == ("figure~2 equation~(1)", 0)
    assert run(r"\PassOptionsToPackage{capitalise}{cleveref}\usepackage{cleveref}", r"\cref{tab:1}") == ("Table~1", 0)


def test_the_type_is_the_one_cleveref_wrote_not_a_guess_from_the_number():
    # su2026opdlm: "Section B.1" in the PDF (the class does not tell cleveref about the appendix), not "Appendix B.1"
    assert run(r"\usepackage[capitalise]{cleveref}", r"\cref{app:b} and \cref{app:c}") == ("Section~B.1 and Appendix~C", 0)


def test_a_label_only_cleveref_can_resolve_prints_with_cref_and_not_with_ref():
    # su2026opdlm: "Section 5.3 reports this trade-off" (was "?? reports")
    assert run(r"\usepackage[capitalise]{cleveref}", r"\cref{fig:panel} reports") == ("Section~5.3 reports", 0)
    assert run(r"\usepackage[capitalise]{cleveref}", r"Figure~\ref{fig:panel}") == ("Figure~??", 1)


def test_crefname_and_Crefname_give_each_other_their_first_letter():
    pre = r"\usepackage{cleveref}\crefname{section}{sec.}{secs.}\Crefname{figure}{Fig.}{Figs.}"
    assert run(pre, r"\cref{sec:a} \Cref{sec:a} \cref{fig:1} \Cref{fig:1}") == ("sec.~3 Sec.~3 fig.~1 Fig.~1", 0)
    # with capitalise the lower-case variant is the \Crefname as written
    assert run(r"\usepackage[capitalise]{cleveref}\Crefname{figure}{Fig.}{Figs.}", r"\cref{fig:1}") == ("Fig.~1", 0)
    # a subsection has the words of its section
    assert run(pre, r"\cref{sec:b}") == ("sec.~3.1", 0)


def test_crefformat_replaces_the_whole_reference_and_keeps_the_command_apart_from_a_letter():
    pre = r"\usepackage{cleveref}\crefname{section}{\S}{\S\S}\crefformat{section}{\S#2#1#3}"
    # wu2023ardiffusion: "\SA" would be an unknown command
    assert run(pre, r"\cref{sec:a} \cref{app:b}") == (r"\S{}3 \S{}B.1", 0)
    assert run(r"\usepackage{cleveref}\crefformat{equation}{Eq.~(#2#1#3)}", r"\cref{eq:2}") == ("Eq.~(2)", 0)
    # the format of one reference: several of them use the words
    assert run(pre, r"\cref{sec:a,sec:b}") == (r"\S\S~3 and~3.1", 0)


def test_creflabelformat_takes_the_parentheses_off_the_equations():
    pre = r"\usepackage[capitalize,noabbrev]{cleveref}\creflabelformat{equation}{#2\textup{#1}#3}"
    assert run(pre, r"\cref{eq:2}") == (r"Equation~\textup{2}", 0)


def test_a_font_switch_in_a_label_format_stays_inside_the_reference():
    # su2021roformer: without the group the rest of the paragraph came out in bold
    pre = r"\usepackage{cleveref}\crefdefaultlabelformat{#2\bfseries\upshape(#1)#3}"
    assert run(pre, r"in \cref{sec:a}. We then") == (r"in section~{\bfseries\upshape(3)}. We then", 0)


def test_several_labels_are_grouped_sorted_and_compressed_like_cleveref_does():
    pre = r"\usepackage{cleveref}"
    assert run(pre, r"\cref{fig:2,fig:1}") == ("figs.~1 and~2", 0)
    assert run(pre, r"\cref{eq:3,eq:1,eq:2}") == ("eqs.~(1) to~(3)", 0)
    assert run(pre, r"\cref{fig:1,fig:2,fig:3,fig:5}") == ("figs.~1 to~3 and~5", 0)
    assert run(pre, r"\cref{fig:5,fig:1,fig:3}") == ("figs.~1, 3 and~5", 0)
    assert run(pre, r"\Cref{fig:1,tab:1}") == ("Figure~1 and~table~1", 0)
    assert run(pre, r"\cref{fig:1,tab:1,eq:1}") == ("fig.~1, table~1, and~eq.~(1)", 0)
    # a section and a subsection read the same: one group
    assert run(pre, r"\cref{sec:a,sec:b}") == ("sections~3 and~3.1", 0)
    assert run(pre, r"\cref{fig:1,nope}") == ("fig.~1 and~??", 1)
    assert run(r"\usepackage[nosort]{cleveref}", r"\cref{eq:3,eq:1,eq:2}") == ("eqs.~(3), (1) and~(2)", 0)


def test_range_name_and_label_commands():
    pre = r"\usepackage{cleveref}"
    assert run(pre, r"\crefrange{eq:1}{eq:3} \Crefrange{fig:1}{fig:3}") == ("eqs.~(1) to~(3) Figures~1 to~3", 0)
    assert run(pre, r"\labelcref{eq:1,eq:3} this \namecref{sec:b}, \nameCref{fig:1}") == ("(1) and~(3) this section, Figure", 0)
    assert run(pre + r"\newcommand{\crefrangeconjunction}{--}", r"\crefrange{eq:1}{eq:3}") == ("eqs.~(1)--(3)", 0)


def test_multi_and_range_formats_of_the_paper():
    pre = (r"\usepackage{cleveref}\crefmultiformat{section}{\S\S#2#1#3}{ and~#2#1#3}{, #2#1#3}{, and~#2#1#3}"
           r"\crefrangeformat{section}{\S\S#3#1#4--#5#2#6}")
    # zheng2023reparameteri: "§§A and B" in the PDF
    assert run(pre, r"\cref{sec:a,app:b}") == (r"\S\S{}3 and~B.1", 0)
    assert run(pre, r"\crefrange{sec:a}{sec:b}") == (r"\S\S{}3--3.1", 0)


def test_a_type_nobody_named_prints_as_itself():
    assert run(r"\usepackage{cleveref}", r"\cref{asm:1} \Cref{asm:1}") == ("assumption~1 Assumption~1", 0)


def test_a_setting_inside_a_macro_definition_is_not_a_setting():
    cfg = parse_cleveref(r"\usepackage{cleveref}\newcommand{\mytype}[2]{\crefname{#1}{#2}{#2s}}\crefname{claim}{Claim}{Claims}")
    assert cfg.loaded and cfg.names == {"claim": ("Claim", "Claims")}


def test_without_cleveref_a_cref_of_the_paper_keeps_the_plain_names():
    labels = {"sec:x": {"num": "2.1", "type": "subsection"}, "eq:1": {"num": "1", "type": "equation"}}
    stats = {"unresolved_refs": 0}
    assert resolve_refs(r"\cref{sec:x} \cref{eq:1}", labels, stats) == "Section~2.1 Eq.~(1)"


def test_the_setup_of_the_class_and_style_files_is_brought_into_the_document(tmp_path):
    (tmp_path / "mystyle.cls").write_text(
        "\\LoadClass{article}\n\\RequirePackage[capitalise]{cleveref} % options\n\\RequirePackage{conf}\n")
    (tmp_path / "conf.sty").write_text(
        "\\crefname{table}{Tab.}{Tabs.}\n\\Crefname{table}{Table}{Tables}\n"
        "\\newcommand{\\x}[1]{\\crefname{#1}{a}{b}}\n\\makeatletter\\crefname{sec@x}{a}{b}\\makeatother\n")
    (tmp_path / "unused.sty").write_text("\\crefname{figure}{Pic.}{Pics.}\n")
    setup = local_cleveref_setup("\\documentclass[11pt]{mystyle}\n\\begin{document}\\end{document}", str(tmp_path))
    assert setup.splitlines() == [r"\usepackage[capitalise]{cleveref}", r"\crefname{table}{Tab.}{Tabs.}",
                                  r"\Crefname{table}{Table}{Tables}"]
    # zeng2025diffusionvl (CVPR style): "As shown in Tab. 1"
    assert run(setup, r"\cref{tab:1} \Cref{tab:1} \cref{fig:1}") == ("Tab.~1 Table~1 Fig.~1", 0)
