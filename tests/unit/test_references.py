from tex2md.preprocess.references import expand_wrappers, hyperref_to_text, resolve_refs

LABELS = {"fig:a": {"num": "3a", "type": "subfigure"}, "sub@fig:a": {"num": "a", "type": ""},
          "fig:b": {"num": "4b", "type": "subfigure"}, "eq:1": {"num": "1", "type": "equation"},
          "eq:3": {"num": "3", "type": "equation"}, "sec:x": {"num": "2.1", "type": "subsection"}}


def run(text):
    stats = {"unresolved_refs": 0, "unresolved_cites": 0}
    return resolve_refs(text, LABELS, stats), stats["unresolved_refs"]


def test_subref_gives_the_letter_of_the_subfigure():
    assert run(r"See \subref{fig:a} and (\subref{fig:b})") == ("See (a) and (b)", 0)


def test_cleveref_range_labelcref_and_name_commands():
    assert run(r"\crefrange{eq:1}{eq:3}") == ("Eqs.~(1) to (3)", 0)
    assert run(r"\labelcref{eq:1,eq:3}") == ("(1) and (3)", 0)
    assert run(r"this \namecref{sec:x}, \nameCref{sec:x}") == ("this section, Section", 0)
    assert run(r"\Cref{sec:x} \cref{eq:1,eq:3}") == ("Section~2.1 Eqs.~(1) and (3)", 0)


def test_an_unknown_label_counts_and_prints_question_marks():
    assert run(r"\ref{nope} and \eqref{eq:1}") == ("?? and (1)", 1)


def test_a_key_written_with_a_text_macro_is_found_as_latex_wrote_it_to_the_aux():
    labels = {"alg:OeMDM{}-train": {"num": "1", "type": "algorithm"},
              "eq:LoMDM{}_loss": {"num": "3", "type": "equation"}}
    stats = {"unresolved_refs": 0}
    text = "\\def\\framework{OeMDM}\n\\def\\method{LoMDM}\nAlgorithm~\\ref{alg:\\framework{}-train} and \\eqref{eq:\\method{}_loss}"
    out = resolve_refs(text, labels, stats)
    assert out.endswith("Algorithm~1 and (3)") and stats["unresolved_refs"] == 0


def test_wrappers_with_two_arguments_and_through_other_wrappers():
    # allenzhu2023: \figref{x} -> \myref{Figure}{x} -> \hyperref[x]{Figure~\ref*{x}}
    src = (r"\newcommand{\myref}[2]{\mbox{\hyperref[#2]{#1~\ref*{#2}}}}" "\n" r"\newcommand{\figref}[1]{\myref{Figure}{#1}}"
           "\n" r"\def\eqn#1{Eq.~\eqref{#1}}" "\n" r"See \figref{fig:a}, \myref{Table} {tab:b} and \eqn{e1}.")
    out = expand_wrappers(src).rsplit("\n", 1)[1]
    assert out == (r"See \mbox{\hyperref[fig:a]{Figure~\ref*{fig:a}}}, \mbox{\hyperref[tab:b]{Table~\ref*{tab:b}}}"
                   r" and Eq.~\eqref{e1}.")


def test_hyperref_keeps_its_text():
    assert hyperref_to_text(r"in \hyperref[fig:a]{Figure~\ref*{fig:a}} and \hyperref [s]{here}") == \
        r"in {Figure~\ref*{fig:a}} and {here}"


def test_a_key_with_commas_is_one_label():
    # brown2020gpt3: \ref{section:Language Modeling, Cloze, and Completion Tasks}
    labels = {"section:Language Modeling, Cloze, and Completion Tasks": {"num": "3.1", "type": "subsection"},
              "a": {"num": "1", "type": "figure"}, "b": {"num": "2", "type": "figure"}}
    stats = {"unresolved_refs": 0, "unresolved_cites": 0}
    out = resolve_refs(r"In Section \ref{section:Language Modeling, Cloze, and Completion Tasks}; \cref{a,b}.", labels, stats)
    assert out == "In Section 3.1; Figures~1 and 2." and stats["unresolved_refs"] == 0


def test_a_key_in_double_braces_is_the_key():
    # zhang2025tcsm: "the objective in~\cref{{eq:cfm_data_loss}}" printed ??
    assert run(r"in~\cref{{eq:1}} and \eqref{{eq:3}}") == ("in~Eq.~(1) and (3)", 0)
