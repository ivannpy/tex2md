from tex2md.preprocess.equations import label_numbered_equations, tagging_macros


def labels(text):
    out, _ = label_numbered_equations(text)
    return out


def test_unlabelled_equation_gets_a_label():
    assert labels(r"\begin{equation}x=1\end{equation}") == r"\begin{equation}x=1\label{tex2md-eq-1}\end{equation}"


def test_labelled_unnumbered_and_starred_equations_are_left_alone():
    for src in (r"\begin{equation}x=1\label{eq:a}\end{equation}",
                r"\begin{equation}x=1\nonumber\end{equation}",
                r"\begin{equation*}x=1\end{equation*}",
                r"\begin{align*}a&=b\\c&=d\end{align*}",
                r"\begin{equation}x=1\tag{A}\end{equation}"):
        assert labels(src) == src


def test_each_numbered_row_of_an_align_gets_its_own_label():
    out = labels(r"\begin{align}a&=b\\c&=d\nonumber\\e&=f\\g&=h\end{align}")
    assert out.count("tex2md-eq-") == 3
    assert r"a&=b\label{tex2md-eq-1}\\c&=d\nonumber\\e&=f\label{tex2md-eq-2}\\g&=h\label{tex2md-eq-3}" in out
    # rows that already have a label of their own keep it (no second label)
    assert labels(r"\begin{align}a&=b\label{x}\\c&=d\end{align}").count("tex2md-eq-") == 1


def test_rows_inside_nested_environments_are_not_split():
    src = r"\begin{align}A&=\begin{pmatrix}1&2\\3&4\end{pmatrix}\\B&=C\end{align}"
    out = labels(src)
    assert out.count("tex2md-eq-") == 2 and r"\end{pmatrix}\label{tex2md-eq-1}\\B" in out


def test_trailing_empty_row_is_not_labelled_and_counter_continues():
    out, nxt = label_numbered_equations(r"\begin{gather}a=b\\c=d\\\end{gather}\begin{equation}z\end{equation}", start=5)
    assert out.count("tex2md-eq-") == 3 and nxt == 8


def test_alignat_argument_and_multline():
    out = labels(r"\begin{alignat}{2}a&=b&c&=d\end{alignat}\begin{multline}a+\\b\end{multline}")
    assert out.count("tex2md-eq-") == 2


def test_align_with_an_author_label_and_nonumber_gets_no_label_of_ours():
    # the label written on the row without number is the label of the next row, which amsmath numbers: it goes there
    src = r"\begin{align}\label{eq:a}x&=1\nonumber\\y&=2\end{align}"
    assert labels(src) == r"\begin{align}x&=1\nonumber\\y&=2\label{eq:a}\end{align}"
    numbered_first = r"\begin{align}\label{eq:a}x&=1\\y&=2\nonumber\end{align}"
    assert labels(numbered_first) == numbered_first


def test_comments_are_not_read_as_equations_labels_or_row_ends():
    src = ("%\\begin{equation}\n\\begin{align}\n a &= b % old: c \\\\\n   &+ c \\\\\n d &= e % \\label{no}\n\\end{align}\n"
           "%\\end{equation}\n\\begin{equation} z % \\nonumber\n\\end{equation}")
    out, nxt = label_numbered_equations(src)
    assert out.count("\\label{tex2md-eq-") == 3 and nxt == 4
    assert "% old: c \\\\\n   &+ c \\label{tex2md-eq-1}\\\\" in out        # the "\\" in the comment ends no row
    assert "%\\begin{equation}" in out and "%\\end{equation}" in out


def test_latex_shown_in_a_listing_is_not_labelled():
    src = "\\begin{verbatim}\n\\begin{equation} shown \\end{equation}\n\\end{verbatim}\n\\begin{equation}x\\end{equation}"
    out, nxt = label_numbered_equations(src)
    assert out.count("\\label{tex2md-eq-") == 1 and "shown \\end{equation}" in out and nxt == 2


def test_an_equation_environment_inside_a_macro_definition_is_not_labelled():
    text = "\\newcommand{\\be}{\\begin{equation}}\n\\newcommand{\\ee}{\\end{equation}}\n\\be x \\label{eq:a} \\ee\n"
    assert label_numbered_equations(text) == (text, 1)


def test_a_pending_label_goes_to_the_equation_that_numbers_it():
    # sahoo2025duo: \label and \nonumber in one align. amsmath gives the label to the next equation it numbers
    # (the PDF prints "(44)" there); a label of ours on it made amsmath drop the author's, and the reference
    # printed ??. The author's label is moved onto that equation, so its \tag lands where the PDF has the number
    src = (r"\begin{align}\label{eqn:model} x = \begin{cases} a, & b \nonumber \\ c, & d \end{cases}\end{align} where "
           r"\begin{align} \beta &= 1, \\ \gamma &= 2 \end{align}")
    assert labels(src) == (r"\begin{align} x = \begin{cases} a, & b \nonumber \\ c, & d \end{cases}\end{align} where "
                           r"\begin{align} \beta &= 1, \label{eqn:model}\\ \gamma &= 2 \label{tex2md-eq-1}\end{align}")
    # a label in align* waits for the next numbered row of an alignment too
    src = r"\begin{align*} p &\propto q \label{eq:sum} \end{align*} text \begin{align} a &= b \\ c &= d \end{align}"
    assert labels(src) == (r"\begin{align*} p &\propto q  \end{align*} text "
                           r"\begin{align} a &= b \label{eq:sum}\\ c &= d \label{tex2md-eq-1}\end{align}")
    # a row with a label of its own keeps it: amsmath drops the pending one there, and it stays where it was
    own = r"\begin{align*} a \label{x} \end{align*} \begin{align} b \label{y} \end{align}"
    assert labels(own) == own
    # an equation, equation* or \[ \] discards a pending label (TeX Live 2026: \ref prints ??): nothing is moved,
    # and the next equation gets its label as usual
    for display in (r"\begin{equation} b \end{equation}", r"\[ b \]", r"\begin{equation*} b \end{equation*}"):
        src = r"\begin{align*} a \label{x} \end{align*} " + display + r" \begin{align} c \end{align}"
        want = src.replace(r"b \end{equation}", r"b \label{tex2md-eq-1}\end{equation}")
        last = "tex2md-eq-2" if "eq-1" in want else "tex2md-eq-1"
        assert labels(src) == want.replace(r"c \end", r"c \label{" + last + r"}\end")
    # the optional argument of a row end is not the start of \[ \]
    out = labels(r"\begin{align*} a \label{x} \\[2pt] b \end{align*} \begin{align} c \end{align}")
    assert "tex2md-eq" not in out and r"c \label{x}\end{align}" in out
    # a label nothing takes stays where the author wrote it
    alone = r"\begin{align*} a \label{x} \end{align*} the end"
    assert labels(alone) == alone


def test_with_autonum_the_labels_of_the_author_stay_where_they_are():
    # uno2026: autonum numbers a row because it carries a label that is cited. The restated equation has its label
    # on the row with \nonumber and is not numbered in the PDF; moved to the second row it took number (8)
    src = r"\begin{align}\label{eqn:psi} & a \nonumber \\ & = b. \end{align} \begin{align} c \end{align}"
    out, _ = label_numbered_equations(src, pending_labels=False)
    assert out == src.replace(r"c \end", r"c \label{tex2md-eq-1}\end")


def test_a_row_tagged_by_a_macro_of_the_paper_keeps_its_label():
    # kingma2014vae: \newcommand{\eqnr}{\addtocounter{equation}{1}\tag{\theequation}} numbers a row of align*.
    # Its \label is the label of that number, not a pending one: moved to the next align, "eq. (3)" printed (5)
    setup = ("\\newcommand{\\eqnr}{\\addtocounter{equation}{1}\\tag{\\theequation}}\n"
             "\\newcommand\\numberthis{\\refstepcounter{equation}\\tag{\\theequation}}\n"
             "\\def\\tagged#1{\\tag{#1}}\n"
             "\\newcommand{\\plain}[1]{\\mathbf{#1}}  % \\tag in a comment\n"
             "\\newcommand{\\eqnrx}{x}\n")
    assert tagging_macros(setup) == {"eqnr", "numberthis", "tagged"}
    src = (r"\begin{align*} L &= -D + E \eqnr\label{eq:bound}\end{align*} text "
           r"\begin{align} a &= b \end{align}")
    out, _ = label_numbered_equations(src, tagging={"eqnr"})
    assert out == src.replace(r"b \end", r"b \label{tex2md-eq-1}\end")
    # without knowing the macro the label is taken for a pending one (what went wrong)
    assert r"b \label{eq:bound}\end" in labels(src)
    # a row of a numbered align that the macro tags gets no label of ours
    src = r"\begin{align} a &= b \eqnr \\ c &= d \end{align}"
    assert label_numbered_equations(src, tagging={"eqnr"})[0] == src.replace(r"d \end", r"d \label{tex2md-eq-1}\end")


def test_a_moved_label_leaves_no_empty_line():
    # sahoo2025duo: the label on a line of its own must not leave an empty line behind (a \par inside align)
    src = "\\begin{align}\n    a &= b \\nonumber\n    \\label{eq:post}    \n    \\\\\n    c &= d\n\\end{align}"
    assert labels(src) == "\\begin{align}\n    a &= b \\nonumber\n    \\\\\n    c &= d\n\\label{eq:post}\\end{align}"
