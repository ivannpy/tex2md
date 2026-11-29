import re, sys

src, dst = sys.argv[1:3]
T = open(src).read()
NB = '\xa0'


def rep(old, new, count=1):
    global T
    n = T.count(old)
    if n != count:
        sys.exit(f'expected {count}, found {n}: {old[:100]!r}')
    T = T.replace(old, new)


# 1. duplicated abstract: keep the LaTeX body version (bold 15x / 7,000x), drop the arXiv-metadata copy
m = re.search(r'## Abstract\n\n([^\n]+)\n\n\*\*Abstract:\*\*\n\n([^\n]+)\n', T)
assert m and 'requires 15x to 7,000x' in m.group(1) and '**15$\\times$**' in m.group(2)
T = T[:m.start()] + '## Abstract\n\n' + m.group(2) + '\n' + T[m.end():]

# 2. spurious equation number on the unnumbered OPDLM objective (Section 4.2)
rep('$$\\begin{equation*}\n\\tag{4.2}\n\\displaystyle', '$$\\begin{equation*}\n\\displaystyle')

# 3. cross-references worded as in the PDF
rep('. ?? reports this trade-off on MATH-500', '. Section' + NB + '5.3 reports this trade-off on MATH-500')
rep('inference. ?? shows that at a fixed threshold', 'inference. Section' + NB + '5.3 shows that at a fixed threshold')
for sec in ('B.1', 'B.3', 'A.3', 'A.2'):
    rep('Appendix' + NB + sec, 'Section' + NB + sec)
# body references only (captions use **Figura N.**)
cnt = 0
def figref(m):
    global cnt
    cnt += 1
    return 'Fig.' + NB + m.group(1)
T = re.sub(r'(?<!\*)Figure' + NB + r'(\d)', figref, T)
assert cnt == 5, cnt

# 4. pandoc-only syntax that common Markdown renders wrongly
n_off = T.count('OPDLM~off~')
T = T.replace('OPDLM~off~', 'OPDLM$_{\\text{off}}$')
n_cmt = T.count('<!-- -->')
T = T.replace('<!-- -->', '')

# 5. citations stay author-year (user decision); only fix the broken disambiguation of the two Austin et al. 2021 papers
rep('(Austin et al., 2021).', '(Austin et al., 2021a).')
rep('(Austin et al., 20212)', '(Austin et al., 2021b)')
rep('\nAustin et al. (2021). Jacob Austin, Daniel D Johnson', '\nAustin et al. (2021a). Jacob Austin, Daniel D Johnson')
rep('\nAustin et al. (20212). Jacob Austin, Augustus Odena', '\nAustin et al. (2021b). Jacob Austin, Augustus Odena')
rep('arXiv:2108.07732, 20212.', 'arXiv:2108.07732, 2021.')
assert '20212' not in T
open(dst, 'w').write(T)
print(f'ok: OPDLM_off {n_off}, html comments {n_cmt}')
