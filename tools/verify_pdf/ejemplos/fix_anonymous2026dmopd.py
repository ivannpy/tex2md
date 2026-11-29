import re, sys

src, dst, t4, t5 = sys.argv[1:5]
T = open(src).read()


def rep(old, new, count=1):
    global T
    n = T.count(old)
    if n != count:
        sys.exit(f'expected {count} occurrence(s), found {n}: {old[:90]!r}')
    T = T.replace(old, new)


def sub(pat, new, count=1, flags=re.S):
    global T
    T2, n = re.subn(pat, new, T, flags=flags)
    if n != count:
        sys.exit(f'regex expected {count}, got {n}: {pat[:90]!r}')
    T = T2


# ---------- front matter area / headings ----------
rep('# Anonymous authors\nPaper under double-blind review\n', 'Anonymous authors. Paper under double-blind review.\n')
rep('\n# ABSTRACT\n', '\n# Abstract\n')
headings = {
    '# 2 BACKGROUND AND RELATED WORK': '# 2 Background and Related Work',
    '# 3 MATCHING INTERMEDIATE PREDICTIONS CAN MISS AN ATTAINABLE DISTRIBUTION': '# 3 Matching Intermediate Predictions Can Miss an Attainable Distribution',
    '# 4 DISTRIBUTION MATCHING OPD': '# 4 Distribution Matching OPD',
    '## 4.2 ESTIMATING COMPLETED-TEXT FEEDBACK': '## 4.2 Estimating completed-text feedback',
    '## 4.3 DECOMPOSING FEEDBACK INTO ACTION CREDIT': '## 4.3 Decomposing feedback into action credit',
    '## 4.4 DEFINING THE SAMPLED ACTIONS': '## 4.4 Defining the sampled actions',
    '## 4.5 ASSEMBLING THE TRAINING LOSS': '## 4.5 Assembling the training loss',
    '# 5 EXPERIMENTS': '# 5 Experiments',
    '## 5.1 GENERATION QUALITY': '## 5.1 Generation quality',
    '## 5.2 QUALITY-EFFICIENCY FRONTIER': '## 5.2 Quality–efficiency frontier',
    '# 6 CONCLUSION': '# 6 Conclusion',
    '# AI USE STATEMENT': '# AI Use Statement',
    '#### REPRODUCIBILITY STATEMENT': '# Reproducibility Statement',
    '#### ETHICS STATEMENT': '# Ethics Statement',
    '# A ANALYSIS AND DERIVATIONS': '# A Analysis and Derivations',
    '## A.1 AN ATTAINABLE TARGET AND AN INCORRECT MASKED-ELBO OPTIMUM': '## A.1 An attainable target and an incorrect masked-ELBO optimum',
    "## A.2 A STABLE INCORRECT OUTPUT UNDER OPDLM'S TOKEN-LEVEL UPDATE": "## A.2 A stable incorrect output under OPDLM's token-level update",
    '## A.3 ON-POLICY DRIFT WITHOUT CHANGING SELECTION OR STEP COUNT': '## A.3 On-policy drift without changing selection or step count',
    '## A.4 TERMINAL-DISTRIBUTION GRADIENT': '## A.4 Terminal-distribution gradient',
    '## A.5 COMPLETED-TEXT MATCHING MAKES THE TARGET A STABLE OPTIMUM': '## A.5 Completed-text matching makes the target a stable optimum',
    '## A.7 AUXILIARY-DENSITY ERROR': '## A.7 Auxiliary-density error',
    '#### B PRACTICAL RECIPE AND REPRODUCIBILITY': '# B Practical Recipe and Reproducibility',
    '## B.1 DECODER ACTION LAW AND TERMINAL EMISSIONS': '## B.1 Decoder action law and terminal emissions',
    '## B.2 COMPLETE REGULARIZER AND POLICY UPDATE': '## B.2 Complete regularizer and policy update',
    '## B.3 Managing training—inference mismatch': '## B.3 Managing training–inference mismatch',
    '## B.4 TRAINING DATA, COMPARISON CONTROLS, AND TOKEN BUDGET': '## B.4 Training data, comparison controls, and token budget',
    '## B.5 REPORTED TRAINING CONFIGURATION': '## B.5 Reported training configuration',
    '# C EFFICIENT REPLAY AND BLOCK-DIFFUSION EXECUTION': '# C Efficient Replay and Block-Diffusion Execution',
    '## C.1 PACKING CLEAN CONTEXT AND DYNAMIC BLOCKS': '## C.1 Packing clean context and dynamic blocks',
    '## C.2 REARRANGING ADJACENT-TRANSITION GRADIENTS': '## C.2 Rearranging adjacent-transition gradients',
    '## C.3 CACHE REFRESH AND THE NEXT BLOCK': '## C.3 Cache refresh and the next block',
    '## C.4 NUMERICAL REPLAY AND DISTRIBUTED NORMALIZATION': '## C.4 Numerical replay and distributed normalization',
    '# D REVEAL-ORDER DIAGNOSTIC PROTOCOL': '# D Reveal-Order Diagnostic Protocol',
    '# E EVALUATION PROTOCOL AND COMPLETE RESULTS': '# E Evaluation Protocol and Complete Results',
    '## E.1 TRAINING-BENCHMARK PROMPT OVERLAP AUDIT': '## E.1 Training–benchmark prompt overlap audit',
    '# F COMPLETE 1.7B MODEL EVALUATIONS': '# F Complete 1.7B Model Evaluations',
    '# G ADDITIONAL BENCHMARKS, EXTENDED-BUDGET STUDIES, AND COMPLETE 4B FRONTIER': '# G Additional Benchmarks, Extended-Budget Studies, and Complete 4B Frontier',
    '## G.1 OPDLM-MATH EVALUATION AND EXTENDED 16K/32K BUDGET STUDY': '## G.1 OPDLM-MATH Evaluation and Extended 16K/32K Budget Study',
    '#### H ABLATIONS: WHERE THE GAINS COME FROM': '# H Ablations: Where the Gains Come From',
    '## H.1 4B OBJECTIVE CONTROLS AND TRAINING TRAJECTORIES': '## H.1 4B objective controls and training trajectories',
    '## H.2 TEACHER LIKELIHOOD AND AUXILIARY DENSITY TRACKING': '## H.2 Teacher likelihood and auxiliary density tracking',
    '## H.3 EMPIRICAL GRADIENT VARIABILITY': '## H.3 Empirical gradient variability',
    '## H.4 CONTROLLED 1.7B ABLATIONS': '## H.4 Controlled 1.7B ablations',
    '#### I WALL-CLOCK MEASUREMENTS': '# I Wall-Clock Measurements',
    '# J LIMITATIONS': '# J Limitations',
    '#### Algorithm 1: DM-OPD: training cycle': '**Algorithm 1: DM-OPD: training cycle**',
}
for o, n in headings.items():
    rep('\n' + o + '\n', '\n' + n + '\n')

# ---------- split paragraphs and figure debris ----------
sub(r'(\(Section 4\)\. A self-)\n\n```\n\\begin\{split\}.*?\n```\n\n(Figure 3: [^\n]*)\n\n(consistency regularizer[^\n]*)\n',
    lambda m: m.group(1) + m.group(3) + '\n\n' + m.group(2) + '\n')
rep('masked diffusion models into one-\n\nstep generators', 'masked diffusion models into one-step generators')
sub(r'(Probabilistic retention and replacement provide)\n\n(Figure 5: [^\n]*)\n\n(gradients through both[^\n]*)\n',
    lambda m: m.group(1) + ' ' + m.group(3) + '\n\n' + m.group(2) + '\n')
sub(r'(versus 49\.02% for)\n\n,\n\n(.*?\n)\n(the matched-decoder OPDLM-loss control and 50\.70%[^\n]*)\n',
    lambda m: m.group(1) + ' ' + m.group(3) + '\n\n' + m.group(2))
rep('\n\nTagonar entries\n', '\n')
rep('increase the both-masked country\n\nprobability from b=.5', 'increase the both-masked country probability from b=.5')
rep('given that shared history, but\n\nfuture refinements couple', 'given that shared history, but future refinements couple')
rep('even with the same weights and\n\niteration count. Alignment', 'even with the same weights and iteration count. Alignment')
sub(r'(the earlier position 2 \(" with")\n\n```\n1134 \\rightarrow " about"\) and position 4 \(":\\n" \\rightarrow " number"\) (are revised in Iteration 2 to form \[" data", " about", " the", " number"\]\.)\n```\n',
    lambda m: m.group(1) + ' → " about") and position 4 (":\\n" → " number") ' + m.group(2) + '\n')
rep('columns +7..+10)\n\nand Block 59', 'columns +7..+10) and Block 59')
rep('learned refinement-step embedding. We chose\n', 'learned refinement-step embedding. We chose commonly used post-training hyperparameters without an objective-specific tuning sweep. The matched-decoder OPDLM-loss control uses the same student optimizer settings; native OPDLM retains its released learning rate and minibatch schedule (Appendix H.1).\n')
rep('\ncommonly used post-training hyperparameters without an objective-specific tuning sweep. The matched-decoder OPDLM-loss control uses the same student optimizer settings; native OPDLM retains its released learning rate and minibatch schedule (Appendix H.1).\n\n', '\n')
sub(r'(The clean stream supplies completed prefixes)\n\n(Figure 9: [^\n]*)\n\n(shared by later blocks;[^\n]*)\n',
    lambda m: m.group(1) + ' ' + m.group(3) + '\n\n' + m.group(2) + '\n')
rep('adjacent trainable forwards simultaneously\n\nmerely to evaluate', 'adjacent trainable forwards simultaneously merely to evaluate')
rep('step 400 non-thinking-trained\n\ncheckpoints in Table 20)', 'step 400 non-thinking-trained checkpoints in Table 20)')
sub(r'(Its scores are close to those of our main)\n\n(Table 27: .*?)\n\n(1\.7B student \(C, 197 updates\)[^\n]*)\n',
    lambda m: m.group(1) + ' ' + m.group(3) + '\n\n' + m.group(2) + '\n')
rep('bold marks intervals excluding\n', 'bold marks intervals excluding zero.\n')
rep('mem\\_fraction\\_static=0.5 pool-\n\nallocation setting.', 'mem\\_fraction\\_static=0.5 pool-allocation setting.')
sub(r' \$\\begin\{tabular\}\{l+\$ \n\n', '')
# appendix H intro continues on p41; footnote of G.1 belongs after its paragraph
rep('token-stream accounting,\n\n<sup>1</sup>OPDLM mathematics-evaluation script, commit 3bb8bf60, lines 46–49.\n',
    'token-stream accounting, held-out teacher and auxiliary NLL diagnostics, frozen-checkpoint minibatch-gradient agreement measurements, early-stage guard dynamics, and the full 1.7B ablation suite.\n')
rep('from the released mathematics-evaluation script, and static', 'from the released mathematics-evaluation script,¹ and static')
sub(r'(still hit the cap before emitting a final boxed answer\.\n)', lambda m: m.group(1) + '\n¹ OPDLM mathematics-evaluation script, commit 3bb8bf60, lines 46–49.\n')

# ---------- equations ----------
rep('$$q(00) = .94,$$\n  $q(11) = .04,$   $q(01) = q(10) = .01.$  (1)',
    '$$q(00) = .94, \\qquad q(11) = .04, \\qquad q(01) = q(10) = .01. \\tag{1}$$')
rep('\\mathbb{E}_{c,x \\sim p_a^{\\text{text}}}', '\\mathbb{E}_{c,x \\sim p_{\\theta}^{\\text{text}}}')
rep('\\sum_{j \\in V_b: j > i} d_j', '\\sum_{j \\in V_b: j \\geq i} d_j')
rep('c_i = p(C = 0 \\mid M, N = j), d_i = p(N = 0 \\mid C = j, M)', 'c_j = p(C = 0 \\mid M, N = j), d_j = p(N = 0 \\mid C = j, M)')
rep('$$\\begin{array}{c|ccccccccccccccccccccccccccccccccccc$$',
    '$$\\begin{array}{l|cccccc} & a & b & c_0 & c_1 & d_0 & d_1 \\\\ \\hline \\text{Target-matching} & 91/100 & 1/2 & 7/9 & 1/9 & 181/182 & 1/5 \\\\ \\text{ELBO optimum} & 19/20 & 19/20 & 94/95 & 1/5 & 94/95 & 1/5 \\end{array} \\tag{14}$$')
rep('$$\\nabla J = \\sum \\nabla p(x)', '$$\\nabla J = \\sum_{x} \\nabla p(x)')
rep('\\mu_A = \\frac{1}{N} \\sum_{i} A_j^{\\text{raw}}, \\qquad \\sigma_A^2 = \\frac{1}{N} \\sum_{i} (A_j^{\\text{raw}}',
    '\\mu_A = \\frac{1}{N} \\sum_{j} A_j^{\\text{raw}}, \\qquad \\sigma_A^2 = \\frac{1}{N} \\sum_{j} (A_j^{\\text{raw}}')
rep('$R_b = \\sum_{i \\in V_b} d_i$', '$R_b = \\sum_{j \\in V_b} d_j$')
rep('$d_j = \\log q_j \\log p_j$', '$d_j = \\log q_j - \\log p_j$')
rep('\\simeq .9882280100. (22)$$', '\\simeq .9882280100. \\tag{22}$$')
rep('b_{\\star})b_{\\star}(1-b_{\\star}), \\qquad (24)$$', 'b_{\\star})b_{\\star}(1-b_{\\star}), \\tag{24}$$')
rep('(d_{1} - r_{1}).$$\n\n$$(21)$$\n', '(d_{1} - r_{1}). \\tag{21}$$\n')
rep('\\text{KL}(p^{\\text{after}} || q)', '\\text{KL}(p^{\\text{after}} \\| q)')
# stray "(N)" lines after display math -> \tag{N}
lines = T.split('\n')
out = []
for i, l in enumerate(lines):
    m = re.fullmatch(r'\s*\((\d{1,2})\)\s*', l)
    if m:
        k = len(out) - 1
        while k >= 0 and out[k].strip() == '':
            k -= 1
        if k >= 0 and out[k].rstrip().endswith('$$') and '\\tag' not in out[k]:
            out[k] = out[k].rstrip()[:-2].rstrip() + ' \\tag{' + m.group(1) + '}$$'
            while out and out[-1].strip() == '' and len(out) - 1 > k:
                out.pop()
            continue
    out.append(l)
T = '\n'.join(out)
if '\\tag{11}' not in T:
    rep('{\\text{suppress mismatched concentration}} \\right], \\tag{11}$$', '{\\text{suppress mismatched concentration}} \\right], \\tag{11}$$')

# ---------- Algorithm 1 ----------
sub(r'1\.  \$\\theta_\{\\rm beh\} \\leftarrow \{\\rm Sync\}\(\\theta\)\$ \n.*?\(\\mathcal\{B\}_\{\\theta\}; \\ell, A, \\omega\)\$\n',
    lambda m: '\n'.join([
        '1. $\\theta_{\\rm beh} \\leftarrow {\\rm Sync}(\\theta)$',
        '2. $\\mathcal{B}_{\\theta}, \\{\\mathcal{B}_{\\psi}^{(k)}\\}_{k=1}^{4} \\leftarrow \\text{Generate}(\\theta_{\\text{beh}})$ — *separate policy and density samples*',
        '3. **for** $k = 1, \\dots, 4$: $\\psi \\leftarrow \\psi - \\gamma_{\\psi} \\nabla_{\\psi} \\mathcal{L}_{\\text{aux}}(\\mathcal{B}_{\\psi}^{(k)})$',
        '4. $d_i \\leftarrow \\operatorname{sg}[\\log q_\\phi(x_i \\mid c, x_{< i}) - \\log \\hat{p}_\\psi(x_i \\mid c, x_{< i})]$ — *score final text*',
        '5. $A \\leftarrow \\mathcal{P}(\\text{Credit}(\\text{clip}(d, -C_{\\text{clip}}, C_{\\text{clip}})))$ — *Eq. (8)*',
        '6. $\\ell^{\\text{old}} \\leftarrow \\text{sg}[\\text{Replay}_{\\theta}(\\tau)]$ — *freeze the reference*',
        '7. $\\ell \\leftarrow \\text{Replay}_{\\theta}(\\tau), \\quad (r, \\omega) \\leftarrow \\text{Eq. (44)}$',
        '8. $\\theta \\leftarrow \\theta - \\gamma_{\\theta} \\nabla_{\\theta} \\mathcal{L}_{\\text{DM-OPD}}(\\mathcal{B}_{\\theta}; \\ell, A, \\omega)$',
    ]) + '\n')

# ---------- Table 3 ----------
def q(tok, idn, bold=False):
    s = f'`"{tok}"` ({idn})'
    return f'**{s}**' if bold else s
t3 = ['| Step / Block | Pass | Position 1 | Position 2 | Position 3 | Position 4 |', '|---|---|---|---|---|---|',
      '| **(a) Non-left-to-right within-block refinement (later positions already settled in Iteration 1 while earlier Position 2 changes in Iteration 2)** |  |  |  |  |  |']
def blk(label, it1, it2):
    t3.append(f'| {label} | Iter. 1 | ' + ' | '.join(q(*c) for c in it1) + ' |')
    t3.append('|  | Iter. 2 | ' + ' | '.join(q(*c) for c in it2) + ' |')
blk('Step 2440, Block 6 (line 74673, score 0)', [(' a', 264), (' than', 1091), (' of', 315), (' candy', 31556)],
    [(' a', 264), (' bag', 8968, True), (' of', 315), (' candy', 31556)])
blk('Step 2320, Block 2 (line 71325, score 1)', [(' data', 821), (' with', 448), (' the', 279), (':\\n', 510)],
    [(' data', 821), (' about', 911, True), (' the', 279), (' number', 1372, True)])
t3.append('| **(b) Complete eight-block trace at Step 2500 (lines 76344–76351, score 1; Iteration 2 revises 9/28 active tokens across all 7/7 full blocks)** |  |  |  |  |  |')
un = '`<unset>` (-1)'
t3.append(f'| Step 2500, Block 0 (line 76344) | Iter. 1 | {un} | {un} | ' + q('We', 1654) + ' | ' + q(' are', 525) + ' |')
t3.append(f'|  | Iter. 2 | {un} | {un} | ' + q('We', 1654) + ' | ' + q(' are', 525) + ' |')
B = [
    (1, 76345, [(' given', 2661), (' a', 264), (' problem', 3491), (' villages', 32789)], [None, None, None, (' involving', 15860)]),
    (2, 76346, [(' the', 279), (' set', 738), (' of', 315), (' A', 362)], [None, None, None, (' residents', 10826)]),
    (3, 76347, [(' in', 304), (' A', 362), ('ime', 545), (' with', 448)], [None, None, None, ('ville', 7919)]),
    (4, 76348, [(',', 11), (' and', 323), (' are', 525), (' can', 646)], [None, None, None, (' asked', 4588)]),
    (5, 76349, [(' to', 311), (' find', 1477), (' how', 1246), (' how', 1246)], [None, None, None, (' many', 1657)]),
    (6, 76350, [(' residents', 10826), (' **', 3070), (' **', 3070), (' **', 3070)], [None, None, ('own', 779), (' all', 678)]),
    (7, 76351, [(' four', 3040), (' of', 315), (' of', 315), (' things', 2513)], [None, None, (' the', 279), (' items', 3589)]),
]
for b, line, it1, ch in B:
    it2 = [(c[0], c[1], True) if c else it1[k] for k, c in enumerate(ch)]
    blk(f'Step 2500, Block {b} (line {line})', it1, it2)
sub(r'(Highlighted bold cells mark positions revised in Iteration 2\.\n\n)\| Step / Block .*?\n\n(To show how two-iteration)',
    lambda m: m.group(1) + '\n'.join(t3) + '\n\n' + m.group(2))

# ---------- Tables 4 and 5 (rebuilt from the PDF text layer) ----------
tab4 = open(t4).read().rstrip('\n')
tab5 = open(t5).read().rstrip('\n')
leg = ('Legend: `Iter.1` = 1st-pass parallel draft (tinted if replaced); `Iter.2` = committed 2nd-pass token (highlighted if revised). '
       '`Tok.ID` = Qwen3 token ID (first\\_id→second\\_id when revised); thin rules = token boundaries; thick rules = 4-token block boundaries. '
       '␣ = explicit space; `\\n`, `\\t` = newline, tab. **Total revised in Iter. 2: {n}.**')
sub(r'(Highlighted bold teal cells in Iter\.2 mark revised tokens \(62 total across the 256 positions\)\.\n\n)\| Pos / Blk .*?\n\n(Table 5: )',
    lambda m: m.group(1) + tab4 + '\n\n' + leg.format(n='62/256 (24.2%)') + '\n\n' + m.group(2))
sub(r'(Table 5: Full 256-token B4I2 decoding trace for the non-thinking-trained 4B student[^\n]*\n\n)\| Pos / Blk .*?\n\n(\*\*Algorithm 1)',
    lambda m: m.group(1) + tab5 + '\n\n' + leg.format(n='61/256 (23.8%)') + '\n\n' + m.group(2))
sub(r'Table 5: Full 256-token B4I2 decoding trace for the non-thinking-trained 4B student[^\n]*',
    lambda m: ('Table 5: Full 256-token B4I2 decoding trace for the non-thinking-trained 4B student (step 2502, non-thinking prompt, T=1, AIME2024 question 0; 61/256 tokens revised in Iteration 2). '
               'Formatted identically to Table 4, with `Iter.1` proposals, between-line vocabulary IDs (`Tok.ID`), and committed `Iter.2` outputs across all 256 captured positions (`B00–B64`). '
               'Thick vertical lines after columns +2, +6, and +10 mark four-token block boundaries; thin vertical lines mark individual token boundaries. '
               'Note non-left-to-right within-block revisions such as Block 38 (row `145-156`, columns +7..+10: [" a", " a", " a", " candy"] → [" a", " bag", " of", " candy"], '
               'where position 4 is already settled in `Iter.1` while earlier positions 2 and 3 change in `Iter.2`); at position 170 (Block 42, row `169-180` col +2), '
               '`<U+C30D>` denotes the single-token Hangul piece (`U+C30D`, token ID `144342`) sampled at T=1 in `Iter.1` and revised to ":" (token ID 25) in `Iter.2`.'))
rep('B01 $\\rightarrow$ B63 are full four-token blocks', 'B01–B63 are full four-token blocks')
rep('Explicit spaces inside token pieces are shown as and newlines as \\n.', 'Explicit spaces inside token pieces are shown as ␣ and newlines as \\n.')
rep('first\\_id $\\rightarrow$ second\\_id replacement', 'first\\_id→second\\_id replacement')

# ---------- Table 9 ----------
rep('Clustered permutation comparison First full block Second full block\nFirst-position distribution 0.50005 0.00640\nOrdered first-pair distribution 0.29307 0.00050\nMean reveal-rank profile 0.23098 0.00120\n',
    '| Clustered permutation comparison | First full block | Second full block |\n|---|---|---|\n| First-position distribution | 0.50005 | 0.00640 |\n| Ordered first-pair distribution | 0.29307 | 0.00050 |\n| Mean reveal-rank profile | 0.23098 | 0.00120 |\n')

# ---------- other tables ----------
rep('| GPQA MMLU', '| GPQA MMLU', 0)
rep('| MATH500 | **GPQA** |', '| MATH500 | GPQA        |')
rep('| 8K generation limit (8,192 toker                    | ıs, supp | orting set | ting)  |', '| 8K generation limit (8,192 tokens, supporting setting) |          |            |        |')
rep('| IFEval | Human Eval | Macro |', '| IFEval | HumanEval  | Macro |')
sub(r'\|\s+\|\s+\| AIM\s+\| E24\s+\| AIME25 \|\s+\| GSM8K \|\s+\| MATH500 \|\s+\| GPÇ\s+\| QA\s+\|\n\|[-|]+\|\n\| Model \(1\.7B\)\s+\| Decoder\s+\| Score \| TPF\s+\| Score\s+\| TPF\s+\| Score \| TPF\s+\| Score\s+\| TPF\s+\| Score \| TPF\s+\|\n',
    '| Model (1.7B) | Decoder | AIME24 Score | AIME24 TPF | AIME25 Score | AIME25 TPF | GSM8K Score | GSM8K TPF | MATH500 Score | MATH500 TPF | GPQA Score | GPQA TPF |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n')
rep('static four-three-, and two-iteration schedules', 'static four-, three-, and two-iteration schedules')
rep('| Thinking evaluation; 4,096 response tok        | ens    |', '| Thinking evaluation; 4,096 response tokens     |        |')
sub(r'\| 8 +\|[ |]+\|\n\|[-|]+\|\n(\| 1\.7B B4I2 Student [^\n]*\n)', lambda m: m.group(1) + '|' + '---|' * 13 + '\n')
sub(r'\|\s+\| Table 17: Complete 4b results at 4K\. [^\n]*\n\|[-|]+\|\n(\| Model\s+\| Budget [^\n]*\n)', lambda m: m.group(1) + '|' + '---|' * 15 + '\n')
rep('| Thinking: chat prom                | pts                                  |', '| Thinking: chat prompts             |                                      |')
sub(r'\|\s+\|\s+\| AIME24\s+\|\s+\| AIMI\s+\| E25\s+\| MATH500\s+\|\s+\|\s+\|\n\|[-|]+\|\n\| Model\s+\| Budget / panel [^\n]*\n',
    '| Model | Budget / panel | AIME24 Acc. ± SE (%) | AIME24 Cap Hit (%) | AIME25 Acc. ± SE (%) | AIME25 Cap Hit (%) | MATH500 Acc. ± SE (%) | MATH500 Cap Hit (%) |  |\n|---|---|---|---|---|---|---|---|---|\n')
rep('"Teacher – aux." reports', '"Teacher − aux." reports')
rep('| Step | Teacher NLL | Aux. NLL | Teacher-aux. |', '| Step | Teacher NLL | Aux. NLL | Teacher − aux. |')

# ---------- prose fixes ----------
for o, n in [
    ('fresh onpolicy samples', 'fresh on-policy samples'),
    ('Table 2: 4B quality-speed frontier', 'Table 2: 4B quality–speed frontier'),
    ('Huaisheng Zhu, Ming Yu Liu,', 'Huaisheng Zhu, MingYu Liu,'),
    ('In the city-country construction', 'In the city–country construction'),
    ('generated by the city-country student', 'generated by the city–country student'),
    ('Let v=(-1,0,0,1) transfer', 'Let v = (−1, 0, 0, 1) transfer'),
    ('This derivative is -2.831 at the masked-ELBO minimum and -4.501 at', 'This derivative is −2.831 at the masked-ELBO minimum and −4.501 at'),
    ('centering/whitening, and rollout-replay mismatch', 'centering/whitening, and rollout–replay mismatch'),
    ('our non-thinkingtrained 4B B4I2 student', 'our non-thinking-trained 4B B4I2 student'),
    ('output line (Iter. 2), with a compact vocabulary-ID row (Tok. ID)', 'output line (Iter.2), with a compact vocabulary-ID row (Tok.ID)'),
    ('first\\_id->second\\_id replacement', 'first\\_id→second\\_id replacement'),
    ('while Blocks 1-63 are full', 'while Blocks 1–63 are full'),
    ('are rendered explicitly as \\_, and newlines', 'are rendered explicitly as ␣, and newlines'),
    ('row 145-156 columns +7...+10)', 'row 145-156 columns +7..+10)'),
    ('revises [" this", " number", " of", "this"]  $\\rightarrow$  ["this", "problem", "of", "residents"] around the alreadysettled token',
     'revises [" this", " number", " of", " this"] → [" this", " problem", " of", " residents"] around the already-settled token'),
    ('consumes 43.59 M student response tokens and 173.60 M auxiliary', 'consumes 43.59M student response tokens and 173.60M auxiliary'),
    ('native OPDLM generates 42.31 M fresh response tokens', 'native OPDLM generates 42.31M fresh response tokens'),
    ('token log-ratios are bounded to [-20,20] before', 'token log-ratios are bounded to [−20, 20] before'),
    ('gradient difference (cosine 1.000000000; Appendix H.4)', 'gradient difference (cosine 1.00000000; Appendix H.4)'),
    ("datasets' mean positionwise reveal ranks", "datasets' mean position-wise reveal ranks"),
    ('Macro is the unweighted eightbenchmark mean', 'Macro is the unweighted eight-benchmark mean'),
    ('reports the full 4B quality-efficiency frontier', 'reports the full 4B quality–efficiency frontier'),
    ('open a <think> block without a closing </think> delimiter', 'open a `<think>` block without a closing `</think>` delimiter'),
    ('guard-off DM-OPD exceeds the matcheddecoder OPDLM-loss control', 'guard-off DM-OPD exceeds the matched-decoder OPDLM-loss control'),
    ('by +9.28and +9.51 points', 'by +9.28 and +9.51 points'),
    ('excluded from trainingtime monitoring', 'excluded from training-time monitoring'),
    ('decoder (0.433-0.436 vs. 1.533-1.567 nats/token) and 14%-25% lower', 'decoder (0.433–0.436 vs. 1.533–1.567 nats/token) and 14%–25% lower'),
    ('confidence threshold (0.507-0.576 nats/token)', 'confidence threshold (0.507–0.576 nats/token)'),
    ('none of the 3.781,803 recorded joint events', 'none of the 3,781,803 recorded joint events'),
    ('affects only 390 of 3.769,856 scored tokens', 'affects only 390 of 3,769,856 scored tokens'),
    ('the gradient cosine similarity is 1.000000000, confirming', 'the gradient cosine similarity is 1.00000000, confirming'),
    ('**Student density** (C-F).', '**Student density** (C−F).'),
    ('**Guard** (C-D).', '**Guard** (C−D).'),
    ('(E-B: -0.34 points [-1.70, 1.09] after 100 updates)', '(E−B: −0.34 points [−1.70, 1.09] after 100 updates)'),
    ('relative to auxiliary-free tokenlevel distillation', 'relative to auxiliary-free token-level distillation'),
    ('our conditional perblock objective', 'our conditional per-block objective'),
    ('integrating adaptive confidencethreshold commitment', 'integrating adaptive confidence-threshold commitment'),
]:
    rep(o, n)

# ---------- drop columns that are empty in every row of a table ----------
lines = T.split('\n'); i = 0; res = []
while i < len(lines):
    if lines[i].startswith('|'):
        j = i
        while j < len(lines) and lines[j].startswith('|'):
            j += 1
        block = lines[i:j]
        cells = [re.split(r'(?<!\\)\|', r)[1:-1] for r in block]
        ncol = max(len(c) for c in cells)
        keep = [k for k in range(ncol) if any(k < len(c) and c[k].strip() and not re.fullmatch(r':?-+:?', c[k].strip()) for c in cells)]
        if len(keep) < ncol:
            block = ['|' + '|'.join(c[k] if k < len(c) else ' ' for k in keep) + '|' for c in cells]
        res.extend(block); i = j
    else:
        res.append(lines[i]); i += 1
T = '\n'.join(res)
T = re.sub(r'\n{3,}', '\n\n', T)
open(dst, 'w').write(T)
print('ok')
