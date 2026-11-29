import sys, re, difflib, collections, unicodedata, pypdfium2 as p
md_path, pdf_path = sys.argv[1:3]
doc = p.PdfDocument(pdf_path)
raw = []
for i in range(len(doc)):
    t = doc[i].get_textpage().get_text_bounded()
    t = t.replace('\r\n', '\n')
    t = re.sub(r'\[\d+(?:\s*[,–-]\s*\d+)*\]', ' ', t)
    lines = [l for l in t.split('\n') if not re.fullmatch(r'\s*\d{1,4}\s*', l) and 'Under review as a conference paper' not in l]
    raw.append((i + 1, '\n'.join(lines)))
alltext = '\n'.join(t for _, t in raw)
def toks(s):
    s = unicodedata.normalize('NFKC', s).replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    return re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", s)
# resolve \x02 line-break hyphens
plain_words = collections.Counter(w.lower() for w in toks(alltext.replace('\x02', ' ')))
def fixhyph(m):
    a, b = m.group(1), m.group(2)
    joined, hyph = (a + b).lower(), (a + '-' + b).lower()
    if plain_words[hyph] and not plain_words[joined]: return a + '-' + b
    if plain_words[joined]: return a + b
    return a + '‐' + b   # unknown: mark
W, P = [], []
for pg, t in raw:
    t = re.sub(r'(\w+)\x02(\w+)', fixhyph, t)
    for w in toks(t.replace('‐', '-')):
        W.append(w); P.append(pg)
grams = collections.defaultdict(list)
for i in range(len(W) - 2): grams[(W[i].lower(), W[i+1].lower(), W[i+2].lower())].append(i)
md = open(md_path).read().split('\n')
inblock = False; out = []
for ln, line in enumerate(md, 1):
    s = line.strip()
    if s.startswith('```'): inblock = not inblock; continue
    if inblock or s.startswith('|') or s.startswith('$$') or not s or ln < 12: continue
    s = re.sub(r'\$\$.*?\$\$', ' \x00 ', s)
    s = re.sub(r'\$[^$]*\$', ' \x00 ', s)
    s = re.sub(r'<[^>]+>', ' ', s)
    for seg in s.split('\x00'):
        sw = toks(seg)
        if len(sw) < 5: continue
        votes = collections.Counter()
        for j in range(len(sw) - 2):
            for pos in grams.get((sw[j].lower(), sw[j+1].lower(), sw[j+2].lower()), []): votes[pos - j] += 1
        if not votes: out.append((ln, 'NOMATCH', ' '.join(sw)[:100], '', 0)); continue
        off, v = votes.most_common(1)[0]
        lo = max(0, off - 3); hi = min(len(W), off + len(sw) + 3)
        pw = W[lo:hi]
        sm = difflib.SequenceMatcher(None, [w.lower() for w in sw], [w.lower() for w in pw], autojunk=False)
        ops = sm.get_opcodes()
        # trim leading/trailing insertions (window slack)
        while ops and ops[0][0] == 'insert': ops = ops[1:]
        while ops and ops[-1][0] == 'insert': ops = ops[:-1]
        for tag, a1, a2, b1, b2 in ops:
            if tag == 'equal': continue
            out.append((ln, tag, ' '.join(sw[a1:a2]), ' '.join(pw[b1:b2]), P[lo + b1] if lo + b1 < len(P) else '?'))
        # also case differences within equal blocks
        for tag, a1, a2, b1, b2 in ops:
            if tag == 'equal':
                for x, y in zip(sw[a1:a2], pw[b1:b2]):
                    if x != y and x.lower() == y.lower() and not (x.isupper() or y.isupper()): out.append((ln, 'case', x, y, P[lo+b1]))
for o in out: print(f'{o[0]:5d} p{o[4]} {o[1]:7s} md=[{o[2][:80]}] pdf=[{o[3][:80]}]')
print(len(out), 'differences')
