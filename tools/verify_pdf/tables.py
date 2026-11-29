import sys, re, difflib, collections, pypdfium2 as p
md_path, pdf_path = sys.argv[1:3]
doc = p.PdfDocument(pdf_path)
num = re.compile(r'(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?')
def nums(s): return [x.replace('−','-').replace(',','') for x in num.findall(s)]
pages = {}
for i in range(len(doc)):
    t = doc[i].get_textpage().get_text_bounded().replace('\r\n','\n')
    t = '\n'.join(l for l in t.split('\n') if not re.fullmatch(r'\s*\d{1,4}\s*', l))
    pages[i+1] = nums(t)
L = open(md_path).read().split('\n')
tables = []; cur = None
for i, l in enumerate(L, 1):
    if l.strip().startswith('|'):
        if cur is None: cur = [i, []]
        cur[1].append(l)
    elif cur: tables.append(cur); cur = None
for start, rows in tables:
    body = [r for r in rows if not re.fullmatch(r'[\s|:\-]+', r)]
    tn = nums(' '.join(body))
    if len(tn) < 6: continue
    c = collections.Counter(tn)
    best = max(pages, key=lambda pg: sum((collections.Counter(pages[pg]) & c).values()))
    pn = pages[best]
    sm = difflib.SequenceMatcher(None, tn, pn, autojunk=False)
    ops = [o for o in sm.get_opcodes() if o[0] != 'equal']
    while ops and ops[0][0] == 'insert': ops = ops[1:]
    while ops and ops[-1][0] == 'insert': ops = ops[:-1]
    matched = sum(b.size for b in sm.get_matching_blocks())
    print(f'== table at md line {start} ({len(rows)} rows) -> PDF p{best}: {matched}/{len(tn)} numbers aligned')
    for tag, a1, a2, b1, b2 in ops:
        if tag == 'insert' and b2 - b1 > 40: print(f'   insert (PDF only) {b2-b1} numbers'); continue
        print(f'   {tag:7s} md={tn[a1:a2][:12]} pdf={pn[b1:b2][:12]}')
