import sys, re, collections, pypdfium2 as p
md_path, pdf_path = sys.argv[1:3]
doc = p.PdfDocument(pdf_path)
raw = ''
for i in range(len(doc)):
    t = doc[i].get_textpage().get_text_bounded().replace('\r\n', '\n').replace('\x02', '')
    t = '\n'.join(l for l in t.split('\n') if not re.fullmatch(r'\s*\d{1,4}\s*', l) and 'Under review as' not in l)
    raw += t + '\n'
idx = [k for k, ch in enumerate(raw) if ch.isascii() and ch.isalnum()]
PDF = ''.join(raw[k] for k in idx)
an = lambda s: re.sub(r'[^A-Za-z0-9]', '', s)
def mathalnum(m):
    m = re.sub(r'\\[A-Za-z]+', '', m); return an(m)
def md_ops(math):
    m = re.sub(r'\\text\{[^}]*\}|\\mathrm\{[^}]*\}|\\operatorname\{[^}]*\}', '', math)
    c = collections.Counter()
    c['−'] = m.count('-'); c['+'] = m.count('+'); c['='] = len(re.findall(r'(?<![<>!\\])=', m)) + len(re.findall(r'\\(?:neq|ne)\b', m)) * 0
    c['<'] = len(re.findall(r'<(?!=)', m)) + len(re.findall(r'\\lt\b', m)); c['>'] = len(re.findall(r'>(?!=)', m)) + len(re.findall(r'\\gt\b', m))
    c['≤'] = len(re.findall(r'\\leq?\b', m)); c['≥'] = len(re.findall(r'\\geq?\b', m)); c['×'] = len(re.findall(r'\\times\b', m))
    return c
def pdf_ops(s):
    c = collections.Counter()
    for k in '−+=<>≤≥×': c[k] = s.count(k)
    return c
L = open(md_path).read().split('\n')
for ln, line in enumerate(L, 1):
    s = line.strip()
    if ln < 25 or s.startswith('|') or '$' not in s: continue
    disp = s.startswith('$$')
    parts = re.split(r'(\$\$[^$]+\$\$|\$[^$]+\$)', s)
    mdstr = ''; mc = collections.Counter(); prose_minus = 0
    for part in parts:
        if part.startswith('$'):
            body = part.strip('$'); mdstr += mathalnum(body); mc += md_ops(body)
        else:
            mdstr += an(re.sub(r'<[^>]+>', '', part)); prose_minus += part.count('−')
            for k in '+=<>×': mc[k] += part.count(k) if k in '×' else 0
    mc['−'] += prose_minus
    if len(mdstr) < 8: continue
    pos = PDF.find(mdstr[:min(20, len(mdstr))])
    if pos < 0:
        for k in range(10, max(11, len(mdstr) - 20), 10):
            q = PDF.find(mdstr[k:k + 20])
            if q >= 0: pos = q - k; break
    if pos < 0 or pos + len(mdstr) > len(idx): print(ln, 'NO ANCHOR', s[:60]); continue
    a = idx[max(0, pos)]; b = idx[min(len(idx) - 1, pos + len(mdstr) - 1)] + 1
    pc = pdf_ops(raw[a:b])
    diff = {k: (mc[k], pc[k]) for k in '−+=<>≤≥×' if mc[k] != pc[k]}
    if diff: print(f'{ln:5d} {diff}  {s[:90]}')
