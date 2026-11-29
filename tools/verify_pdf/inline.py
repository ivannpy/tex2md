import sys, re, difflib, pypdfium2 as p
md_path, pdf_path = sys.argv[1:3]
doc = p.PdfDocument(pdf_path)
pdftxt = ''
for i in range(len(doc)):
    t = doc[i].get_textpage().get_text_bounded().replace('\r\n', '\n')
    t = '\n'.join(l for l in t.split('\n') if not re.fullmatch(r'\s*\d{1,4}\s*', l) and 'Under review as' not in l)
    pdftxt += t + '\n'
an = lambda s: re.sub(r'[^A-Za-z0-9]', '', s)
PDF = an(pdftxt.replace('\x02', ''))
def mathalnum(m):
    m = re.sub(r'\\(?:text|mathrm|operatorname|mathbb|mathcal|mathbf|rm|text\w*)\s*', '', m)
    m = re.sub(r'\\[A-Za-z]+', '', m)
    return an(m)
L = open(md_path).read().split('\n')
for ln, line in enumerate(L, 1):
    s = line.strip()
    if ln < 25 or s.startswith('|') or s.startswith('$$') or '$' not in s: continue
    parts = re.split(r'(\$[^$]+\$)', s)
    mdstr = ''; spans = []
    for part in parts:
        if part.startswith('$'):
            a = len(mdstr); mdstr += mathalnum(part[1:-1]); spans.append((a, len(mdstr), part))
        else:
            mdstr += an(re.sub(r'<[^>]+>', '', part))
    if not spans: continue
    key = mdstr[:25]; pos = PDF.find(key)
    if pos < 0:
        # try a later anchor
        for k in range(25, len(mdstr) - 25, 25):
            pos = PDF.find(mdstr[k:k+25])
            if pos >= 0: pos -= k; break
    if pos < 0: print(ln, 'NO ANCHOR'); continue
    win = PDF[max(0, pos - 10): pos + len(mdstr) + 60]
    sm = difflib.SequenceMatcher(None, mdstr, win, autojunk=False)
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag == 'equal': continue
        if a2 == len(mdstr) and tag == 'insert': continue
        hit = [sp for sp in spans if a1 < sp[1] and a2 > sp[0] or (a1 == a2 and sp[0] <= a1 <= sp[1])]
        if hit and (a2 - a1) + (b2 - b1) > 0:
            print(f'{ln:5d} {tag:7s} md[{mdstr[a1:a2]}] pdf[{win[b1:b2]}]  in {hit[0][2][:70]}')
