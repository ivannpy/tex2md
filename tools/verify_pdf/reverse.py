import sys, re, collections, unicodedata, pypdfium2 as p
md_path, pdf_path = sys.argv[1:3]
doc = p.PdfDocument(pdf_path)
def toks(s):
    s = unicodedata.normalize('NFKC', s).replace('’', "'")
    return [w.lower() for w in re.findall(r"[A-Za-z]{2,}", s)]
md = open(md_path).read()
mdw = toks(re.sub(r'\$[^$]*\$', ' ', md))
mdgrams = set(zip(mdw, mdw[1:], mdw[2:], mdw[3:]))
for i in range(len(doc)):
    t = doc[i].get_textpage().get_text_bounded().replace('\x02', '')
    lines = [l for l in t.split('\r\n') if not re.fullmatch(r'\s*\d{1,4}\s*', l) and 'Under review as' not in l]
    # check each PDF line: fraction of its 4-grams present in md
    for l in lines:
        w = toks(l)
        if len(w) < 6: continue
        g = list(zip(w, w[1:], w[2:], w[3:]))
        miss = sum(1 for x in g if x not in mdgrams)
        if miss / len(g) > 0.6: print(f'p{i+1}: {l[:110]}')
