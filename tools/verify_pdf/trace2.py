import sys, pypdfium2 as p, pypdfium2.raw as R
pdf, pg, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
doc = p.PdfDocument(pdf); page = doc[pg-1]; tp = page.get_textpage()
def boxes(s):
    res = []; se = tp.search(s, match_case=True)
    while True:
        r = se.get_next()
        if not r: break
        k, c = r; bx = [tp.get_charbox(j) for j in range(k, k+c)]
        res.append((min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx)))
    return res
hdr = {}
for n in range(1, 13):
    cands = sorted([b for b in boxes(f'+{n}') if b[3] - b[1] < 4], key=lambda b: -b[1]); hdr[n] = (cands[0][0] + cands[0][2]) / 2
cx = [hdr[n] for n in range(1, 13)]
bounds = [cx[0] - (cx[1]-cx[0])/2] + [(cx[i]+cx[i+1])/2 for i in range(11)] + [cx[11] + (cx[11]-cx[10])/2]
top = max(b[1] for b in boxes('Pos / Blk'))
lab = lambda s: sorted([b for b in boxes(s) if 128 < b[0] < 138 and b[3] < top], key=lambda b: -b[1])
I1, TK, I2 = lab('Iter.1'), lab('Tok.ID'), lab('Iter.2')
# glyph stream: real chars + visible-space marks
chars = []
for i in range(tp.count_chars()):
    u = R.FPDFText_GetUnicode(tp.raw, i)
    if u in (0x20, 0x0d, 0x0a, 0) : continue
    x0, y0, x1, y1 = tp.get_charbox(i); chars.append((x0, (y0+y1)/2, chr(u)))
marks = []
for obj in page.get_objects(max_depth=5):
    if obj.type != 2: continue
    l, b, r_, t = obj.get_pos()
    if 1.7 < r_ - l < 2.6 and t - b < 0.6: marks.append((l, b + 0.6, '␣'))
glyphs = chars + marks
def row_cells(bb, ncols=12):
    y0, y1 = bb[1] - 1.2, bb[3] + 0.8
    g = sorted([x for x in glyphs if y0 <= x[1] <= y1], key=lambda x: x[0])
    # a visible-space mark belongs to the glyph right after it (if adjacent)
    g2 = []
    for k, (x, y, ch) in enumerate(g):
        ax = x
        if ch == '␣':
            nxt = [q for q in g[k+1:] if q[2] != '␣']
            if nxt and nxt[0][0] - x < 3.2: ax = nxt[0][0]
        g2.append((ax, x, ch))
    cells = []
    for c in range(ncols):
        s = ''.join(ch for ax, x, ch in sorted(g2, key=lambda q: q[1]) if bounds[c] <= ax < bounds[c+1]); cells.append(s)
    rev = ''.join(ch for ax, x, ch in g2 if ax >= bounds[12] and ax < 512)
    return cells, rev
def postext(a, b):
    return tp.get_text_bounded(104, b[1] - 1, 131, a[3] + 1).strip().replace('\r\n', ' · ')
lines = ['| Pos / Blk | Line | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 | +9 | +10 | +11 | +12 | Rev. |', '|' + '---|' * 15]
code = lambda s: f'`{s.replace("|", "\\|")}`' if s else ''
for gi, (a, t, b) in enumerate(zip(I1, TK, I2)):
    last = gi == len(I1) - 1
    n = 4 if last else 12
    c1, r1 = row_cells(a); ct, _ = row_cells(t); c2, _ = row_cells(b)
    c1, ct, c2 = c1[:n] + [''] * (12 - n), ct[:n] + [''] * (12 - n), c2[:n] + [''] * (12 - n)
    if last: r1 = r1.split('/')[0][-1] + '/' + r1.split('/')[1][:1] if '/' in r1 else r1
    it2 = [(f'**{code(x)}**' if '→' in ct[k] else code(x)) for k, x in enumerate(c2)]
    lines.append(f'| {postext(a, b)} | Iter.1 | ' + ' | '.join(code(x) for x in c1) + f' | {r1} |')
    lines.append('|  | Tok.ID | ' + ' | '.join(ct) + ' |  |')
    lines.append('|  | Iter.2 | ' + ' | '.join(it2) + ' |  |')
open(out, 'w').write('\n'.join(lines) + '\n')
print(len(I1), len(TK), len(I2), 'groups')
