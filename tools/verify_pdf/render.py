import sys, json, pypdfium2 as p
from PIL import Image, ImageDraw
pdf, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
sel = json.loads(sys.argv[4])  # {page: [ids]}
d = json.load(open(src)); doc = p.PdfDocument(pdf)
blocks = {b['id']: b for pg in d['pages'] for b in pg['blocks']}
imgs = []
for pg, ids in sel.items():
    page = doc[int(pg)-1]; W, H = page.get_size(); s = 1.3
    im = page.render(scale=s).to_pil().convert('RGB'); dr = ImageDraw.Draw(im)
    for bid in [b['id'] for b in d['pages'][int(pg)-1]['blocks']]:
        x, y, w, h = blocks[bid]['rect']; box = [x*s, (H-y-h)*s, (x+w)*s, (H-y)*s]
        col = (220,0,0) if bid in ids else (150,150,255)
        dr.rectangle(box, outline=col, width=3 if bid in ids else 1)
        if bid in ids: dr.text((box[0]+3, box[1]+3), bid, fill=col)
    imgs.append(im)
w = sum(i.width for i in imgs); h = max(i.height for i in imgs)
m = Image.new('RGB', (w, h), 'white'); x = 0
for i in imgs: m.paste(i, (x, 0)); x += i.width
m.save(out)
