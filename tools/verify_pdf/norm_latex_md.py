import sys, re
src, dst = sys.argv[1:3]
L = open(src).read().split('\n'); out = []; i = 0; mapping = []
while i < len(L):
    s = L[i].strip()
    if s.startswith('$$') and not (len(s) > 2 and s.endswith('$$')):
        j = i
        while j + 1 < len(L) and not L[j].rstrip().endswith('$$') or j == i: j += 1
        out.append(' '.join(x.strip() for x in L[i:j+1])); mapping.append(i + 1); i = j + 1; continue
    out.append(L[i]); mapping.append(i + 1); i += 1
cit = re.compile(r'\((?:[A-Z][^()]*?(?:et al\.|and [A-Z][\w-]+|Team|AI|NVIDIA)[^()]*?,\s*\d{4}[a-z]?(?:;\s*)?)+\)')
out = [cit.sub('', l) for l in out]
out = [re.sub(r'([A-Z][\w-]+(?: et al\.| and [A-Z][\w-]+)?) \((\d{4})\)', r'\1', l) for l in out]
open(dst, 'w').write('\n'.join(out))
open(dst + '.map', 'w').write('\n'.join(map(str, mapping)))
