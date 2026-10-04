"""Number-invariance check for the v5 rewrite.

Lists every numeric token of the new manuscript that does not occur in the pre-rewrite manuscript, with
the line it is on. Each listed token must trace to a verified source file; the reviewer of this output
maps them by hand (EDIT_LOG_v5.md). Also lists numbers of the old text that the new text drops.

usage (from project5_symmetry/):
  python3 scratch/rewrite/check_numbers_v5.py NEW.tex OLD.tex [SOURCE.txt ...]
Tokens found in any SOURCE file are reported separately as 'new, in source'.
"""
import re
import sys
from collections import defaultdict

NUM = re.compile(r'(?<![A-Za-z_\\])-?\d+(?:\.\d+)?')


def clean(s):
    s = re.sub(r'(?<!\\)%.*', '', s)                       # comments
    s = s.replace('{,}', '').replace('$', ' ')
    s = re.sub(r'\\(label|ref|cite[tp]?|citeauthor|includegraphics|texttt|bibliography)\*?(\[[^\]]*\])*\{[^}]*\}', ' ', s)
    return s


def tokens(path):
    out = defaultdict(list)
    for i, line in enumerate(open(path, encoding='utf-8'), 1):
        for m in NUM.finditer(clean(line)):
            tok = m.group(0).lstrip('-')
            out[tok].append(i)
    return out


new, old = tokens(sys.argv[1]), tokens(sys.argv[2])
src = set()
for f in sys.argv[3:]:
    src |= set(tokens(f))

lines = open(sys.argv[1], encoding='utf-8').read().splitlines()
fresh = {t: v for t, v in new.items() if t not in old and ('.' in t or len(t) >= 3)}
in_src = {t: v for t, v in fresh.items() if t in src}
no_src = {t: v for t, v in fresh.items() if t not in src}
print(f'new tokens: {len(new)}; not in old text: {len(fresh)} ({len(in_src)} in a source file, {len(no_src)} not)')
print('\n== new, NOT in any source file ==')
for t in sorted(no_src, key=lambda x: no_src[x][0]):
    i = no_src[t][0]
    print(f'{t:>10}  L{i}: {lines[i - 1].strip()[:150]}')
print('\n== new, in a source file ==')
print(', '.join(sorted(in_src, key=lambda x: in_src[x][0])))
dropped = [t for t in old if t not in new and ('.' in t)]
print(f'\n== decimals of the old text absent from the new text: {len(dropped)} ==')
print(', '.join(sorted(dropped, key=lambda x: old[x][0])))
