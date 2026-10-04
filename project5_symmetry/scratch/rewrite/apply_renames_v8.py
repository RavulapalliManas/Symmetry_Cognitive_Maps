"""Stage 1 of the v8 restructure: vocabulary renames.
corresponding position -> twin; signal 'half' -> 'flip'; plain arena names in main-text prose.
Idempotent. Prints every 'corresponding' it leaves untouched for manual review."""
import re, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
MAIN = sorted((ROOT/'v8').glob('[012]*.tex'))
METHODS = [ROOT/'v8'/'30_methods.tex']
SI = [ROOT.parent.parent/'Report'/'elife'/'supplementary.tex']

TWIN = [  # ordered: specific before general
 (r'a position and its corresponding position', 'a position and its twin'),
 (r'(\w+) and its corresponding positions', r'\1 and its twins'),
 (r'its (own |nearest )?corresponding (position|cell|location|place)', r'its \1twin'),
 (r'its corresponding (positions|cells)', 'its twins'),
 (r'the nearest corresponding position', 'the nearest twin'),
 (r'its three corresponding starts', 'its three twin starts'),
 (r'(the )?states of corresponding positions', r'\1states of twins'),
 (r'codes whose corresponding states', 'codes whose states at twins'),
 (r'pulls corresponding states', 'pulls the states of twins'),
 (r'corresponding states', 'states of twins'),
 (r'corresponding (positions|locations|places|cells)', 'twins'),
 (r'(a|the) corresponding (position|location|cell)', r'\1 twin'),
 (r'corresponding position', 'twin'),
 (r'corresponding spots', 'twin spots'),
]
FLIP = [(r'\\textit\{half\}', r'\\textit{flip}'), (r'\\emph\{half\}', r'\\emph{flip}')]
ARENA = [
 (r'the \$C_1\$ arena', 'the asymmetric arena'), (r'The \$C_1\$ arena', 'The asymmetric arena'),
 (r'the \$C_2\$ arena', 'the half-turn arena'), (r'The \$C_2\$ arena', 'The half-turn arena'),
 (r'the \$C_4\$ arena', 'the quarter-turn arena'), (r'The \$C_4\$ arena', 'The quarter-turn arena'),
 (r'the \$C_2\$ and \$C_4\$ arenas', 'the half-turn and quarter-turn arenas'),
 (r'in \$C_1\$(?![ ~]arena)', 'in the asymmetric arena'),
 (r'in \$C_2\$(?![ ~]arena)', 'in the half-turn arena'),
 (r'in \$C_4\$(?![ ~]arena)', 'in the quarter-turn arena'),
]
def sub_all(text, rules):
    n = 0
    for pat, rep in rules:
        text, k = re.subn(pat.replace(' ', r'\s+'), rep, text); n += k
    return text, n
def prose_only(text, rules):
    """apply rules outside figure/table environments (captions and tables keep C_k labels)"""
    out, n = [], 0
    parts = re.split(r'(\\begin\{(?:figure|table)\}.*?\\end\{(?:figure|table)\})', text, flags=re.S)
    for i, p in enumerate(parts):
        if i % 2: out.append(p)
        else:
            p, k = sub_all(p, rules); out.append(p); n += k
    return ''.join(out), n
for f in MAIN + METHODS + SI:
    t = f.read_text(); n = {}
    t, n['twin'] = sub_all(t, TWIN)
    t, n['flip'] = sub_all(t, FLIP)
    if f in MAIN: t, n['arena'] = prose_only(t, ARENA)
    f.write_text(t)
    print(f.name, n)
    for m in re.finditer(r'.{0,50}corresponding.{0,40}', t):
        print('   LEFT:', m.group(0).replace('\n', ' '))
