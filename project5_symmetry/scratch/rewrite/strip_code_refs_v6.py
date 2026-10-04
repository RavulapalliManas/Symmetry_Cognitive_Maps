"""Remove script, file and code names from the paper text (user decision, 2026-10-04).

The paper names no script, data file or software function. Provenance lives in Report/data/README.md
(section -> data file -> script). Operates in place on scratch/rewrite/v6/[0-3]*.tex and
Report/elife/supplementary.tex. Idempotent. Run from project5_symmetry/ before assembling main_best.tex.
"""
import re
from pathlib import Path

V6 = Path('scratch/rewrite/v6')
SI = Path('Report/elife/supplementary.tex')


def ws(old):
    return r'\s+'.join(re.escape(t) for t in old.split())


def sub_once(text, old, new, tag):
    n = len(re.findall(ws(old), text))
    if n == 0 and re.search(ws(new), text):
        return text
    assert n == 1, (tag, n)
    return re.sub(ws(old), lambda m: new, text, count=1)


HAND = {
    '30_methods.tex': [
        ('prnn', r"We use \texttt{pRNN\_th} \citep{levenstein2024} unchanged:",
         r"We use the pRNN$_{\mathrm{th}}$ network \citep{levenstein2024} unchanged:"),
        ('ensemble', r"are trained as a single job using \texttt{torch.func.stack\_module\_state} with \texttt{vmap(functional\_call)}, which lowers every per-model matrix multiply to one batched multiply and makes the kernel-launch count independent of the number of models.",
         r"are trained as a single batched job, which lowers every per-model matrix multiply to one batched multiply and makes the number of GPU operations independent of the number of models."),
        ('bmm', r"(\texttt{bmm} reassociation)", r"(reordering of floating-point sums in batched multiplies)"),
        ('groupkfold1', r"\texttt{GroupKFold} groups every row from an orbit's positions together regardless of how many visits each contributed,",
         r"every row from an orbit's positions is assigned to the same split, regardless of how many visits each contributed,"),
        ('groupkfold2', r"with a logistic model under \texttt{GroupKFold}-by-episode and \texttt{class\_weight='balanced'},",
         r"with a logistic model under cross-validation grouped by episode and balanced class weights,"),
        ('runreplay', r"The reference waking path of \texttt{run\_replay.py} is a single path,",
         r"The reference waking path of the first replay analysis is a single path,"),
        ('labelrooms', r"Room decoding (\texttt{label\_rooms}) is restricted", r"Room decoding is restricted"),
        ('availability', r"are provided as comma-separated files in \texttt{project5\_symmetry/Report/data/}; a per-file index maps each reported value to its source (\texttt{Report/data/README.md}).",
         r"are provided as comma-separated files in the code repository; an index in the same folder maps each analysis to its data file and script."),
    ],
}
HAND_SI = [
    ('si-intro', r"All panels are generated directly from the result files by \texttt{project5\_symmetry/analysis/make\_paper\_figures.py} and \texttt{rate\_maps.py}; no values are entered by hand.",
     r"All panels are generated directly from the released result files; no values are entered by hand."),
    ('si-methods', r"\paragraph{Methods.} \texttt{analysis/fundamental\_domain\_isomap.py}. For each of five seeds",
     r"\paragraph{Methods.} For each of five seeds"),
    ('si-values', r" Values in \texttt{Report/data/fundamental\_domain\_isomap.csv}.", r""),
    ('si-dyn', r"(all are in \texttt{training\_dynamics\_rooms.csv})", r"(all ten are in the released data)"),
    ('si-nav', r" (\texttt{analysis/u1b\_blind\_loop.py}; \texttt{blind\_navigation.csv}, \texttt{blind\_navigation\_pair.csv} and the two matching \texttt{\_groundtruth} files)", r""),
]

GROUP = re.compile(r'\([^()]*\)')
TT = re.compile(r'\\texttt\{[^}]*\}')


def clean_groups(text):
    """Remove every \\texttt item from each parenthesis; drop the parenthesis if nothing is left."""
    def fix(m):
        g = m.group(0)
        if '\\texttt{' not in g:
            return g
        c = TT.sub('', g[1:-1])
        c = re.sub(r'\s+', ' ', c)
        c = re.sub(r'([;,])\s*(?=[;,])', '', c)             # doubled separators
        c = re.sub(r'^\s*[;,]\s*', '', c)                   # leading separator
        c = re.sub(r'\s*[;,]\s*$', '', c)                   # trailing separator
        c = c.strip()
        if not re.search(r'[A-Za-z0-9$]', c):
            return '\x00DROP\x00'
        return '(' + c + ')'
    out = GROUP.sub(fix, text)
    return re.sub(r'\s*\x00DROP\x00', '', out)


def run(path, hand):
    s = path.read_text()
    for tag, old, new in hand:
        s = sub_once(s, old, new, f'{path.name}:{tag}')
    s = clean_groups(s)
    path.write_text(s)
    left = TT.findall(s)
    print(f'{path.name}: texttt left {len(left)} {sorted(set(left))[:8]}')


for f in sorted(V6.glob('[0-3]*.tex')):
    run(f, HAND.get(f.name, []))
run(SI, HAND_SI)
