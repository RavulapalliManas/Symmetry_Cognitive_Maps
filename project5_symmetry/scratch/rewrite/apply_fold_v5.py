"""Restore 'fold / folded' as the paper's name for the phenomenon (user decision, 2026-10-04).

The fold is defined once, in the Introduction, as perceptual aliasing (Whitehead and Ballard 1991) applied
to all positions that a symmetry relates. Everywhere else 'aliasing / aliased / alias' becomes
'the fold / folded / fold'. The other terms of CONTRACT_v3 stay (partner, domain, disambiguation accuracy,
head-direction signal). The literature's own uses stay: 'perceptual aliasing', 'aliased observations',
'aliased belief', 'aliased views'.

Operates in place on scratch/rewrite/v5/[0-3]*.tex and Report/elife/supplementary.tex. Idempotent.
Build chain for the SI: apply_si_v5.py -> check_si_main_refs.py -> apply_fold_v5.py.
Run from project5_symmetry/:  python3 scratch/rewrite/apply_fold_v5.py
"""
import re
from pathlib import Path


def ws(old):
    return r'\s+'.join(re.escape(tok) for tok in old.split())


# exact passages, rewritten by hand (must match once in the named file)
MANUAL = {
    '00_front.tex': [
        (r"positions whose inputs coincide, and this aliasing set what could be learned from the map.",
         r"positions whose inputs coincide, as if the arena were folded along its symmetry, and this fold set what could be learned from the map."),
        (r"The positions are \emph{aliased}. This is perceptual aliasing \citep{whitehead1991}, applied to positions that a symmetry relates.",
         r"This is perceptual aliasing \citep{whitehead1991}, applied to positions that a symmetry relates. Because the same holds at every position, the map behaves as if the arena had been folded onto itself along the symmetry. We call this a \emph{fold}, and say that the map is \emph{folded}."),
    ],
    '10_results_a.tex': [
        (r"\noindent\textbf{Theorem} (aliasing of symmetric positions)\textbf{.}",
         r"\noindent\textbf{Theorem} (the fold)\textbf{.}"),
    ],
}

PROTECT = [r'perceptual aliasing', r'aliased observations', r'aliased belief', r'aliased views',
           r'satisfy the aliasing', r'aliased sequence']

# phrase rules, applied before the defaults; (regex, replacement)
PHRASES = [
    (r'without any aliasing', 'without any fold'),
    (r'\b(indicate|establish|predicts|predict) aliasing', r'\1 a fold'),
    (r'separate aliasing from', 'separate a fold from'),
    (r'expected of aliasing', 'expected of a fold'),
    (r'report of aliasing', 'report of a fold'),
    (r'exact aliasing', 'an exact fold'),
    (r'steady-state aliasing', 'steady-state fold'),
    (r'The aliasing argument', 'The symmetry argument'),
    (r'the aliasing argument', 'the symmetry argument'),
    (r'no positions can be aliased', 'nothing can fold'),
    (r'nothing can be aliased', 'nothing can fold'),
    (r'nothing is aliased', 'nothing folds'),
    (r'\balias partners', 'fold partners together'),
    (r'\baliases partners', 'folds partners together'),
    (r'should alias them', 'should fold them together'),
    (r'should alias positions only', 'should fold the map only'),
    (r'aliases exactly the symmetries', 'folds the map along exactly the symmetries'),
    (r'aliases the symmetries that', 'folds the map along the symmetries that'),
    (r'partners become aliased', 'the map folds'),
    (r'must alias the positions that this subgroup relates', 'must fold together the positions that this subgroup relates'),
    (r'alias the orientations', 'fold the orientations together'),
    (r'positions aliased with it', 'positions folded onto it'),
]

DEFAULTS = [
    (r'\b([Tt])he\s+aliasing\b', r'\1he fold'),
    (r'\b([Tt])his\s+aliasing\b', r'\1his fold'),
    (r'\bAliasing\b', 'The fold'),
    (r'\baliasing\b', 'the fold'),
    (r'\bAn aliased\b', 'A folded'),
    (r'\ban aliased\b', 'a folded'),
    (r'\bAliased\b', 'Folded'),
    (r'\baliased\b', 'folded'),
    (r'\baliases\b', 'folds'),
    (r'\balias\b', 'fold'),
]


def convert(text, name):
    for old, new in MANUAL.get(name, []):
        n = len(re.findall(ws(old), text))
        if n == 0 and ws(new) and re.search(ws(new), text):
            continue                                   # already applied
        assert n == 1, (name, old[:50], n)
        text = re.sub(ws(old), lambda m: new, text, count=1)
    keep = {}

    def protect(m):
        key = f'@@P{len(keep)}@@'
        keep[key] = m.group(0)
        return key
    for p in PROTECT:
        text = re.sub(p.replace(' ', r'\s+'), protect, text)
    for rx, new in PHRASES:
        text = re.sub(rx.replace(' ', r'\s+'), new, text)
    for rx, new in DEFAULTS:
        text = re.sub(rx, new, text)
    for k, v in keep.items():
        text = text.replace(k, v)
    return text


files = sorted(Path('scratch/rewrite/v5').glob('[0-3]*.tex')) + [Path('Report/elife/supplementary.tex')]
for f in files:
    old = f.read_text()
    new = convert(old, f.name)
    left = [w for w in re.findall(r'[Aa]lias[a-z]*', new)]
    if new != old:
        f.write_text(new)
    print(f'{f.name}: {len(re.findall(r"[Aa]lias[a-z]*", old))} -> {len(left)} remaining {sorted(set(left))}')
