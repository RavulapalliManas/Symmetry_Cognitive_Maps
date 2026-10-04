"""Set and check the main-text float numbers that supplementary.tex cites.

Reads Report/elife/main_best.aux, writes the four \\newcommand values in supplementary.tex (and in the
apply_si_v5.py template), and prints them. Run from project5_symmetry/ after the main text compiles.
"""
import re
from pathlib import Path

aux = Path('Report/elife/main_best.aux').read_text(errors='replace')
want = {'mainFigBrain': 'fig:brain', 'mainTabPhase': 'tab:phase', 'mainFigFunction': 'fig:function',
        'mainTabHorizon': 'tab:horizon', 'mainFigFold': 'fig:fold'}
num = {}
for macro, label in want.items():
    m = re.search(r'\\newlabel\{' + re.escape(label) + r'\}\{\{([^}]*)\}', aux)
    assert m, f'label {label} not in main_best.aux'
    num[macro] = m.group(1)
for path in (Path('Report/elife/supplementary.tex'),):  # the SI is edited in place since v6
    s = path.read_text()
    for macro, n in num.items():
        s, k = re.subn(r'(\\\\?newcommand\{\\\\?' + macro + r'\}\{)[^}]*(\})', lambda m: m.group(1) + n + m.group(2), s)
        assert k == 1, (path, macro, k)
    path.write_text(s)
print(num)
