"""Global term fixes for v6 (cold read v6, section 3), applied to scratch/rewrite/v6/*.tex and the SI.

- signal name parity -> half (user decision 2026-10-04)
- half-turn symbol R^2 -> rho^2 (R^2 is also the coefficient of determination)
- 'mirrored' -> 'rotated' (the symmetry is a rotation, not a reflection)
- 'cross-validation folds' -> 'cross-validation splits' (fold is the paper's term)
- table rows s1/s2/s4 -> C_1/C_2/C_4
Idempotent. Run from project5_symmetry/.
"""
import re
from pathlib import Path

files = sorted(Path('scratch/rewrite/v6').glob('[0-3]*.tex')) + [Path('Report/elife/supplementary.tex')]
RULES = [
    (r'\\textit\{parity\}', r'\\textit{half}'),
    (r'\bparity\b', 'half'),
    (r'R\^2\s*x\b', r'\\rho^2x'),
    (r'R\^2\s*x([,)$])', r'\\rho^2x\1'),
    (r'half-turn \$R\^2\$', r'half-turn $\\rho^2$'),
    (r'under\s+\$R\^2\$', r'under $\\rho^2$'),
    (r'\bmirrored\b', 'rotated'),
    (r'\bMirrored\b', 'Rotated'),
    (r'cross-validation folds', 'cross-validation splits'),
    (r'^s1 \(\$C_1\$, no symmetry\)', r'$C_1$ (no symmetry)'),
    (r'^s2 \(\$C_2\$\)', r'$C_2$'),
    (r'^s4 \(\$C_4\$\)', r'$C_4$'),
    (r'^s1 &', r'$C_1$ &'), (r'^s2 &', r'$C_2$ &'), (r'^s4 &', r'$C_4$ &'),
    (r'in the s4 arena', r'in the $C_4$ arena'),
    (r'for s1 and s2, \$n=8\$ for s4', r'for $C_1$ and $C_2$, $n=8$ for $C_4$'),
    (r'for s1 and s2 and \$n = 8\$ for s4', r'for $C_1$ and $C_2$ and $n = 8$ for $C_4$'),
]
for f in files:
    s = f.read_text()
    for rx, new in RULES:
        s = re.sub(rx, new, s, flags=re.M)
    f.write_text(s)
    left = re.findall(r'parity|R\^2x|mirror|\bs[124]\b', s)
    print(f.name, 'left:', sorted(set(left)))
