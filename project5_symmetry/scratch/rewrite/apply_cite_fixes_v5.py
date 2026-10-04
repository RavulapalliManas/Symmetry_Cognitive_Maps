"""Apply the citation-check fixes (CITATION_CHECK_intro.md, sections 2 and 4) to the v5 section files.

Each replacement must match exactly once (whitespace-insensitive), or the script stops.
Run from project5_symmetry/:  python3 scratch/rewrite/apply_cite_fixes_v5.py
"""
import re
from pathlib import Path

V5 = Path('scratch/rewrite/v5')
BIB = Path('Report/references.bib')


def sub_once(text, old, new, tag):
    pat = r'\s+'.join(re.escape(tok) for tok in old.split())
    hits = re.findall(pat, text)
    assert len(hits) == 1, f'{tag}: expected 1 match, found {len(hits)}'
    return re.sub(pat, lambda m: new, text, count=1)


EDITS = {
    '00_front.tex': [
        ('grieves-same',
         r"\citet{grieves2016} placed the same four compartments either side by side",
         r"\citet{grieves2016} placed four such compartments either side by side"),
        ('attribution',
         r"Existing accounts credit directional information derived from self-motion \citep{grieves2016, harland2017}, and \citet{jeffery2023} relates repetition to the translational symmetry of the layout and the rotational asymmetry of the head-direction signal.",
         r"Existing accounts credit directional information \citep{grieves2016, harland2017}. \citet{jeffery2023} describes repetition across aligned compartments as a translational symmetry that echoes the symmetry of the environment, and names directional information as the prime symmetry-breaking cue for place cells."),
        ('jacob',
         r"and differ only in how a half-turn changes them; \textit{axis} behaves like the bidirectional head-direction cells of retrosplenial cortex \citep{jacob2017}.",
         r"and differ only in how a half-turn changes them. \textit{axis} resembles the within-compartment bidirectional cells that \citet{jacob2017} recorded in dysgranular retrosplenial cortex, in a layout with a half-turn symmetry."),
    ],
    '10_results_a.tex': [
        ('grieves-same-caption',
         r"\citet{grieves2016} showed the same compartments arranged in parallel produce repeated place fields, while arranging them radially,",
         r"\citet{grieves2016} showed that four such compartments arranged in parallel produce repeated place fields, while arranging them radially,"),
    ],
    '12_results_c.tex': [
        ('lesion-caption',
         r"arenas, the same dissociation that \citet{harland2017} and \citet{calton2003} report in two different layouts.}",
         r"arenas. The symmetric arenas correspond to the radial compartments of \citet{harland2017}, where fields repeated after the lesion, and the arena with no symmetry to the cue-polarised cylinder of \citet{calton2003}, where the number of fields did not increase significantly.}"),
    ],
    '20_discussion_a.tex': [
        ('grieves-same-disc',
         r"\citet{grieves2016} then ran the same four compartments in two arrangements.",
         r"\citet{grieves2016} then compared two arrangements of four identical compartments."),
        ('grieves-quote',
         r"authors attribute it to ``directional information derived from the animal's self-motion.''",
         r"authors attribute it to ``directional information derived from the animal's self-motion, and from the overall shape of the environment.''"),
        ('harland-extent',
         r"and no cell in a lesioned animal retains direction-modulated firing \citep{bassett2007}.",
         r"and no cell in a lesioned animal retains direction-modulated firing \citep{bassett2007}. The lesions of \citet{harland2017} destroyed $62.7$--$100\%$ of the cells in the nuclei, and the authors note that ``animals with larger lesions tended to show more place field repetition in the radial compartments.''"),
        ('harland-ttests',
         r"In the parallel compartments the lesion did nothing detectable: $65\%$ of compartment pairs correlated at $r \ge 0.5$ in shams against $63\%$ in lesioned animals ($t(10) = 1.06$, $p = 0.31$). In the radial compartments it restored repetition: $82\%$ of sham correlations were low ($r \le 0.5$), whereas $44\%$ of lesioned cells correlated at $r \ge 0.5$ ($t(5.2) = 3.30$, $p = 0.021$).",
         r"In the parallel compartments the lesion did nothing detectable: mean correlations between compartments did not differ between shams and lesioned animals ($t(10) = 1.06$, $p = 0.31$), and $65\%$ of correlations were high ($r \ge 0.5$) in shams against $63\%$ in lesioned animals. In the radial compartments it restored repetition: mean correlations were higher in lesioned animals ($t(5.2) = 3.30$, $p = 0.021$); $82\%$ of sham correlations were low ($r \le 0.5$), whereas $44\%$ of cells in lesioned animals correlated at $r \ge 0.5$."),
        ('harland-sparsity',
         r"Harland's lesioned place cells carried less spatial information ($1.29$ to $1.05$ bits per spike) and were less sparse ($0.32$ to $0.37$), and their fields repeated.",
         r"Harland's lesioned place cells carried less spatial information ($1.29$ to $1.05$~b/s, in the source's notation) and had higher sparsity ($0.32$ to $0.37$), and their fields repeated."),
        ('calton-multiplies',
         r"field number ($1.29$ to $1.53$), size and in-field rate do not change significantly, and no field multiplies \citep{calton2003}.",
         r"field number ($1.29$ in controls against $1.53$), size and in-field rate do not change significantly \citep{calton2003}."),
        ('lachance-mec',
         r"while entorhinal head-direction cells show no detectable increase ($n = 30$,",
         r"while head-direction cells in medial entorhinal cortex and parasubiculum show no detectable increase ($n = 30$,"),
    ],
    '21_discussion_b.tex': [
        ('lachance-null',
         r"(the entorhinal head-direction null, $W = 207$, $p = 0.62$, carries this point;",
         r"(the head-direction null in medial entorhinal cortex and parasubiculum, $W = 207$, $p = 0.62$, carries this point;"),
        ('lachance-future-1',
         r"and the discriminating shape, one where local features and global symmetry disagree, the authors themselves name as necessary future work but did not run.",
         r"and the discriminating shape, one where local features and global symmetry disagree, was not part of that study."),
        ('givan',
         r"such as a symmetry-induced homomorphism \citep{givan2003, ravindran2004, vanderpol2020},",
         r"such as a symmetry-induced homomorphism \citep{ravindran2004, vanderpol2020},"),
        ('li2006',
         r"and histories in one causal state are bisimilar \citep{ferns2004, zhang2019causal}, so the aliased code is the coarsest abstraction that preserves the agent's future observations \citep{li2006}.",
         r"and histories in one causal state are bisimilar \citep{ferns2004, zhang2019causal}. The aliased code is then the coarsest partition of histories that preserves the agent's future observations; for fully observed decision processes the corresponding object is the model-irrelevance abstraction \citep{li2006}."),
        ('jeffery-quote',
         r"the environment,'' while ``the head direction signal has a rotational asymmetry.''",
         r"the environment,'' and that ``directional information is the prime symmetry-breaking cue for place cells.''"),
        ('tabbio-grieves',
         r"orientation landmark; attributed to self-motion & \citet{grieves2016}",
         r"orientation landmark; attributed to self-motion and the shape of the environment & \citet{grieves2016}"),
        ('tabbio-calton-pronoun',
         r"& \citet{calton2003} & his cue card breaks the rotational symmetry, so his arena corresponds to our $C_1$",
         r"& \citet{calton2003} & their cue card breaks the rotational symmetry, so their arena corresponds to our $C_1$"),
        ('tabbio-calton-pronoun2',
         r"where his is unchanged with a point estimate that rises",
         r"where theirs is unchanged with a point estimate that rises"),
        ('tabbio-calton-verdict',
         r"& partly: the \emph{absence of multiplication} is reproduced, the field count itself is not, and the sign is wrong \\",
         r"& partly: neither shows a significant increase in field count, but ours falls where theirs is unchanged, so the sign differs \\"),
        ('stachenfeld-outlook',
         r"with no hand-built spatial prior, in artificial networks as in the hippocampus \citep{levenstein2024, stachenfeld2017}.",
         r"with no hand-built spatial prior \citep{levenstein2024}, and the hippocampal code has itself been described as a predictive map \citep{stachenfeld2017}."),
        ('lachance-mec-outlook',
         r"in the same animals, entorhinal head-direction cells did \emph{not} become bidirectional ($W = 207$, $p = 0.62$),",
         r"in the same animals, head-direction cells in medial entorhinal cortex and parasubiculum did not detectably become bidirectional ($W = 207$, $p = 0.62$),"),
        ('calton-outlook',
         r"Two are already observed: the intact single-cue square is an ordinary place map, and the lesioned single-cue square is \citet{calton2003}, who found no multiplication of fields because a cue-controlled arena has no symmetry for the lesion to act on.",
         r"Two have close precedents: the intact single-cue arena gives an ordinary place map, and the lesioned single-cue arena is the cylinder of \citet{calton2003}, who found no significant increase in the number of fields per cell ($1.53$ against $1.29$ in controls), as expected where a cue-controlled arena has no symmetry for the lesion to act on."),
        ('lachance-future-2',
         r"The same severance answers \citet{lachance2024}, whose authors name such a shape as necessary future work but did not run one. We have not run it here.",
         r"The same severance would test the local-feature reading of \citet{lachance2024}. We have not run it here."),
    ],
}

for fname, edits in EDITS.items():
    p = V5 / fname
    text = p.read_text()
    for tag, old, new in edits:
        text = sub_once(text, old, new, f'{fname}:{tag}')
    p.write_text(text)
    print(f'{fname}: {len(edits)} edits applied')

bib = BIB.read_text()
bib = sub_once(
    bib,
    "@article{ravindran2004,\n  title={An algebraic approach to abstraction in reinforcement learning},\n  author={Ravindran, Balaraman and Barto, Andrew G},\n  journal={PhD thesis, University of Massachusetts Amherst}, year={2004}}",
    "@phdthesis{ravindran2004,\n  title={An algebraic approach to abstraction in reinforcement learning},\n  author={Ravindran, Balaraman},\n  school={University of Massachusetts Amherst}, year={2004}}",
    'bib:ravindran2004')
bib = sub_once(
    bib,
    "journal={Nature Communications}, volume={12}, number={1}, pages={2392}, year={2021}, publisher={Nature Publishing Group}}",
    "journal={Nature Communications}, volume={12}, number={1}, pages={2392}, year={2021}, publisher={Nature Publishing Group},\n  doi={10.1038/s41467-021-22559-5}}",
    'bib:george2021')
bib = sub_once(
    bib,
    "journal = {Journal of Statistical Physics},\n  volume  = {104},\n  year    = {2001},",
    "journal = {Journal of Statistical Physics},\n  volume  = {104},\n  number  = {3-4},\n  pages   = {817--879},\n  year    = {2001},",
    'bib:shalizi2001computational')
assert 'bietti2021' not in bib
bib = bib.rstrip('\n') + """

@article{bietti2021,
  title   = {On the Sample Complexity of Learning under Invariance and Geometric Stability},
  author  = {Bietti, Alberto and Venturi, Luca and Bruna, Joan},
  journal = {arXiv preprint arXiv:2106.07148},
  year    = {2021}
}
"""
BIB.write_text(bib)
print('references.bib: 4 edits applied')
