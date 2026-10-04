"""v8: move passages, figures and tables cut from the main text into the supplement, with renames."""
import re, pathlib, importlib.util
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('rn', HERE / 'apply_renames_v8.py.lib')
V6 = HERE / 'v6'
SI = HERE.parent.parent / 'Report' / 'elife' / 'supplementary.tex'

TWIN = [(r'a position and its corresponding position', 'a position and its twin'),
 (r'(\w+) and its corresponding positions', r'\1 and its twins'),
 (r'its (own |nearest )?corresponding (position|cell|location|place)', r'its \1twin'),
 (r'its corresponding (positions|cells)', 'its twins'), (r'corresponding states', 'states of twins'),
 (r'corresponding (positions|locations|places|cells)', 'twins'),
 (r'(a|the) corresponding (position|location|cell)', r'\1 twin'), (r'corresponding position', 'twin')]
def renames(t):
    for a, b in TWIN: t = re.sub(a.replace(' ', r'\s+'), b, t)
    return t.replace(r'\textit{half}', r'\textit{flip}')
def grab(fname, start, end, include_end=True):
    s = (V6 / fname).read_text()
    i = s.index(start); j = s.index(end, i) + (len(end) if include_end else 0)
    return s[i:j]

MOVED = {'fig:generality', 'tab:c4', 'tab:bound', 'eq:bound', 'tab:horizon', 'fig:function', 'tab:leak',
         'fig:spectrum', 'fig:fold', 'fig:bvc', 'fig:isometry', 'tab:bio', 'tab:bio2', 'fig:ceiling'}
MAIN = {'tab:phase': r'\mainTabPhase', 'fig:lesion': r'\mainFigLesion', 'fig:learnable': r'\mainFigLearning',
        'fig:dissoc': r'\mainFigMatched', 'fig:setup': r'\mainFigMatched', 'fig:manifold': r'\mainFigFoldmap',
        'fig:overview': r'\mainFigOverview', 'fig:brain': r'\mainFigRecordings', 'fig:quotient': r'\mainFigFoldmap', 'tab:models': r'\mainTabModels',
        'tab:encodings': r'\mainTabSignals', 'fig:learning': r'\mainFigLearning'}
def relabel(t):
    t = re.sub(r'\\label\{([^}]+)\}', lambda m: r'\label{si:%s}' % m.group(1), t)
    def r(m):
        cmd, lab = m.group(1), m.group(2)
        if lab in MOVED: return r'\%s{si:%s}' % (cmd, lab)
        if lab in MAIN: return 'main text ' + MAIN[lab]
        raise KeyError(lab)
    return re.sub(r'\\(ref|eqref)\{([^}]+)\}', r, t)

secs = []
secs.append((r'The matched pair survives other decoders, a ring-shaped arena, a corrupted and a learned signal',
    grab('11_results_b.tex', 'The result survives four checks.', r'\label{fig:generality}' + '\n' + r'\end{figure}')))
secs.append((r'How much the signal carries shapes single units, not the fold',
    grab('11_results_b.tex', 'If the number of bits does not decide the fold', 'is not by itself evidence that a map is folded.')))
secs.append((r'Four-way accuracy in the $C_4$ arena and the current-input limit',
    grab('11_results_b.tex', r'\begin{table}[t]' + '\n' + r'\centering' + '\n' + r'\caption{Four-way', r'\end{table}') + '\n\n' +
    grab('12_results_c.tex', 'How close do the main networks come?', r'\end{table}')))
secs.append((r'Prediction horizon and offline replay',
    grab('12_results_c.tex', 'Prediction is what makes the recurrent networks use the head-direction signal.', 'the fold does not reduce it (Supplementary Information).')))
secs.append((r'Goal transfer: the full table',
    grab('13_results_d.tex', r'\begin{table}[t]' + '\n' + r'\centering' + '\n' + r'\caption{Goal value', r'\end{table}')))
secs.append((r'Learning curves: details, and the code during training',
    grab('13_results_d.tex', r'\begin{figure}[tp]' + '\n' + r'\centering' + '\n' + r'\includegraphics[width=\textwidth]{figures/fig_spectrum.pdf}', r'\end{figure}') + '\n\n' +
    grab('13_results_d.tex', 'Folding the\n\\textit{full} code by hand', 'the gains measured here lie below $2$ and $4$.') + '\n\n' +
    grab('13_results_d.tex', 'The networks do not reach their final code in one step.', "not of an animal's development.")))
secs.append((r'Single-unit measures across signals and arenas',
    grab('14_results_e.tex', 'The fold does not belong to one class of cells.', r'\label{fig:fold}' + '\n' + r'\end{figure}')))
secs.append((r'The metric of the folded code',
    grab('12_results_c.tex', r'\begin{figure}[tp]' + '\n' + r'\centering' + '\n' + r'\includegraphics[width=\textwidth]{figures/fig_isometry.pdf}', r'\end{figure}')))
secs.append((r'Boundary-vector cells depend on the head-direction signal',
    grab('20_discussion_a.tex', 'The parallel and radial arrangements are built from the same compartments', r'\label{fig:bvc}' + '\n' + r'\end{figure}')))
secs.append((r'The model against the animal literature',
    grab('20_discussion_a.tex', r'Tables~\ref{tab:bio} and~\ref{tab:bio2} score', 'The networks show the cue, not a learned rate code\n(Supplementary Information).')))

out = []
for title, body in secs:
    body = renames(body)
    body = body.replace('(Supplementary Information)', '').replace('; Supplementary Information', '').replace(' (Supplementary\nInformation)', '').replace('Supplementary\nInformation', 'this Supplement').replace('Supplementary Information', 'this Supplement')
    body = body.replace('and the this Supplement', 'and elsewhere in this Supplement')
    body = relabel(body)
    body = body.replace('[tp]', '[!htbp]').replace(r'\begin{table}[t]', r'\begin{table}[!htbp]')
    out.append('\\section{%s}\n\n%s\n' % (title, body.strip()))
block = '% ---- v8: material moved from the main text (scratch/rewrite/apply_si_v8.py) ----\n' + '\n'.join(out) + '% ---- end of moved material ----\n\n'

s = SI.read_text()
if '---- v8: material moved' in s:
    s = re.sub(r'% ---- v8: material moved.*?% ---- end of moved material ----\n\n', lambda m: block, s, flags=re.S)
else:
    first = s.index(r'\section{Place-field rate maps')
    s = s[:first] + block + s[first:]
# macros for main-text floats that remain
s = re.sub(r'\\newcommand\{\\mainFigBrain\}\{[^}]*\}\n\\newcommand\{\\mainTabPhase\}\{[^}]*\}\n\\newcommand\{\\mainFigFunction\}\{[^}]*\}\n\\newcommand\{\\mainTabHorizon\}\{[^}]*\}\n\\newcommand\{\\mainFigFold\}\{[^}]*\}\n',
           lambda m: '\n'.join(r'\newcommand{\%s}{?}' % k for k in ['mainFigOverview', 'mainFigRooms', 'mainFigMatched', 'mainTabPhase', 'mainFigFoldmap', 'mainFigLesion', 'mainFigLearning', 'mainFigRecordings', 'mainTabModels', 'mainTabSignals']) + '\n', s)
# existing SI references to floats that moved into the SI
s = s.replace(r'main text, Table~\mainTabHorizon', r'Table~\ref{si:tab:horizon}').replace(r'Table~\mainTabHorizon', r'Table~\ref{si:tab:horizon}')
s = s.replace(r'main text, Fig.~\mainFigFunction', r'Fig.~\ref{si:fig:function}').replace(r'Fig.~\mainFigFunction', r'Fig.~\ref{si:fig:function}')
s = s.replace(r'Fig.~\mainFigFold', r'Fig.~\ref{si:fig:fold}').replace(r'Fig.~\mainFigBrain', r'main text Fig.~\mainFigRecordings')
s = s.replace(r'main text main text', 'main text')
SI.write_text(s)
left = re.findall(r'\\main(?:FigBrain|FigFunction|TabHorizon|FigFold)\b', s)
print('sections moved:', len(secs), '| stale macros left:', left)
