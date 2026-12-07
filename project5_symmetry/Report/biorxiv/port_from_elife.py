import argparse
from pathlib import Path
import re
import shutil

parser = argparse.ArgumentParser(description="Port the canonical manuscript to the bioRxiv layout.")
parser.add_argument("--working", action="store_true", help="Build the current manuscript and scoped supplement in biorxiv_updated.")
args = parser.parse_args()
template = Path(__file__).resolve().parent
report = template.parent
elife = report / "elife"
dest = report / "biorxiv_updated" if args.working else template
# Since 25 November 2026 biorxiv_updated/main.tex is edited directly and is newer than elife/main_best.tex
# (rewritten abstract and sections; two figures exist only there). With --working, an existing
# biorxiv_updated/main.tex is the source: it is kept, and only the supplement, class and style are regenerated.
keep_main = args.working and (dest / "main.tex").exists()
src = (elife / "main_best.tex").read_text()

# --- extract title ---
title = re.search(r'\\title\{(.+?)\}', src, re.S).group(1).strip()
title = re.sub(r'\s+', ' ', title)

# --- extract abstract inner text ---
ab,  = re.findall(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', src, re.S)
ab = ab.replace(r'\noindent', '').strip()

# --- extract body: from the Author summary (or \section{Introduction}) up to \bibliography ---
_start = r'\section*{Author summary}' if r'\section*{Author summary}' in src else r'\section{Introduction}'
body = src[src.index(_start):src.index(r'\bibliography')].rstrip()

# --- transforms for two-column HenriquesLab class ---
body = body.replace(r'\section{',   r'\section*{')
body = body.replace(r'\subsection{',r'\subsection*{')
# wide floats span both columns
body = re.sub(r'\\begin\{figure\}\[[^\]]*\]', r'\\begin{figure*}', body)
body = body.replace(r'\end{figure}', r'\end{figure*}')
body = re.sub(r'\\begin\{table\}\[[^\]]*\]', r'\\begin{table*}', body)
body = body.replace(r'\end{table}', r'\end{table*}')

preamble = r"""%% catoptions (2014) and xwatermark (2012), both pulled in by the class, patch \begin{document}
%% in a way that conflicts with LaTeX's 2020 hook system ("Extra \endgroup" on modern TeX Live)
%% -- pin the format to pre-hook behaviour.
\RequirePackage[2020-01-01]{latexrelease}
\documentclass[times, twoside]{zHenriquesLab-StyleBioRxiv}
\usepackage{booktabs}
\usepackage{amsmath}

\graphicspath{{figures/}}
\leadauthor{Ravulapalli}

\begin{document}

\title{%s}
\shorttitle{%s}

\author[1,\Letter]{Manas Venkata Sai Ravulapalli}
\affil[1]{Ashoka University, Sonipat, Haryana, India}

\maketitle
\makeatletter
%% The 2020 kernel rollback this class needs breaks hyperref's \ref (it printed the caption text and the
%% anchor name). Print the number from the label record {number}{page}{title}{anchor}{}, linked to its anchor.
\def\bx@reffive#1#2#3#4#5{\hyperlink{#4}{#1}}
\DeclareRobustCommand{\ref}[1]{\@ifundefined{r@#1}{\textbf{??}}%%
  {\expandafter\expandafter\expandafter\bx@reffive\csname r@#1\endcsname}}
\makeatother
\setlength{\floatsep}{16pt plus 4pt minus 2pt}
\setlength{\dblfloatsep}{16pt plus 4pt minus 2pt}

\begin{abstract}
%s
\end{abstract}

\begin{keywords}
predictive learning | cognitive map | hippocampus | symmetry | place cells | head direction
\end{keywords}

\begin{corrauthor}
manasvenkatasai.ravulapalli\_ug2023\at ashoka.edu.in
\end{corrauthor}

""" % (title, title, ab)

tail = r"""

\bibliography{../references}

\end{document}
"""

out = preamble + body + tail
if args.working:
    out = out.replace("\\begin{figure*}\n", "\\begin{figure*}[t]\n")
    out = out.replace("\\begin{table*}\n", "\\begin{table*}[t]\n")
    out = out.replace("\\begin{abstract}\n", "\\begin{abstract}\n\\noindent\n", 1)
    out = out.replace("\\begin{fullwidth}\n", "").replace("\\end{fullwidth}\n", "")
    out = out.replace("width=180mm]{figures/fig1_overview.pdf}", "width=\\textwidth]{figures/fig1_overview.pdf}")
    # Flush the two-cue illustration before the next wide table can enter the float queue.
    section = r"\subsection*{Relation to other models of the spatial code}"
    if out.count(section) != 1:
        raise ValueError("Expected a single model-comparison subsection")
    out = out.replace(section, "\\clearpage\n" + section)

    si = (elife / "supplementary.tex").read_text()
    si = si.replace("Predictive learning folds spatial maps along symmetries", title)
    si = si.replace(r"\maketitle", r"\maketitle\thispagestyle{fancy}", 1)
    for section_title in ("The model against the animal literature", "CA1 reanalysis: exploratory and non-diagnostic"):
        start = si.index(r"\section{" + section_title + "}")
        end = si.index(r"\section{", start + 1)
        si = si[:start] + si[end:]
    si = si.replace(
        r"\usepackage[hidelinks]{hyperref}",
        "\\usepackage{xurl}\n\\usepackage[hidelinks]{hyperref}\n"
        r"\renewcommand*{\HyperDestNameFilter}[1]{supp.#1}",
    )
    si = re.sub(r"\\texttt\{((?:analysis/|test\\_|overfolding\\_)[^{}]+)\}",
                lambda m: r"\path{" + m[1].replace(r"\_", "_") + "}", si)
    si = si.replace("Offline replay: extensive only under the full heading, and not reduced by the fold",
                    "Offline rollouts by heading condition")
    si = si.replace("Other architectures: the fold is general, separating twins is not",
                    "Twin decoding in other tested architectures")

    dest.mkdir(exist_ok=True)
    cls_name = "zHenriquesLab-StyleBioRxiv.cls"
    cls = (template / cls_name).read_text()
    # The class's kernel rollback makes hyperref's LastPage reference print its anchor too.
    cls = cls.replace(r"\pageref{LastPage}", r"\getpagerefnumber{LastPage}")
    (dest / cls_name).write_text(cls)
    shutil.copyfile(template / "zHenriquesLab-StyleBib.bst", dest / "zHenriquesLab-StyleBib.bst")
    (dest / "supplementary.tex").write_text(si)
    for name in sorted(set(re.findall(r"\{(figures/[A-Za-z0-9_]+\.pdf)\}", si if keep_main else out + si))):
        target = dest / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(elife / name, target)

if keep_main:
    print(f"kept {dest / 'main.tex'} (the source of the working manuscript); regenerated the supplement only")
else:
    (dest / "main.tex").write_text(out)
    print(f"wrote {dest / 'main.tex'}")
print("title:", title[:70], "...")
print("abstract words:", len(ab.split()))
print("figure* envs:", out.count(r'\begin{figure*}'), " table* envs:", out.count(r'\begin{table*}'))
print("section*:", out.count(r'\section*{'), " subsection*:", out.count(r'\subsection*{'))
