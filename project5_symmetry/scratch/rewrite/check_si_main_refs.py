"""Check cross-document references after building the eLife main text and supplement."""

import re
from pathlib import Path

REPORT = Path(__file__).resolve().parents[2] / "Report" / "elife"
documents = ("main_best", "supplementary")
labels = {
    document: set(re.findall(r"\\newlabel\{([^}]+)\}", (REPORT / f"{document}.aux").read_text()))
    for document in documents
}

for document, other in (documents, documents[::-1]):
    source = (REPORT / f"{document}.tex").read_text()
    references = set(re.findall(r"\\(?:ref|eqref|pageref)\{X-([^}]+)\}", source))
    missing = references - labels[other]
    if missing:
        raise SystemExit(f"{document}: labels missing in {other}.aux: {', '.join(sorted(missing))}")
    print(f"{document}: {len(references)} cross-document references resolved")
