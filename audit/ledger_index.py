"""Build EXPERIMENT_INDEX.csv, one row per `## ` section of EXPERIMENT_LEDGER.md.

Run from the repository root:  python3 audit/ledger_index.py

Every column is extracted mechanically from the ledger text. The index finds a section and its
files. It does not judge a result: read the ledger section for the verdict.

Peak memory: the ledger text (about 2 MB) plus the list of tracked paths. Runtime under 2 s.
"""
import csv
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "EXPERIMENT_LEDGER.md"
OUT = ROOT / "EXPERIMENT_INDEX.csv"

HEAD = re.compile(r"^## (\S+?)\.? (.*)$")
DATE = re.compile(r"(\d{4}-\d{2}-\d{2})|(\d{1,2}) (October|November|December) (2026)")
MONTH = {"October": "10", "November": "11", "December": "12"}
CODE = re.compile(r"[\w./~-]*\w\.py\b")
OUTPUT = re.compile(r"(?:~/symm/results|outputs)/[\w./-]*\w")
# A paragraph or heading whose opening label names a result. Prose that only mentions the word does
# not count. A blank cell means no such label was found. It does not mean the section has no result.
OUTCOME = re.compile(r"(?mi)^(?!## )(?:#+ )?(?:\*\*)?[^.:(\n]{0,70}\b(?:outcomes?|results?|verdicts?|reading)\b[^.:(\n]{0,40}[.:(—]")


def first_date(text):
    m = DATE.search(text)
    if not m:
        return ""
    if m.group(1):
        return m.group(1)
    return f"{m.group(4)}-{MONTH[m.group(3)]}-{int(m.group(2)):02d}"


def main():
    lines = LEDGER.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    by_name = {}
    for path in tracked:
        by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)

    rows = []
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        section_id, title = HEAD.match(lines[start]).groups()
        body = "\n".join(lines[start:end])
        head = lines[start].lower()
        code = sorted(set(CODE.findall(body)))
        # A cited script counts as present when its path exists, or when one tracked file has its name.
        missing = [c for c in code if not (ROOT / c).exists() and not by_name.get(c.rsplit("/", 1)[-1])]
        outputs = sorted(set(OUTPUT.findall(body)))
        local = [o for o in outputs if o.startswith("outputs/")]
        rows.append({
            "section": section_id,
            "title": title.split(" (")[0],
            "date": first_date(lines[start]) or first_date(body),
            "design_words_in_heading": " ".join(w for w in ("confirmatory", "exploratory") if w in head),
            "not_launched_in_heading": "yes" if "not launched" in head else "",
            "result_label_found": "yes" if OUTCOME.search(body) else "",
            "ledger_line": start + 1,
            "n_lines": end - start,
            "code_paths": "; ".join(code),
            "code_paths_not_found": "; ".join(missing),
            "local_output_paths": "; ".join(local),
            "local_output_paths_not_found": "; ".join(o for o in local if not (ROOT / o).exists()),
            "cpu_angad_output_paths": "; ".join(o for o in outputs if o.startswith("~/symm")),
        })

    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} sections -> {OUT.name}")


if __name__ == "__main__":
    main()
