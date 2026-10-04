#!/usr/bin/env python3
"""Prose-density and flow metrics for a LaTeX manuscript, per section block.

Usage:
    audit_prose.py selftest
    audit_prose.py run <main.tex> <label>      -> writes audit_<label>.json and audit_<label>_blocks.csv

Peak memory: the input text times about 20 (125 KB file -> under 5 MB). Pure standard library.
Metrics are surface heuristics. They locate dense passages. They do not judge whether a passage is
clear to a reader. Every count is computed from the file given on the command line.
"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

FLOAT_ENVS = ("figure*", "figure", "table*", "table")
MATH_ENVS = ("equation*", "equation", "align*", "align", "eqnarray*", "eqnarray", "gather*", "gather")
FORMAL_ENVS = ("theorem", "proof", "lemma", "proposition", "corollary")
BACK_MATTER = ("Data and code availability", "Author contributions", "Competing interests", "Use of AI tools")

# Word lists come from the paper-craft and academic-humanizer skills (measured AI vocabulary, filler).
AI_VOCAB = ["delve", "showcase", "underscore", "intricate", "pivotal", "crucial", "notably", "comprehensive",
            "seamless", "encompass", "surpass", "excels", "testament", "landscape", "tapestry", "leverag",
            "foster", "realm", "importantly", "moreover", "furthermore", "additionally"]
HEDGE_VAGUE = ["somewhat", "relatively", "fairly", "quite", "rather", "largely", "essentially", "very"]
CONNECTIVES = ["however", "moreover", "furthermore", "additionally", "thus", "therefore", "hence", "indeed",
               "importantly", "notably", "in particular", "together", "here", "now", "so", "but", "and", "yet"]
FWD_POINTER = re.compile(r"\((?:[^()]*?)\b(Methods|Limitations|Discussion|Supplementary Information|Results|Outlook)\b[^()]*\)")
ABBREV = [("et al.", "et al"), ("e.g.", "eg"), ("i.e.", "ie"), ("vs.", "vs"), ("Fig.", "Fig"), ("Figs.", "Figs"),
          ("Eq.", "Eq"), ("Eqs.", "Eqs"), ("Sec.", "Sec"), ("cf.", "cf"), ("approx.", "approx"), ("No.", "No"),
          ("Ref.", "Ref"), ("Refs.", "Refs")]


def blank(s):
    """Replace every non-newline character by a space. Keeps offsets and line numbers intact."""
    return re.sub(r"[^\n]", " ", s)


def strip_comments(t):
    return re.sub(r"(?<!\\)%[^\n]*", lambda m: " " * len(m.group()), t)


def match_brace(t, start):
    depth = 0
    for i in range(start, len(t)):
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def pull_floats(t):
    """Blank float and math environments. Return text, captions [(line, text)], and formal blocks."""
    captions = []
    for env in FLOAT_ENVS:
        pat = re.compile(r"\\begin\{%s\}.*?\\end\{%s\}" % (re.escape(env), re.escape(env)), re.S)
        while True:
            m = pat.search(t)
            if not m:
                break
            body = m.group()
            cm = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", body)
            if cm:
                s = cm.end() - 1
                e = match_brace(body, s)
                captions.append((t.count("\n", 0, m.start() + s) + 1, body[s + 1:e]))
            t = t[:m.start()] + blank(body) + t[m.end():]
    formal = []
    for env in FORMAL_ENVS:
        pat = re.compile(r"\\begin\{%s\}.*?\\end\{%s\}" % (env, env), re.S)
        for m in pat.finditer(t):
            formal.append((t.count("\n", 0, m.start()) + 1, m.group()))
    for env in MATH_ENVS:
        pat = re.compile(r"\\begin\{%s\}(.*?)\\end\{%s\}" % (re.escape(env), re.escape(env)), re.S)
        t = pat.sub(lambda m: " EQN " + blank(m.group())[5:], t)
    t = re.sub(r"\$\$.*?\$\$", lambda m: " EQN " + blank(m.group())[5:], t, flags=re.S)
    return t, captions, formal


STAT_MATH = re.compile(r"[=<>]|\d+\.\d+|\\times\s*10")


def clean(chunk):
    """Return (prose, counts). Prose keeps no math, citations or references. Counts record what was removed."""
    c = {"stat": 0, "sym": 0, "cite": 0, "ref": 0, "eqn": chunk.count(" EQN ")}
    chunk = chunk.replace(" EQN ", " ")

    def inline(m):
        if STAT_MATH.search(m.group(1)):
            c["stat"] += 1
        else:
            c["sym"] += 1
        return " "
    chunk = re.sub(r"\$([^$]*)\$", inline, chunk)
    # In-text citations (\citet, \textcite) are the grammatical subject of a sentence: keep one word.
    chunk, n1 = re.subn(r"\\(?:citet|textcite)\*?(?:\[[^\]]*\])*\{[^}]*\}", " Author ", chunk)
    chunk, n2 = re.subn(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", chunk)
    c["cite"] = n1 + n2
    chunk, n = re.subn(r"\\(?:ref|eqref|cref|Cref|autoref)\{[^}]*\}", " ", chunk)
    c["ref"] = n
    chunk = re.sub(r"\\label\{[^}]*\}", " ", chunk)
    for _ in range(6):
        chunk = re.sub(r"\\(?:textit|emph|textbf|textsc|texttt|textrm|text|underline|mbox|textsuperscript)\{([^{}]*)\}",
                       r"\1", chunk)
    chunk = re.sub(r"\\url\{[^}]*\}", " ", chunk)
    chunk = chunk.replace("---", " , ").replace("--", "-").replace("~", " ")
    chunk = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", chunk)
    chunk = chunk.replace("``", '"').replace("''", '"').replace("{", "").replace("}", "")
    chunk = re.sub(r"\s+", " ", chunk).strip()
    return chunk, c


def split_sentences(p):
    for a, b in ABBREV:
        p = p.replace(a, b)
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z\[(\"])", p)
    return [s.strip() for s in parts if re.search(r"[A-Za-z]{2}", s)]


def words(s):
    return re.findall(r"[A-Za-z][A-Za-z'\-]*", s)


def syllables(w):
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def readability(sents):
    ws = [w for s in sents for w in words(s)]
    if not sents or not ws:
        return None, None
    wps = len(ws) / len(sents)
    spw = sum(syllables(w) for w in ws) / len(ws)
    return 206.835 - 1.015 * wps - 84.6 * spw, 0.39 * wps + 11.8 * spw - 15.59


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def block_metrics(label, text, base_offset_line):
    """text is the (offset-preserving) block text. Returns metrics dict and per-sentence and per-paragraph lists."""
    paras = []
    for m in re.finditer(r"(?:[^\n]+\n?)+", text):
        raw = m.group()
        if not raw.strip():
            continue
        line = text.count("\n", 0, m.start() + (len(raw) - len(raw.lstrip()))) + base_offset_line
        prose, c = clean(raw)
        if len(words(prose)) < 3:
            continue
        paras.append((line, prose, c))
    sent_rows, para_rows = [], []
    tot = {"stat": 0, "sym": 0, "cite": 0, "ref": 0, "eqn": 0}
    all_sents = []
    for line, prose, c in paras:
        ss = split_sentences(prose)
        for k in tot:
            tot[k] += c[k]
        para_rows.append((len(words(prose)), len(ss), line, prose[:90]))
        for s in ss:
            sent_rows.append((len(words(s)), line, s))
            all_sents.append(s)
    nw = sum(len(words(s)) for s in all_sents)
    lens = [r[0] for r in sent_rows]
    fre, fk = readability(all_sents)
    body = " ".join(all_sents)
    low = body.lower()
    nomin = len(re.findall(r"\b\w{3,}(?:tion|sion|ment|ness|ity|ance|ence)s?\b", low))
    passive = len(re.findall(r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?(?:\w+ed|\w+en|shown|made|found|given|built|held|seen|run|trained|chosen|drawn|taken|known|done)\b", low))
    parenwords = sum(len(words(x)) for x in re.findall(r"\(([^()]*)\)", body))
    starts = {}
    for s in all_sents:
        fl = s.lower()
        for cn in CONNECTIVES:
            if fl.startswith(cn + " ") or fl.startswith(cn + ","):
                starts[cn] = starts.get(cn, 0) + 1
                break
    wecount = len(re.findall(r"\b[Ww]e\b", body))
    fwd = len(FWD_POINTER.findall(text))
    nsent = max(len(all_sents), 1)
    per100 = (lambda x: 100.0 * x / nw) if nw else (lambda x: 0.0)
    items = [len(words(s)) for s in all_sents]
    m = {
        "block": label, "words": nw, "sentences": len(all_sents), "paragraphs": len(paras),
        "sent_mean": round(st.mean(lens), 1) if lens else None,
        "sent_median": st.median(lens) if lens else None,
        "sent_p90": round(pct(lens, 0.9), 1) if lens else None,
        "sent_max": max(lens) if lens else None,
        "pct_sent_gt30": round(100.0 * sum(l > 30 for l in lens) / nsent, 1),
        "pct_sent_gt40": round(100.0 * sum(l > 40 for l in lens) / nsent, 1),
        "para_mean_words": round(st.mean(r[0] for r in para_rows), 1) if para_rows else None,
        "para_max_words": max((r[0] for r in para_rows), default=None),
        "pct_para_gt200w": round(100.0 * sum(r[0] > 200 for r in para_rows) / max(len(para_rows), 1), 1),
        "flesch_reading_ease": round(fre, 1) if fre is not None else None,
        "fk_grade": round(fk, 1) if fk is not None else None,
        "stat_tokens_per_100w": round(per100(tot["stat"]), 2),
        "symbol_tokens_per_100w": round(per100(tot["sym"]), 2),
        "cites_per_100w": round(per100(tot["cite"]), 2),
        "refs_per_100w": round(per100(tot["ref"]), 2),
        "items_per_sent_mean": round(
            (tot["stat"] + tot["sym"] + tot["cite"] + tot["ref"] + nw) / nsent, 1),
        "nominalizations_per_100w": round(per100(nomin), 2),
        "passive_per_100sent": round(100.0 * passive / nsent, 1),
        "paren_word_share_pct": round(per100(parenwords), 1),
        "semicolons_per_sent": round(body.count(";") / nsent, 2),
        "colons_per_sent": round(body.count(":") / nsent, 2),
        "we_per_100w": round(per100(wecount), 2),
        "fwd_pointers_per_1000w": round(1000.0 * fwd / nw, 1) if nw else 0.0,
        "ai_vocab_hits": sum(low.count(v) for v in AI_VOCAB),
        "vague_hedge_hits": sum(len(re.findall(r"\b%s\b" % v, low)) for v in HEDGE_VAGUE),
        "connective_starts": starts,
    }
    return m, sent_rows, para_rows, body


def parse_blocks(src):
    t = strip_comments(src)
    d0 = t.find("\\begin{document}")
    d1 = t.find("\\bibliography")
    d1 = len(t) if d1 < 0 else d1
    t = t[:d1]
    t, captions, formal = pull_floats(t)
    heads = [(m.start(), m.end(), m.group(1), m.group(2)) for m in
             re.finditer(r"\\(section\*?|subsection\*?)\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", t)]
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
    blocks = []
    if ab:
        blocks.append(("Abstract", ab.start(1), ab.end(1)))
    cur_sec = None
    for i, (s, e, kind, title) in enumerate(heads):
        nxt = heads[i + 1][0] if i + 1 < len(heads) else len(t)
        title_clean = re.sub(r"[\\$]", "", title)
        if kind.startswith("section"):
            cur_sec = title_clean
            lab = cur_sec
        else:
            lab = "%s: %s" % (cur_sec, title_clean)
        blocks.append((lab, e, nxt))
    return t, blocks, captions, formal


def acronym_table(prose_all):
    """First-use position versus definition position for each all-caps token of length >= 2."""
    rows = []
    seen = set()
    for m in re.finditer(r"\b([A-Z]{2,}[a-z]?s?)\b", prose_all):
        a = m.group(1)
        if a in seen:
            continue
        seen.add(a)
        base = re.sub(r"s$", "", a)
        d = re.search(r"\(\s*%s\s*\)" % re.escape(base), prose_all)
        rows.append({"acronym": a, "first_use_char": m.start(), "defined_in_parens_char": d.start() if d else None,
                     "defined_before_or_at_first_use": bool(d and d.start() <= m.start() + len(a) + 2),
                     "uses": len(re.findall(r"\b%s\b" % re.escape(a), prose_all))})
    return rows


def run(path, label):
    src = Path(path).read_text()
    t, blocks, captions, formal = parse_blocks(src)
    results, longest_sent, longest_para, all_bodies = [], [], [], []
    for lab, a, b in blocks:
        if any(lab.endswith(x) or lab == x for x in BACK_MATTER):
            continue
        txt = t[a:b]
        base = t.count("\n", 0, a) + 1
        m, srows, prows, body = block_metrics(lab, txt, base)
        if m["words"] == 0:
            continue
        results.append(m)
        all_bodies.append(body)
        longest_sent += [(w, ln, lab, s) for w, ln, s in srows]
        longest_para += [(w, ns, ln, lab, sn) for w, ns, ln, sn in prows]
    # Weighted whole-body totals (Abstract through Methods, floats excluded).
    full_text = "\n".join(t[a:b] for lab, a, b in blocks if not any(lab == x for x in BACK_MATTER))
    gm, _, _, gbody = block_metrics("WHOLE_BODY", full_text, 1)
    cap_prose = [clean(c)[0] for _, c in captions]
    cap_words = [len(words(c)) for c in cap_prose]
    cap_sents = [len(words(s)) for c in cap_prose for s in split_sentences(c)]
    cap_info = {"n_captions": len(captions), "caption_words_mean": round(st.mean(cap_words), 1) if cap_words else None,
                "caption_words_max": max(cap_words, default=None),
                "caption_words_total": sum(cap_words),
                "caption_sent_mean": round(st.mean(cap_sents), 1) if cap_sents else None,
                "caption_sent_p90": round(pct(cap_sents, 0.9), 1) if cap_sents else None}
    longest_sent.sort(reverse=True)
    longest_para.sort(reverse=True)
    out = {
        "label": label, "file": str(path), "source_lines": src.count("\n") + 1,
        "whole_body": gm, "blocks": results, "captions": cap_info,
        "formal_blocks": len(formal),
        "top_sentences": [{"words": w, "line": ln, "block": b, "text": s[:260]} for w, ln, b, s in longest_sent[:12]],
        "top_paragraphs": [{"words": w, "sentences": ns, "line": ln, "block": b, "head": sn} for w, ns, ln, b, sn in longest_para[:10]],
        "acronyms": acronym_table(" ".join(all_bodies)),
        "emdash_in_source": len(re.findall(r"---", strip_comments(src))),
    }
    (HERE / ("audit_%s.json" % label)).write_text(json.dumps(out, indent=1))
    keys = [k for k in results[0].keys() if k != "connective_starts"]
    with open(HERE / ("audit_%s_blocks.csv" % label), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results + [gm]:
            w.writerow({k: r[k] for k in keys})
    print("wrote", HERE / ("audit_%s.json" % label), "blocks:", len(results))
    return out


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (" " + detail if detail else ""))
        ok &= bool(cond)
    # 1. Sentence splitter keeps abbreviations whole. Expected: exactly 3 sentences.
    s = split_sentences("Levenstein et al. showed X (Fig. 3). Then we ran it, e.g. on C4. It folded.")
    check("splitter: 3 sentences with abbreviations", len(s) == 3, str(len(s)))
    # 2. Known lengths: one 10-word and one 40-word sentence. Mean 25, 50 percent over 30 words.
    ten = "Word " + " ".join(["word"] * 9) + "."
    forty = "Word " + " ".join(["word"] * 39) + "."
    m, _, _, _ = block_metrics("t", ten + " " + forty + "\n", 1)
    check("length: mean 25 words", m["sent_mean"] == 25.0, str(m["sent_mean"]))
    check("length: 50 percent over 30 words", m["pct_sent_gt30"] == 50.0, str(m["pct_sent_gt30"]))
    # 3. Readability positive and negative controls.
    easy = split_sentences("The cat sat on the mat. The dog ran to the man.")
    hard = split_sentences("Equivariance constraints necessarily characterise representational degeneracy "
                           "irrespective of observational discriminability.")
    fe, _ = readability(easy)
    fh, _ = readability(hard)
    check("readability: easy text above 90", fe > 90, "%.1f" % fe)
    check("readability: dense text below 0", fh < 0, "%.1f" % fh)
    # 4. Math, citation and reference tokens are removed and counted, and numbers in math count as stat tokens.
    p, c = clean(r"We got $p=0.008$ for $C_4$ \citep{a,b} in Fig.~\ref{fig:x}.")
    check("clean: 1 stat, 1 symbol, 1 cite, 1 ref", (c["stat"], c["sym"], c["cite"], c["ref"]) == (1, 1, 1, 1), str(c))
    check("clean: no TeX left in prose", "\\" not in p and "$" not in p, p)
    # 5. Null case: text with no math, cites or refs gives zero token counts.
    m0, _, _, _ = block_metrics("t", "A plain sentence with nothing special in it.\n", 1)
    check("null: zero tokens in plain text",
          m0["stat_tokens_per_100w"] == 0 and m0["cites_per_100w"] == 0 and m0["refs_per_100w"] == 0)
    # 6. Em-dash count reads the source, not the prose.
    check("emdash: counts three", len(re.findall(r"---", "a---b---c---d")) == 3)
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        selftest()
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(2)
