"""Print poster for NeurReps, based on the companion preprint.

Reconstructs the three plots from archived scoring rows.
Run with --results to supply a different environment_memory directory.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median

from reportlab.graphics import renderPDF
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
MARKS = HERE.parent / "branding"
URL = "https://openreview.net/forum?id=QVDEF2Z585"
CONTACT = "manasvenkatasai.ravulapalli_ug2023@ashoka.edu.in"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
for name, filename in {"Body": "Comic Sans MS.ttf", "Strong": "Comic Sans MS Bold.ttf"}.items():
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Strong")

W, H = 61 * cm, 85 * cm
M = 66
USABLE = W - 2 * M
PAPER = HexColor("#FBF8F0")
INK = HexColor("#152E39")
MUTED = HexColor("#43535A")
RULE = HexColor("#D7D8CB")
AXIS = HexColor("#385F85")
PARITY = HexColor("#146D60")
WARM = HexColor("#A2442B")
CONST = HexColor("#686F7E")

poster = Canvas(str(HERE / "neur-reps-2026-poster.pdf"), pagesize=(W, H), pageCompression=1)
poster.setTitle("What a predictive map keeps · NeurReps 2026")
poster.setAuthor("Manas Venkata Sai Ravulapalli")
DARK = HexColor("#163741")
MINT = HexColor("#BCE5CE")
PEACH = HexColor("#FFCA9D")
PALE = HexColor("#DFEFE8")

poster.setSubject("NeurReps 2026 · Results from the companion preprint")


def box(x, y, w, h, fill, radius=0, edge=None):
    poster.setFillColor(fill)
    if edge:
        poster.setStrokeColor(edge)
        poster.setLineWidth(1.2)
    if radius:
        poster.roundRect(x, H-y-h, w, h, radius, stroke=bool(edge), fill=1)
    else:
        poster.rect(x, H-y-h, w, h, stroke=bool(edge), fill=1)


def line(x0, y0, x1, y1, colour=RULE, width=1.8, dash=None):
    poster.setStrokeColor(colour)
    poster.setLineWidth(width)
    poster.setDash(dash or [])
    poster.line(x0, H-y0, x1, H-y1)
    poster.setDash([])


def text(x, y, value, size=29, font="Body", colour=INK, align="left", max_width=None):
    used = pdfmetrics.stringWidth(value, font, size)
    if max_width is not None:
        assert used <= max_width, (value, used, max_width)
    poster.setFont(font, size)
    poster.setFillColor(colour)
    methods = {"left": poster.drawString, "centre": poster.drawCentredString, "right": poster.drawRightString}
    methods[align](x, H-y-size*.86, value)


def prose(x, y, width, value, size=30, colour=INK, max_height=None):
    style = ParagraphStyle("poster", fontName="Body", fontSize=size, leading=1.29 * size,
                           textColor=colour, allowWidows=0, allowOrphans=0)
    block = Paragraph(value, style)
    _, h = block.wrap(width, H)
    if max_height is not None:
        assert h <= max_height, (value, h, max_height)
    block.drawOn(poster, x, H-y-h)
    return h


def image(path, x, y, w, h):
    poster.drawImage(str(path), x, H-y-h, w, h, preserveAspectRatio=True,
                     anchor="c", mask="auto")


def chip(x, y, w, h, value, fill, ink=INK, size=25):
    box(x, y, w, h, fill, radius=10)
    text(x+w/2, y+(h-size)/2-2, value, size, "Strong", ink, align="centre", max_width=w-20)


def read_table(file):
    with file.open(newline="") as stream:
        yield from csv.DictReader(stream)


def matched_source(root):
    cases = defaultdict(list)
    for row in read_table(root / "pca_copy_transfer" / "scores.csv"):
        late_trained = row["model"] == "trained" and row["step"] == "80000"
        if row["eval"] == "True" and row["eligible"] == "True" and (late_trained or row["model"] == "reservoir"):
            cases[row["world"], row["model"], row["seed"]].append(float(row["target"]))
    groups = defaultdict(list)
    for (world, model, _), data in cases.items():
        groups[world, model].append(mean(data))
    expected = {("s2", "trained"): 1.012, ("s2", "reservoir"): .665,
                ("s4", "trained"): 1.292, ("s4", "reservoir"): .760}
    assert {k: round(median(v), 3) for k, v in groups.items()} == expected
    return groups


def objective(root):
    scores = defaultdict(list)
    directory = root / "correspondence_objective" / "replication"
    for file in sorted(directory.glob("s4_*_1000_transfer.csv")):
        for row in read_table(file):
            if row["eval"] == row["eligible"] == "True" and row["arm"] in ("shared", "reflected"):
                scores[row["arm"], row["seed"], int(row["phase"])].append(float(row["shape"]))
    out = {}
    for arm in ("shared", "reflected"):
        seeds = sorted({seed for a, seed, _ in scores if a == arm})
        assert len(seeds) == 8
        out[arm] = [[mean(scores[arm, seed, phase]) for phase in (1, 2, 3)] for seed in seeds]
    return out


def conflict(root):
    modes = defaultdict(list)
    directory = root / "sensory_correspondence" / "physics"
    for row in read_table(directory / "rotation_modes.csv"):
        if row["world"] == "s4" and row["step"] == "1000" and row["parity"] == "True":
            modes[row["arm"], row["seed"]].append(100 * float(row["latent_mode_variance"]))
    fractions = {arm: median(mean(v) for (a, _), v in modes.items() if a == arm)
                 for arm in ("conflict_view", "conflict_joint")}
    assert round(fractions["conflict_view"], 3) == .028 and round(fractions["conflict_joint"], 1) == 11.9

    cases = defaultdict(list)
    for file in sorted((root / "sensory_correspondence" / "scoring").glob("s4_*_1000_transfer.csv")):
        for row in read_table(file):
            if row["eval"] == row["eligible"] == "True" and int(row["phase"]) % 2:
                cases[row["arm"], row["seed"]].append(float(row["shape"]))
    seeds = sorted({seed for arm, seed in cases if arm == "conflict_joint"})
    penalty = median(mean(cases["conflict_joint", s]) - mean(cases["conflict_view", s]) for s in seeds)
    assert len(seeds) == 8 and round(penalty, 3) == -.279

    parsed = defaultdict(dict)
    for row in read_table(root / "wall_goal_transfer" / "parity" / "seed_means.csv"):
        if row["arm"] == "conflict_joint":
            parsed[row["world"], row["seed"]][row["edit"]] = float(row["pearson"])
    changes = defaultdict(list)
    for (world, _), v in parsed.items():
        shams = [x for k, x in v.items() if k.startswith("sham")]
        assert len(shams) == 16
        for edit, value in (("Full", v["parity"]), ("Sham", median(shams)), ("Reverse", v["reverse"])):
            changes[world, edit].append(value-v["native"])
    assert set(map(len, changes.values())) == {8}
    assert [round(median(changes[w,"Full"]), 3) for w in ("s2", "s4")] == [.155, .313]
    return fractions, penalty, changes


def dot(x, y, colour, rad=5, outline=False):
    poster.setFillColor(white if outline else colour)
    poster.setStrokeColor(colour)
    poster.setLineWidth(2)
    poster.circle(x, H-y, rad, stroke=outline, fill=1)


def blend(colour, weight=.32):
    return Color(*(1-weight+weight*c for c in (colour.red, colour.green, colour.blue)))


def grid(x, width, top, bottom, limits, ticks):
    low, high = limits
    def y(value):
        return bottom - (value-low) / (high-low) * (bottom-top)
    for tick in ticks:
        pos = y(tick)
        raw_label = f"{tick:.1f}".replace("-", "−")
        text(x-12, pos-11, raw_label, 21, colour=MUTED, align="right")
        line(x, pos, x+width, pos, RULE if tick else AXIS, 1.1 if tick else 1.8)
    return y


def colour_key(x, y, label, colour, open_dot=False):
    dot(x+8, y+13, colour, 5.5, open_dot)
    text(x+22, y, label, 22, colour=MUTED)


def qr_at(x, y, size):
    qr = QrCodeWidget(URL)
    x0, y0, x1, y1 = qr.getBounds()
    factor = size / (x1-x0)
    d = Drawing(size, size, transform=[factor, 0, 0, factor, -x0*factor, -y0*factor])
    d.add(qr)
    renderPDF.draw(d, poster, x, H-y-size)
    poster.linkURL(URL, (x, H-y-size, x+size, H-y), relative=0, thickness=0)


parser=ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=HERE.parents[2] / "outputs" / "environment_memory")
args=parser.parse_args()
matched = matched_source(args.results)
feature = objective(args.results)
mode, penalty, edits = conflict(args.results)

# Masthead. The title and every chart use Comic Sans MS.
box(0, 0, W, H, PAPER)
text(M, 55, "NeurReps 2026  /  NeurIPS Workshop", 28, "Strong", PARITY)
image(MARKS / "ashoka-university.png", W-M-291, 30, 112, 128)
line(W-M-152, 37, W-M-152, 148, RULE)
image(MARKS / "efficient-comp.png", W-M-112, 35, 85, 85)
text(W-M-70, 128, "Efficient Comp", 18, "Strong", align="centre")

text(M-4, 176, "What a predictive map keeps", 101, "Strong", max_width=USABLE+7)
text(M, 305, "Manas Venkata Sai Ravulapalli", 27, "Strong")
text(M+501, 306, "Ashoka University, Sonipat, India", 26, colour=MUTED)
line(M, 366, W-M, 366, INK, 2.8)
text(M, 387, "A more orderly map can transfer a goal less accurately.", 43, "Strong",
     max_width=USABLE)

# Put the experimentally isolated mechanism first.
hero = 468
box(M, hero, USABLE, 454, DARK, radius=20)
text(M+39, hero+27, "Predict the conflict", 53, "Strong", white)
prose(M+42, hero+101, USABLE-84,
      "We hold vision and odour inputs fixed, then train the network to forecast either vision alone or both.",
      size=28, colour=PALE, max_height=74)
for i,(angle, odour) in enumerate(zip(("0°","90°","180°","270°"),("A","B","A","B"),strict=True)):
    cx=M+584+i*284
    text(cx, hero+178, angle, 25, "Strong", PALE, align="centre")
    # The same schematic view is drawn at all four rotations.
    for r, row in enumerate(((0,1,0),(1,1,0),(0,0,1))):
        for c, landmark in enumerate(row):
            box(cx-27+c*19, hero+218+r*19, 16, 16, MINT if landmark else HexColor("#41616A"), radius=2)
    chip(cx-78, hero+300, 156, 66, odour, PEACH if odour=="B" else MINT, DARK, 36)
text(M+42, hero+231, "Shared visual target", 30, "Strong", white)
text(M+42, hero+316, "Conflicting odour", 30, "Strong", white)
text(M+43, hero+392, "With a linear forecast head, accurate odour prediction requires an alternating state component.",
     29, "Strong", white, max_width=USABLE-95)

# Two distinct measurements, with the frozen-readout result taking the larger plot.
mx, ix = M, M+775
line(M+738, 971, M+738, 1461, RULE, 2)
text(mx, 960, "Measure the alternating mode", 39, "Strong", max_width=712)
prose(mx, 1021, 710, "Median fraction of state variance in the alternating mode in the quarter-turn arena.",
      size=28, max_height=110)

values_y=1131
text(mx, values_y, f"{mode['conflict_view']:.3f}%", 64, "Strong", AXIS)
line(mx+270, values_y+40, mx+329, values_y+40, MUTED, 4)
line(mx+313, values_y+25, mx+329, values_y+40, MUTED, 4)
line(mx+313, values_y+55, mx+329, values_y+40, MUTED, 4)
text(mx+365, values_y, f"{mode['conflict_joint']:.1f}%", 64, "Strong", WARM)
text(mx+2, values_y+84, "Vision forecast", 24, "Strong", AXIS)
text(mx+370, values_y+84, "Vision and odour forecast", 24, "Strong", WARM)
prose(mx, 1284, 699,
      f"At matched source error, the conflicting odour forecast lowered goal-shape correlation by <b>{abs(penalty):.3f}</b> in the affected quarter-turn regions (paired median).",
      size=27.5, max_height=160)

text(ix, 960, "Correct the mode", 39, "Strong")
text(ix, 1021, "Change in goal-shape correlation  ·  Fixed readout", 25, colour=MUTED,
     max_width=800)
y=grid(ix+77, 735, 1116, 1337, (-.4,.4), (-.4,-.2,0,.2,.4))
for j,edit in enumerate(("Full","Sham","Reverse")):
    x=ix+179+j*233
    for i,(world,colour) in enumerate((("s2",AXIS),("s4",PARITY))):
        place=x+(i-.5)*47
        vals=sorted(edits[world,edit])
        for n,v in enumerate(vals):
            dot(place+(n-(len(vals)-1)/2)*3.5,y(v),blend(colour,.68),4.8)
        line(place-18,y(median(vals)),place+18,y(median(vals)),colour,4.3)
    text(x,1351,edit,23,align="centre")
colour_key(ix+135,1387,"Half-turn",AXIS)
colour_key(ix+385,1387,"Quarter-turn",PARITY)
prose(ix, 1427, 812,
      "With supplied position pairs, full correction improved goal shape in every run (8/8 in each arena).",
      size=25, max_height=69)

# The input bound and unchanged-representation transfer evidence follow the mechanism.
line(M, 1528, W-M, 1528, INK, 2.3)
text(M, 1554, "What transfers between regions", 49, "Strong")
prose(M+802, 1549, USABLE-802,
      "The input sets the limit. When two places yield indistinguishable histories, a readout cannot identify them above chance under a balanced prior.",
      size=24, max_height=112)

lx, rx = M, M+814
line(M+773, 1691, M+773, 2142, RULE, 2)
text(lx, 1678, "Worse transfer at matched source error", 33, "Strong", max_width=740)
prose(lx, 1730, 720,
      "Fit goals in one region and match error there to a wider tuned reservoir. Test in unlabelled regions.",
      size=25.5, max_height=71)
text(lx, 1809, "Normalized target error  ·  Lower is better", 23, colour=MUTED)
y = grid(lx+72, 663, 1863, 2026, (0, 1.5), (0,.5,1,1.5))
for group,world in enumerate(("s2","s4")):
    cx=lx+209+group*327
    for i,(model, colour, hollow) in enumerate((("trained",AXIS,False),("reservoir",CONST,True))):
        place=cx+(i-.5)*107
        vals=sorted(matched[world,model])
        for n,v in enumerate(vals):
            dot(place+(n-(len(vals)-1)/2)*9,y(v),colour,5,hollow)
        line(place-24,y(median(vals)),place+24,y(median(vals)),colour,4)
    text(cx,2037,("Half-turn","Quarter-turn")[group],24,align="centre")
colour_key(lx+103,2075,"Late-trained",AXIS)
colour_key(lx+359,2075,"Tuned reservoir",CONST,True)
prose(lx, 2130, 719,
      "Orthogonal realignment with supplied position pairs recovers goal shape without changing the readout or within-region distances.",
      size=23.8, max_height=95)

text(rx, 1678, "Shared targets improve transfer", 33, "Strong", max_width=783)
prose(rx,1730,775,
      "Train with shared or reflected future features. The two targets agree after half a turn.",
      size=25.5,max_height=71)
text(rx,1809,"Target goal-shape correlation",23,colour=MUTED)
y=grid(rx+72,709,1863,2026,(0,1.0),(0,.5,1))
xp=[rx+176,rx+421,rx+666]
for arm,colour in (("shared",PARITY),("reflected",WARM)):
    shift=-7 if arm=="shared" else 7
    x=[p+shift for p in xp]
    for values in feature[arm]:
        for j in range(2):
            line(x[j],y(values[j]),x[j+1],y(values[j+1]),blend(colour,.23),1.5)
    med=list(map(median,zip(*feature[arm],strict=True)))
    for j in range(2):
        line(x[j],y(med[j]),x[j+1],y(med[j+1]),colour,4.3)
    for a,v in zip(x,med,strict=True):
        dot(a,y(v),colour,5.9)
for x,angle in zip(xp,("90°","180°","270°"),strict=True):
    text(x,2037,angle,24,align="centre")
colour_key(rx+111,2075,"Shared targets",PARITY)
colour_key(rx+397,2075,"Reflected targets",WARM)
prose(rx,2130,775,
      "Reflected targets weaken transfer at 90° and 270°. The readouts use the learned states directly.",
      size=23.8,max_height=95)

# Footer keeps the current evidence distinct from the workshop abstract.
line(M, 2235, W-M, 2235, PARITY, 3.2)
text(M, 2263, "Forecast targets shape which spatial patterns a readout can reuse.", 34, "Strong",
     max_width=1400)
text(M, 2317, CONTACT, 21, colour=MUTED)
text(M+656, 2317, "Companion preprint, Figs. 2–5 and S9", 21, colour=MUTED)
poster.linkURL(f"mailto:{CONTACT}", (M,H-2346,M+606,H-2314), relative=0, thickness=0)
box(W-M-129, 2248, 129, 129, white, radius=10, edge=RULE)
qr_at(W-M-122, 2255, 115)
text(W-M-64.5, 2382, "Workshop abstract", 15, "Strong", MUTED, align="centre")

poster.showPage()
poster.save()
