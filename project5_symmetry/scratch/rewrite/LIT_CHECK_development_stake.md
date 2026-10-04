# Literature check: the development and natural-environment stake (S1 to S7), plus prior work a reviewer will raise (S8a to S8e)

Date: 2026-10-02. Method: verified-research skill, in-session fallback (a subagent cannot start `/deep-research`).
Plan: `LIT_CHECK_development_stake_plan.txt` (same folder).
Not redone: `BIOLOGY_LEDGER.md` and `LIT_CHECK_framing2.md`. Where this file uses a source that `LIT_CHECK_framing2.md` already verified (Jeffery 2023, Gornet & Thomson 2024, Yu et al. 2025, Abrate et al. 2026), it adds only new quotes from a new fetch.

Status labels:
- VERIFIED (full text): I read the quote in a fetched full text (Europe PMC or NCBI XML, bioRxiv HTML, arXiv PDF or HTML).
- VERIFIED (abstract): I read the quote in the abstract of the Europe PMC / PubMed record. Claims from these sources stay at abstract level.
- NOT VERIFIED: I could not fetch a primary text.

Tags: [SOURCED] = quote in this file. [INFERRED] = my reasoning from sourced facts; the inference is stated.

---

## 1. Verdict table

| Claim | Verdict | Best sources | Sentence the motivation paragraph can safely say |
|---|---|---|---|
| S1. Standard recordings use simple symmetric enclosures, and a polarising cue card breaks the symmetry | PARTLY SUPPORTED | Muller & Kubie 1987; Cheng, Overington & Jeffery 2024 (also Smith, Wood & Dudchenko 2021) | Place and head-direction cells are often recorded in a simple enclosure, such as a cylinder, with one cue card on the wall. The card sets the angular position of the place fields, and without it the fields rotate to unpredictable angles (Muller & Kubie 1987). A cue card at one end reduces a rectangular box from twofold to onefold rotational symmetry (Cheng et al. 2024). |
| S2. Enclosure geometry shapes place and grid fields | SUPPORTED | Krupic et al. 2015; O'Keefe & Burgess 1996 (also Barry et al. 2007; Muessig et al. 2024) | The shape of the enclosure shapes the code. Place fields follow the positions of the box walls (O'Keefe & Burgess 1996), and grid scale changes with the size and shape of a familiar box (Barry et al. 2007). Grids align to the walls of a square but not of a circle, and lose their hexagonal symmetry in a trapezoid (Krupic et al. 2015). |
| S3. Head-direction, place and grid cells mature in sequence; early experience matters | SUPPORTED for the sequence. PARTLY SUPPORTED for experience. | Langston et al. 2010; Wills et al. 2010 (also Tan, Wills & Cacucci 2017) | In rat pups, head-direction cells are adult-like when the pups first explore, place cells are present but mature gradually, and grid cells mature last (Langston et al. 2010; Wills et al. 2010). In Wills et al., experience in the test box had weaker effects than age, and the authors called for controlled-rearing studies. |
| S4. Rearing environment shapes spatial coding | SUPPORTED, with partial and reversible effects | Farooq & Dragoi 2024; Ulsaker-Janke et al. 2023 | Rearing changes the spatial code, but the effects found so far are partial and recover with experience. Rats raised in spheres map the two opposite ends of a linear track more alike than rats raised in cuboid cages (Farooq & Dragoi 2024). Rats raised in spheres need several days in a square box to express regular grids; rats raised in cubes do not (Ulsaker-Janke et al. 2023). |
| S5. Large or natural environments give codes that differ from small-box results | SUPPORTED for size. NOT FOUND for free-living rodents. | Eliav et al. 2021; Harland et al. 2021 (also Rich et al. 2014) | Place cells were traditionally studied in small environments (Eliav et al. 2021; Harland et al. 2021). In a 200 m tunnel, single bat place cells have multiple fields whose sizes differ up to 20-fold (Eliav et al. 2021). In an 18.6 m² arena, most rat CA1 place cells have multiple subfields of different sizes (Harland et al. 2021). |
| S6. Models in which the statistics of experience shape the learned code | SUPPORTED for locomotion and arena shape. NOT FOUND for symmetry as a variable. | Abrate et al. 2026; Cueva & Wei 2018 | In network models, the statistics of experience shape the learned code. Developmental locomotor statistics drive the sequential emergence of spatial tuning in a predictive RNN (Abrate et al. 2026). The arena's boundary shape changes the lattice of grid-like units in a path-integrating RNN (Cueva & Wei 2018). Neither study treats the symmetry of the environment as the variable. |
| S7. Lab maps may not generalise to natural environments because lab enclosures are simple or symmetric | PARTLY SUPPORTED | Jeffery 2023; Harland et al. 2021 | Jeffery (2023) notes that the hexagonal grid appears when animals forage over a symmetrical open arena, and argues that in a natural world that is "mostly asymmetric and full of barriers" grid cells probably do not produce a hexagonal array. I did not find a source that argues that lab-reared animals have different maps from wild animals because of enclosure symmetry. |

### Verdict rows S8a to S8e (prior work a reviewer will raise; added at the coordinator's request)

| Claim | What the source reports | Best sources | Sentence the paper can safely say |
|---|---|---|---|
| S8a. Two identical cue cards 180° apart: twofold fields, or one orientation? | VERIFIED: mostly one orientation. A minority of cells showed paired fields. | Sharp, Kubie & Muller 1990 | With two identical cue cards 180° apart in a cylinder, 13 of 18 place cells kept a single field of the same size and shape, and starting the rat by one card or the other could rotate that field by 180°. 3 of 18 cells showed paired fields 180° apart in at least some sessions (Sharp et al. 1990). |
| S8b. Reorientation by geometry: 180° and diagonal-corner errors | VERIFIED in rats, mice and CA1 maps. Hermer & Spelke 1994 verified at abstract level only; the diagonal-corner result is not in their abstract. | Cheng 1986; Keinath et al. 2017; Julian et al. 2015 | Disoriented rats and mice in a rectangular arena confuse the target corner with its 180° rotational equivalent, even with a polarising cue (Cheng 1986; Julian et al. 2015). After disorientation in a rectangle, CA1 place fields stayed in place or rotated 180° from trial to trial; 0° and 180° were the best-matching rotations more often than 90° or 270°, with no significant difference between them, and most simultaneously recorded cell pairs rotated together (Keinath et al. 2017). |
| S8c. Bidirectional head-direction cells in dysgranular retrosplenial cortex | VERIFIED | Jacob et al. 2017 | In two compartments with 180°-opposed layouts, 96 of 1090 retrosplenial cells were classic head-direction cells that kept one direction across compartments. 116 were bidirectional: 46 reversed direction between compartments, and 70 fired in both directions within each compartment (Jacob et al. 2017). |
| S8d. Two identical, identically oriented boxes | VERIFIED: partial repetition, variable across rats | Skaggs & McNaughton 1998 | In two nearly identical, identically oriented boxes, a higher-than-chance fraction of CA1 cells had similar fields in both boxes, and other cells had completely different fields. The level of correlation differed across rats and, for three of the four rats, across sessions (Skaggs & McNaughton 1998). |
| S8e. Calibration: maps on first exposure, and maps that change with experience | VERIFIED for both. Hill 1978 NOT VERIFIED. | Frank et al. 2004; Carpenter et al. 2015 (also Wilson & McNaughton 1993; Lever et al. 2002; Langston et al. 2010; Wills et al. 2010) | A previously silent cell can develop a place field within a single pass through a new place, and the authors infer that a stable representation needs about 5 to 6 minutes of experience (Frank et al. 2004). Maps also change over days: grid patterns that first repeat across two identical compartments become one global pattern (Carpenter et al. 2015), and place maps of two differently shaped boxes diverge gradually (Lever et al. 2002). |

How S8 bears on the paper [INFERRED; this is my reading, not a claim in any source].
- Sharp et al. 1990 and Keinath et al. 2017 both show intact animals in a twofold-symmetric setting whose place fields mostly take one of the two symmetry-related positions rather than firing at both (13 of 18 cells in Sharp et al.; per-cell best-match rotations in Keinath et al.). Neither result is all-or-none: Sharp et al. report 3 of 18 cells with paired fields, and Keinath et al. report coherent rotation for 77 of 115 cell pairs. This matches the ledger's prediction "Intact + two cues predicts anchoring, not folding" (`BIOLOGY_LEDGER.md`, section 3). A reviewer will cite them as "animals do not fold". The answer the paper needs: in both experiments the animal's own head-direction and path-integration signals are intact, so self-motion can break the 180° symmetry within a session. The fold requires a compass that is invariant under the group. The paper must state this distinction explicitly.
- Sharp et al. 1990 is the closer threat. It is a cylinder with two identical cards, the paper's own C2 setting with an intact compass, and 3 of 18 cells did show paired fields. Report the 13 of 18 as the main result and the 3 of 18 as a minority. Do not call the 3 cells a fold in a real animal.
- Skaggs & McNaughton 1998 removed the directional cue on purpose: the boxes were "identically oriented" so that "the sense of direction could not be used to distinguish the regions". This is a translation that a head-direction signal cannot break, and the result was partial repetition that varied across rats, not complete repetition.
- Carpenter et al. 2015 and Lever et al. 2002 show that maps change with experience over days. A paper that says "the map is learned from experience" must not imply that a map formed on first exposure is final, nor that maps need long experience to appear (Frank et al. 2004; Langston et al. 2010).

Two drawbacks for the motivation paragraph.

- The rearing evidence does not show a permanent change. In both rearing studies, a few days of experience removed most of the difference (Ulsaker-Janke et al. 2023; Farooq & Dragoi 2024). This blocks a sentence of the form "maps in lab-reared animals differ from maps in natural animals".
- Some evidence runs against a strong rearing effect. Early-blind rats have place cells "very similar to those recorded from sighted rats" (Save et al. 1998). Laboratory-born bats show the same multiscale code as wild-born bats (Eliav et al. 2021). Sphere rearing did not impair head-direction tuning (Ulsaker-Janke et al. 2023). A calibrated paragraph must say the question is open, not answered.

One link to this paper's result [INFERRED]. Farooq & Dragoi 2024 measured place-map symmetry directly: sphere-reared rats had "a greater proportion of symmetric rate maps" across the two halves of a linear track. That is a rearing-dependent change in how far the map treats mirror-image positions as one place. It is the closest biological precedent I found for "rearing experience changes which positions the map identifies". They did not frame it in terms of a symmetry group or a head-direction signal, and they report that directional coding developed normally.

---

## 2. Sources, one section each

### S1. Standard enclosures and the cue card

#### 2.1 Muller & Kubie 1987, "The effects of changes in the environment on the spatial firing of hippocampal complex-spike cells", J Neurosci 7(7):1951-1968
Link: https://europepmc.org/article/MED/3612226 (abstract). Publisher: https://doi.org/10.1523/JNEUROSCI.07-07-01951.1987
Quotes (abstract):
- "The standard apparatus used was a cylinder, 76 cm in diameter, with walls 51 cm high. The interior was uniformly gray except for a white cue card that ran the full height of the wall and occupied 100 degrees of arc."
- "Rotating the cue card produced equal rotations of the firing fields of single cells."
- "Removing the cue card altogether also left the size, shape, and radial positions of firing fields unchanged, but caused fields to rotate to unpredictable angular positions."
- "By contrast, when the apparatus floor plan was changed from circular to rectangular, the firing pattern of a cell in an apparatus of one shape could not be predicted from a knowledge of the firing pattern in the other shape."
What it shows: in a rotationally symmetric cylinder, the single cue card sets the angular position of the place fields. Without the card, the angular position is arbitrary. "Standard" here describes their own apparatus, not the field.
Status: VERIFIED (abstract). The full-text PDF was blocked (jneurosci.org and Europe PMC render both returned HTML), and PMC does not allow XML download for this article.

#### 2.2 Smith, Wood & Dudchenko 2021, "The stimulus control of local enclosures and barriers over head direction and place cell spatial firing", Brain and Behavior 11(5):e02070
Link: https://europepmc.org/article/PMC/PMC8119864 (fetched as Europe PMC fullTextXML; Introduction).
Quotes:
- "The traditional way in which a link between the spatial tuning of these cells and the external environment has been demonstrated is via the cue‐rotation manipulation. In this, spatially tuned cells are recorded in a cylindrical environment with a polarizing cue—such as a cue card—affixed to a portion of the environment wall (Muller & Kubie, 1987)."
- "They recorded from place cells in a standard, cylindrical environment with a cue card and with a transparent plexiglass barrier." (on Rivard et al. 2004).
What it shows: the cylinder plus one polarising cue card is described as the traditional test of landmark control.
Status: VERIFIED (full text).

#### 2.3 Cheng, Overington & Jeffery 2024, "A configural context signal simultaneously but separably drives positioning and orientation of hippocampal place fields", Hippocampus 34(2):73-87
Link: https://europepmc.org/article/PMC/PMC10952416 (fetched as Europe PMC fullTextXML; Abstract, Introduction, Fig. 1 legend).
Quotes:
- "An unmarked rectangular box has a twofold rotational symmetry (it could be rotated 180° and look the same) but when a cue card is added at one end the symmetry becomes onefold (360° of rotation is required to achieve the same end result)." (Introduction)
- "We have been exploring this issue using environments possessing an inherent symmetry, broken only by sensory cues of interest." (Introduction)
- "The local symmetry of each sub‐compartment is broken by the asymmetrically placed visual cues (cue card, plus the doorway)." (Fig. 1 legend)
- "Despite the structural and visual rotational symmetry of the boxes, no place cells rotated their place fields." (Abstract)
What it shows: states in symmetry language that a cue card breaks the rotational symmetry of a box. The last quote is a 2-box result (two compartments, opposed layouts, distinct odours) and bears on this paper's own results, not only on S1.
Status: VERIFIED (full text). Not covered by the two earlier ledgers.

#### 2.4 Krupic et al. 2015 (S1 use)
See 2.6. Quote: "In geometrically symmetrical enclosures such as circles, distal cues control the orientation of grid-patterns which follow cue rotation".
Attribution: this sentence is background that Krupic et al. cite to their reference 1 (Hafting et al. 2005). Cite it as "Krupic et al. 2015, citing Hafting et al. 2005", not as a Krupic result. Hafting et al. 2005 was not fetched in this check.

What I did not find for S1: a census or review sentence that says standard recordings use square boxes, cylinders and linear tracks. The closest are "small environments" statements (Eliav et al. 2021; Harland et al. 2021, Section S5) and Jeffery 2023 on the "symmetrical, open arena" (Section S7).

### S2. Enclosure geometry shapes fields

#### 2.5 O'Keefe & Burgess 1996, "Geometric determinants of the place fields of hippocampal neurons", Nature 381(6581):425-428
Link: https://europepmc.org/article/MED/8632799 (abstract). Publisher: https://doi.org/10.1038/381425a0
Quotes (abstract):
- "This was done by recording from the same cell in four rectangular boxes that differed solely in the length of one or both sides."
- "Most of our results are explained by a model in which the place field is formed by the summation of gaussian tuning curves, each oriented perpendicular to a box wall and peaked at a fixed distance from it."
What it shows: place-field location and shape follow the walls when the box is resized. The word "stretch" is not in the abstract; do not attribute it to this source without the full text.
Status: VERIFIED (abstract).

#### 2.6 Krupic, Bauza, Burton, Barry & O'Keefe 2015, "Grid cell symmetry is shaped by environmental geometry", Nature 518(7538):232-235
Link: https://europepmc.org/article/PMC/PMC4576734 (author manuscript, fetched via NCBI efetch; abstract and main text). Publisher: https://doi.org/10.1038/nature14153
Quotes:
- "We found that grid patterns orient to the walls of polarized enclosures such as squares, but not circles. Furthermore, the hexagonal grid symmetry is permanently broken in highly polarized environments such as trapezoids, the pattern being more elliptical and less homogeneous." (abstract, Europe PMC record)
- "In geometrically symmetrical enclosures such as circles, distal cues control the orientation of grid-patterns which follow cue rotation. In contrast we found that in geometrically polarised enclosures, such as squares, greater control is exercised by the arena." (main text)
- "Importantly, no changes were observed for 90° rotations for which geometry remains unchanged but local cues such as smells and textures move" (main text)
- "In unpolarised circular environments grid-orientations were less clustered than in the square (Fig. 1f; p=0.025, t=2.4, df=21; two-sample t-test)." (main text)
What it shows: grid orientation follows the walls of a square; in a circle, orientations are less clustered. A 90° rotation of the square, which leaves its geometry unchanged, does not move the grid. The trapezoid breaks the hexagonal symmetry permanently. The statement that distal cues control grid orientation in circles is background cited to Hafting et al. 2005 (see 2.4); Krupic's own circle result is the weaker clustering.
Status: VERIFIED (full text, author manuscript).

#### 2.7 Barry, Hayman, Burgess & Jeffery 2007, "Experience-dependent rescaling of entorhinal grids", Nat Neurosci 10(6):682-684
Link: https://europepmc.org/article/MED/17486102 (abstract). Publisher: https://doi.org/10.1038/nn1905
Quote (abstract): "We report a strong experience-dependent environmental influence: the spatial scales of the grids (which are aligned and have fixed relative sizes within each animal) vary parametrically with changes to a familiar environment's size and shape."
What it shows: grid scale changes when a familiar box changes size or shape.
Status: VERIFIED (abstract).

#### 2.8 Muessig et al. 2024, "Environment geometry alters subiculum boundary vector cell receptive fields in adulthood and early development", Nat Commun 15(1):982
Link: https://europepmc.org/article/MED/38302455 (abstract). Publisher: https://doi.org/10.1038/s41467-024-45098-1
Quotes (abstract):
- "BVC directional tunings align with environment walls in squares, but are uniformly distributed in circles, demonstrating that environmental geometry alters BVC receptive fields."
- "However, Subiculum and Entorhinal BVC receptive fields are altered by boundary geometry as early as tested, suggesting this is an inherent feature of the hippocampal representation of space."
What it shows: boundary vector cells take their directions from the walls of a square; in a circle they have no preferred directions. The geometry effect is present in development. This is the development-and-geometry study by the Wills and Cacucci group; I found no separate Tan et al. paper on boundary coding in development.
Status: VERIFIED (abstract).

### S3. Development

#### 2.9 Langston et al. 2010, "Development of the spatial representation system in the rat", Science 328(5985):1576-1580
Link: https://europepmc.org/article/MED/20558721 (abstract). Publisher: https://doi.org/10.1126/science.1188210
Quotes (abstract):
- "We report that a rudimentary map of space is already present when 2 1/2-week-old rat pups explore an open environment outside the nest for the first time."
- "Head-direction cells in the pre- and parasubiculum have adultlike properties from the beginning. Place and grid cells are also present but evolve more gradually. Grid cells show the slowest development."
- "The presence of adultlike directional signals at the onset of navigation raises the possibility that such signals are instrumental in setting up networks for place and grid representation."
What it shows: the maturation order is head direction, then place, then grid.
Author list check: the fifth author is Bjerknes, Tale L. (Europe PMC record and Crossref both). See Section 5 for a defect in the manuscript's bib.
Status: VERIFIED (abstract).

#### 2.10 Wills, Cacucci, Burgess & O'Keefe 2010, "Development of the hippocampal cognitive map in preweanling rats", Science 328(5985):1573-1576
Link: https://europepmc.org/article/PMC/PMC3543985 (author manuscript, fetched via NCBI efetch; main text). Publisher: https://doi.org/10.1126/science.1188224
Quotes:
- "Directional, locational, and rhythmic organization of firing are present during initial exploration, including adultlike directional firing. The stability and precision of place cell firing continue to develop throughout juvenility. Stable grid cell firing appears later but matures rapidly to adult levels." (abstract, Europe PMC record)
- "the earliest examples of stable adult-like firing found in directional (P16), place (P16-17) and grid cells (P20-21)" (main text)
- "Effects of experience on place cell stability at P18-19, and grid cell firing stability at P22-30 were seen but these were weaker than the corresponding increases with age." (main text)
- "Controlled rearing studies will be required to further disentangle the dependencies of these different spatial representations on each other and on experiential and innate processes." (main text)
What it shows: the same order as Langston et al. Experience in the test box had effects, but they were weaker than age effects. The authors name controlled rearing as the missing experiment.
Status: VERIFIED (full text, author manuscript).

#### 2.11 Tan, Wills & Cacucci 2017, "The development of spatial and memory circuits in the rat", WIREs Cogn Sci 8(3):e1424 (review)
Link: https://europepmc.org/article/MED/27943643 (abstract). Publisher: https://doi.org/10.1002/wcs.1424
Quotes (abstract):
- "head direction cells emerge earliest (postnatal day 12, P12), before the eyes of the rats are even open, followed by place cells and boundary responsive cells; grid cells emerge last, around the age of weaning (P21)."
- "We conclude by highlighting an urgent need for new theoretical models that can account for the sequential emergence of spatial cells, as well as the lack of primacy of vision in the early organization of the head direction network."
What it shows: a review statement of the order, and a call for models of it.
Status: VERIFIED (abstract).

#### 2.12 Tan, Bassett, O'Keefe, Cacucci & Wills 2015, "The development of the head direction system before eye opening in the rat", Curr Biol 25(4):479-483
Link: https://europepmc.org/article/MED/25660541 (abstract). Publisher: https://doi.org/10.1016/j.cub.2014.12.030
Quotes (abstract):
- "We find that HD cells can be recorded at the earliest age sampled (P12), several days before eye opening. However, this early HD signal displays low directional information content and lacks stability both within and across trials."
- "Cue-rotation experiments show that a prominent visual landmark is able to control HD responses within 24 hr of eye opening."
Status: VERIFIED (abstract).

#### 2.13 Bjerknes, Langston, Kruge, Moser & Moser 2015, "Coherence among head direction cells before eye opening in rat pups", Curr Biol 25(1):103-108
Link: https://europepmc.org/article/MED/25466682 (abstract). Publisher: https://doi.org/10.1016/j.cub.2014.11.009
Quote (abstract): "The data point to a hardwired attractor network for representation of head direction in which directional tuning develops before vision and visual input serves primarily to anchor firing direction to the external world."
Status: VERIFIED (abstract).

#### 2.14 Bjerknes, Dagslott, Moser & Moser 2018, "Path integration in place cells of developing rats", PNAS 115(7):E1637-E1646
Link: https://europepmc.org/article/MED/29382754 (abstract). Publisher: https://doi.org/10.1073/pnas.1719054115
Quotes (abstract):
- "When recordings were made in complete darkness, place cells maintained fields at a fixed distance from the start wall regardless of the age of the animal."
- "The results suggest that preweaning rats are able to calculate distances based on information from self-motion before the grid-cell system has matured to its full extent."
Status: VERIFIED (abstract).

#### 2.15 Bjerknes, Moser & Moser 2014, "Representation of geometric borders in the developing rat", Neuron 82(1):71-78
Link: https://europepmc.org/article/MED/24613417 (abstract). Publisher: https://doi.org/10.1016/j.neuron.2014.02.014
Quote (abstract): "Recording in MEC of juvenile rats, we show that, unlike grid cells, border cells express adult-like firing fields from the first days of exposure to an open environment, at postnatal days 16-18."
Status: VERIFIED (abstract).

#### 2.16 Muessig, Hauser, Wills & Cacucci 2015, "A developmental switch in place cell accuracy coincides with grid cell maturation", Neuron 86(5):1167-1173
Link: https://europepmc.org/article/MED/26050036 (abstract). Publisher: https://doi.org/10.1016/j.neuron.2015.05.011
Quote (abstract): "We find that before weaning, the place cell representation of space is denser, more stable, and more accurate close to environmental boundaries."
Status: VERIFIED (abstract).

### S4. Rearing environment

#### 2.17 Farooq & Dragoi 2024, "Experience of Euclidean geometry sculpts the development and dynamics of rodent hippocampal sequential cell assemblies", Nat Commun 15(1):8417
Link: https://europepmc.org/article/PMC/PMC11438871 (fetched as Europe PMC fullTextXML; Abstract, Results, Discussion, Methods). Publisher: https://doi.org/10.1038/s41467-024-52758-9
Quotes:
- "We deprived male rats of experience with crucial features of Euclidean geometry by rearing them inside spheres, and compared activity of large hippocampal neuronal ensembles during navigation and sleep with that of cuboid cage-reared controls." (Abstract)
- "However, sphere-rearing led to diminished individual place cell tuning, more similar neuronal mapping of different track ends/corners, and impaired pattern separation and plasticity of multiple linear tracks, coupled with reduced preconfigured sleep network repertoires. Subsequent experience with multiple linear environments over four days largely reversed these effects." (Abstract)
- "In sphere-reared rats, locations near the opposite track-ends recruited similar place cell ensembles at P24 compared with cuboid-reared rats (Fig. 3b). This was not due to deficits in directional coding, which developed normally (Supplementary Fig. 1h)" (Results)
- "sphere-reared rats had a greater proportion of symmetric rate maps than the cuboid-reared rats" (Methods, symmetry index)
- "Ensemble representation of opposite track-ends was more distinct in the sphere-reared rats on Day3 than Day1 and became similar with that of cuboid-reared rats during Day4Runs" (Results)
- "However, owing to the geometry of the spatial environment in which they were raised (i.e., a cuboid-shaped home cage), these rats were inherently exposed to linear boundaries, vertical borders, planar floors, and right-angled corners, which are crucial features of Euclidean space." (Introduction)
What it shows: the geometry of the home cage during development changes the place code. Sphere-reared rats map the two opposite ends of a linear track more alike. The effect is not explained by a directional-coding deficit, and it recovers over four days of track experience. The Introduction also makes the point that a standard cuboid home cage is itself a geometric experience.
Status: VERIFIED (full text).

#### 2.18 Ulsaker-Janke, Waaga, Waaga, Moser & Moser 2023, "Grid cells in rats deprived of geometric experience during development", PNAS 120(41):e2310820120
Link: https://europepmc.org/article/PMC/PMC10576132 (fetched as Europe PMC fullTextXML; Significance, Abstract, Results, Discussion). Publisher: https://doi.org/10.1073/pnas.2310820120
Quotes:
- "We here show that grid-like firing patterns continue to appear during exploration of open square environments in rats that are raised for the first months of their life in opaque spherical environments, in the absence of stable reference boundaries to guide spatial orientation. While strictly periodic firing fields were initially absent in these animals, clear grid patterns developed after only a few trials of training." (Abstract)
- "In rats that were tested in the same open environment but raised for the first months of life in opaque cubes, with sharp vertical boundaries, grid-like firing was from the beginning indistinguishable from that of nondeprived control animals growing up in large enriched cages." (Abstract)
- "The impairment of grid symmetry was related specifically to the absence of stable straight vertical boundaries in the rearing environment." (Discussion)
- "Rearing animals in the spherical environment did not impair head-direction tuning in the MEC." (Fig. 4 title)
- "Confinement to the spherical environment did not cause a reduction in grid cell numbers in the adult sphere group" (Results)
What it shows: geometric experience during development speeds the expression of regular grids in a new square box. The deficit is specific to young animals, it does not touch head-direction tuning, and it recovers after about a week of training.
Status: VERIFIED (full text).

#### 2.19 Save, Cressant, Thinus-Blanc & Poucet 1998, "Spatial firing of hippocampal place cells in blind rats", J Neurosci 18(5):1818-1826
Link: https://europepmc.org/article/MED/9465006 (abstract). Publisher: https://doi.org/10.1523/JNEUROSCI.18-05-01818.1998
Quote (abstract): "We studied place cell activity in early blind rats and found that these rats had place cells very similar to those recorded from sighted rats. This result suggests that early vision is not necessary for normal firing of hippocampal place cells."
What it shows: a negative rearing result. Early loss of vision did not change place cells in this study.
Status: VERIFIED (abstract).

#### 2.20 Eliav et al. 2021 (S4 use)
See 2.21. Quote: "This multiscale coding was observed from the first day of exposure to the environment, and also in laboratory-born bats that never experienced large environments." This is a negative rearing result for the multiscale property.

What I did not find for S4: a study of animals reared in darkness with recordings of place, grid or head-direction cells. The pre-eye-opening studies (Tan et al. 2015; Bjerknes et al. 2015) record before vision, but they are not rearing manipulations.

### S5. Large and natural environments

#### 2.21 Eliav et al. 2021, "Multiscale representation of very large environments in the hippocampus of flying bats", Science 372(6545):eabg4020
Link: https://europepmc.org/article/MED/34045327 (abstract). Publisher: https://doi.org/10.1126/science.abg4020
Quotes (abstract):
- "Place cells were traditionally studied in small environments, and nothing is known about large ethologically relevant spatial scales."
- "We wirelessly recorded from hippocampal dorsal CA1 neurons of wild-born bats flying in a long tunnel (200 meters). The size of place fields ranged from 0.6 to 32 meters. Individual place cells exhibited multiple fields and a multiscale representation: Place fields of the same neuron differed up to 20-fold in size."
- "This multiscale coding was observed from the first day of exposure to the environment, and also in laboratory-born bats that never experienced large environments."
- "Together, by increasing the spatial scale, we discovered a neural code that is radically different from classical place codes."
What it shows: a large environment reveals a code that differs from the classical small-box code. The same code appears in laboratory-born bats, so this property did not depend on large-scale rearing experience.
Status: VERIFIED (abstract). The Science full text was not fetched.

#### 2.22 Harland, Contreras, Souder & Fellous 2021, "Dorsal CA1 hippocampal place cells form a multi-scale representation of megaspace", Curr Biol 31(10):2178-2190.e6
Link: https://europepmc.org/article/MED/33770492 (abstract). Publisher: https://doi.org/10.1016/j.cub.2021.03.003
Quotes (abstract):
- "In rodents, these neurons have been almost exclusively studied in small environments (<4 m²)."
- "It remains unclear how place cells encode a very large open 2D environment that is commensurate with the natural environments experienced by rodents and other mammals."
- "Here, we show that in a "megaspace" (18.6 m²), the majority of dorsal CA1 place cells exhibited multiple place subfields of different sizes, akin to those observed along the septo-temporal axis."
Status: VERIFIED (abstract).

#### 2.23 Rich, Liaw & Lee 2014, "Large environments reveal the statistical structure governing hippocampal representations", Science 345(6198):814-817
Link: https://europepmc.org/article/MED/25124440 (abstract). Publisher: https://doi.org/10.1126/science.1255635
Quotes (abstract):
- "We investigated the large-scale structure of place field activity by recording hippocampal neurons in rats exploring a previously unencountered 48-meter-long track."
- "Individual neurons had their own characteristic propensity for forming fields randomly along the track, with some cells expressing many fields and many exhibiting few or none."
What it shows: on a 48 m track, cells differ in their propensity to form fields. The abstract does not compare directly with small-box results; do not cite it for "differs from small boxes" beyond what the quote says.
Status: VERIFIED (abstract).

#### 2.24 Gutiérrez-Guzmán, Hernández-Pérez & Dannenberg 2026, "Grid maps are disrupted after large-scale arena expansion and recover with experience", Nat Commun 17(1):7035
Link: https://europepmc.org/article/MED/42103711 (abstract). Publisher: https://doi.org/10.1038/s41467-026-72620-4
Quote (abstract): "Using single-unit recordings in freely behaving male mice, we show that grid maps are substantially disrupted after large-scale but not medium-scale expansion of the recording arena." and "Importantly, grid patterns recover gradually over multiple days of experience in the large-scale expanded arena."
Status: VERIFIED (abstract). Optional citation.

What I did not find for S5: hippocampal or entorhinal recordings from free-living or wild-caught rodents in natural habitat. Eliav et al. 2021 recorded wild-born bats in a constructed tunnel.

### S6. Models of development and experience statistics

#### 2.25 Abrate, Muessig, Bassett, Tan, Cacucci, Wills & Barry 2026, "From movement to cognitive maps: recurrent neural networks reveal how locomotor development shapes hippocampal spatial coding", bioRxiv 10.64898/2025.12.30.696864 v2 (posted 17 February 2026)
Link: https://www.biorxiv.org/content/10.64898/2025.12.30.696864v2.full (fetched with curl; Abstract, Methods, Discussion).
Quotes:
- "Here, we combine computational analysis of postnatal locomotor development with a recurrent neural network (RNN) model of hippocampal function to demonstrate how changes in movement statistics – and the resulting sensory experiences – shape the formation of spatial tuning." (Abstract)
- "Critically, we demonstrate that replicating the specific statistics of developmental locomotion – rather than merely accelerating sensory change – is essential for the emergence of an allocentric spatial representation." (Abstract)
- "The virtual box featured brick-like textures on the walls, a rhomboid-patterned floor, and distinct visual landmarks attached to three of the walls." (Appendix C.4)
- "Examining how locomotor development interacts with environmental or sensory manipulations would extend our framework to test computational predictions against recent empirical works documenting the effect of rearing environment on spatial representation emergence in the developing hippocampus ( Ulsaker-Janke et al., 2023 ; Farooq & Dragoi, 2024 )." (Discussion)
What it shows: locomotor statistics, not environment structure, are the variable. Training uses one square virtual arena with landmarks on three walls, so that arena has no rotational symmetry [INFERRED from the quote]. The authors name environment manipulation and rearing as future work. They do not vary environment symmetry.
Status: VERIFIED (full text). `LIT_CHECK_framing2.md` had read the abstract only.

#### 2.26 Cueva & Wei 2018, "Emergence of grid-like representations by training recurrent neural networks to perform spatial localization", ICLR 2018, arXiv:1803.07770
Link: https://arxiv.org/pdf/1803.07770v1 (Section 3, grid-like responses).
Quotes:
- "Furthermore, the structure of the response lattice depends on the shape of the boundary. In particular, training the network to perform self-localization in a square environment tends to give rectangular grids. In hexagonal and triangular environments, the grids are closer to triangular."
- "However, the rats in these experiments presumable had spatial experience in other environments with various boundary shapes. Experimentally, it would be interesting to see if grid cells would lie on a square lattice instead if the rats are raised in a single square environment - a situation we are simulating here."
What it shows: in a path-integrating RNN, the arena shape sets the lattice of grid-like units. The authors read a network trained in one arena as an animal raised in one arena. They vary boundary shape (square, triangle, hexagon), which changes the arena's symmetry group, but they do not frame the result in terms of symmetry [INFERRED].
Status: VERIFIED (full text, arXiv v1).

#### 2.27 Yu et al. 2025, "Self-motion as a structural prior for coherent and robust formation of cognitive maps", arXiv:2512.20044
Link: https://arxiv.org/html/2512.20044 (Abstract; Section 4.4.1).
Quotes:
- "Across highly aliased, dynamically changing and naturalistic environments, this structural prior consistently stabilizes map formation, improving local topological fidelity, global positional accuracy and next-step prediction under sensory ambiguity." (Abstract)
- "It contains two visually identical rooms that partially overlap, with two doors in the overlapping region leading to different rooms." (Section 4.4.1)
What it shows: self-motion input stabilises a predictive map under visual aliasing. The aliased environment has two identical rooms, but the paper does not vary a symmetry group or relate the result to which motion signals are invariant.
Status: VERIFIED (full text).

#### 2.28 Gornet & Thomson 2024, "Automated construction of cognitive maps with visual predictive coding", Nat Mach Intell 6:820-833
Link: https://www.nature.com/articles/s42256-024-00863-1 (abstract fetched now; body verified in `LIT_CHECK_framing2.md` §2.27).
Quote (abstract): "While learning a next-image prediction task, the agent automatically constructs an internal representation of the environment that quantitatively reflects spatial distances."
What it shows: next-image prediction builds a spatial map. Environment symmetry is not a variable; the circular corridor with identical rooms is a non-symmetric aliasing case (see the framing2 ledger).
Status: VERIFIED (abstract now; body earlier).

#### 2.29 Bennett et al. 2026, "Subicular spatial codes arise from predictive mapping", Nat Commun 17(1):10373
Link: https://europepmc.org/article/MED/42816472 (abstract). Publisher: https://doi.org/10.1038/s41467-026-76686-y
Quote (abstract): "Here, we demonstrate that incorporating rodent behavioural biases into the successor representation successfully reproduces the heterogeneous activity patterns of subicular neurons."
What it shows: the statistics of behaviour shape a predictive spatial code. Abstract level only.
Status: VERIFIED (abstract). Optional citation.

What I did not find for S6: a model that varies the symmetry of the environment, or of the movement signal, as the experimental variable during learning.

### S7. Ecological validity of symmetric lab enclosures

#### 2.30 Jeffery 2023, "Symmetries and asymmetries in the neural encoding of 3D space", Phil Trans R Soc B 378(1869):20210452
Link: https://europepmc.org/article/PMC/PMC9745873 (fetched as Europe PMC fullTextXML; Section 3, "Discussion: implications of firing symmetries for spatial coding").
Quote: "The characteristic hexagonal pattern appears when animals forage uniformly over the surface of a symmetrical, open arena, but we have seen that the pattern readily distorts if the arena is not symmetric [48] or if the trajectory of the animal is interrupted [35,51]. When we consider that the natural world is mostly asymmetric and full of barriers, it seems likely that a normal ‘day in the life of a grid cell’ does not entail producing a hexagonal close-packed array of firing fields."
What it shows: an explicit argument that a code property measured in symmetric lab arenas (the hexagonal grid) may not describe the code in the asymmetric natural world. It is about grid regularity in adults, not about rearing or development. Reference [48] is Krupic et al. 2015.
Status: VERIFIED (full text). The source is in `LIT_CHECK_framing2.md`; this quote is new.

#### 2.31 Harland et al. 2021 (S7 use)
See 2.22. The abstract contrasts "small environments (<4 m²)" with "the natural environments experienced by rodents". This is a size argument, not a symmetry argument.

#### 2.32 Miller et al. 2022, "Natural behavior is the language of the brain", Curr Biol 32(10):R482-R493
Link: https://europepmc.org/article/PMC/PMC10082559 (author manuscript, fetched via NCBI efetch; section "Challenge 2").
Quote: "Importantly, this does not just simply mean acquiring larger quantities of data, but matching experimental design to the distributions that are naturally relevant: for example, sensory stimuli that represent the range an animal experiences in the real world, behavioral tasks that allow the broad repertoire of actions an animal can take, and recordings that capture the full diversity of neural cell types, response properties, and dynamics that underlie each of these."
What it shows: a general case for matching experiments to natural distributions. It does not discuss enclosure symmetry or spatial cells specifically.
Status: VERIFIED (full text). Use only for a general framing sentence, if at all.

What I did not find for S7: a source that argues that maps in lab-reared animals differ from maps in animals living in natural environments because the lab enclosure is symmetric. The two rearing studies (2.17, 2.18) are the nearest empirical evidence, and both report recovery with experience.

### S8a. Two identical cue cards

#### 2.33 Sharp, Kubie & Muller 1990, "Firing properties of hippocampal neurons in a visually symmetrical environment: contributions of multiple sensory cues and mnemonic processes", J Neurosci 10(9):3093-3105
Link: https://europepmc.org/article/MED/2398374 (abstract). Publisher: https://doi.org/10.1523/JNEUROSCI.10-09-03093.1990
Quotes (abstract):
- "Rats were trained to chase food pellets in a cylinder with homogeneous gray walls and 1 white cue card. After a cell's field was recorded in this "standard" condition, probe sessions were conducted in which a second card was placed 180 degrees away from the first."
- "If place cells are strongly controlled by these immediately available views, firing in the 2-card configuration should be diametrically symmetrical."
- "Thirteen of 18 cells had a single, asymmetric firing pattern after the second card was introduced; the field was the same size and shape as in the 1-card configuration and in the same spatial relation to 1 of the 2 cards."
- "The field position during 2-card sessions could be rotated 180 degrees by starting the rat by one card or the other."
- "The remaining 5 cells showed complex changes over repeated 2-card sessions, and 3 of these showed paired fields, 180 degrees apart for at least some of the sessions. In one case, the second field disappeared with repeated exposures to 2 cards; in another, the second field persisted when only 1 card was used."
- "We conclude that place cells are influenced both by the immediate sensory configuration and by internal neural states related to earlier experience in the environment."
What it shows: most cells (13 of 18) kept one field. Starting the rat by one card or the other could rotate that field by 180°. In further probes the cells kept their relation "to as many cues as possible", and the entry location was one of those cues; "the start position decides" is stronger than the source. A minority (3 of 18) had paired fields 180° apart "for at least some of the sessions"; the other 2 of the 5 non-standard cells changed in other ways. The rats were trained first in the 1-card cylinder, so the 2-card sessions were probes of an existing map.
Status: VERIFIED (abstract). The PMC copy (PMC6570250) is a scanned PDF, and the publisher does not allow XML download.

### S8b. Reorientation by geometry

#### 2.34 Cheng 1986, "A purely geometric module in the rat's spatial representation", Cognition 23(2):149-178
Link: https://researchers.mq.edu.au/en/publications/a-purely-geometric-module-in-the-rats-spatial-representation/ (abstract on the author's institutional research portal). Publisher: https://doi.org/10.1016/0010-0277(86)90041-7 (ScienceDirect returned HTTP 403 and a Cloudflare error; PubMed has no abstract for this record, PMID 3742991).
Quotes (abstract):
- "When given a target place to seek, they made a systematic error both in a working memory paradigm and in a reference memory paradigm: they sometimes searched at the point located at 180° rotation from the target through the centre. In a working memory paradigm, these rotational errors were almost as numerous as correct searches."
- "The target and its rotational equivalent have the same geometric relations to the arrangement of surfaces as surfaces, or the shape of the environment, but differ in their relations to non-geometric properties such as the brightness or texture of a surface."
What it shows: rats in a rectangular arena confuse the target with its 180° rotational equivalent, even when corner features distinguish them.
Status: VERIFIED (abstract, institutional repository; not the publisher page).

#### 2.35 Hermer & Spelke 1994, "A geometric process for spatial reorientation in young children", Nature 370:57-59
Link: https://www.nature.com/articles/370057a0 (abstract on the publisher page).
Quote (abstract): "Here we show that adults use both geometric and non-geometric information to reorient themselves, whereas young children, like mature rats, use only geometric information."
What it shows: children, like rats, reorient by geometry alone. The diagonal-corner (rotational) error rates are not in the abstract. I did not read them. Do not cite a specific error rate to this source.
Status: VERIFIED (abstract only).

#### 2.36 Julian, Keinath, Muzzio & Epstein 2015, "Place recognition and heading retrieval are mediated by dissociable cognitive systems in mice", PNAS 112(20):6503-6508
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC4443371/ (PMC HTML fetched with curl; Results, Discussion). Publisher: https://doi.org/10.1073/pnas.1424194112
Quotes:
- "Moreover, they failed to use the orienting feature to distinguish the correct corner (C) from the geometrically equivalent corner that was diagonally opposite (R), thus showing the same insensitivity to nongeometric cues when determining facing direction often found in other species [Cohen’s d = 0.39, t (15) = 1.57, P = 0.14]." (single-chamber experiment)
- "In neither context did animals search more at the correct location than the diagonally opposite corner [both Cohen’s d < 0.14, t (15) < 0.57, P > 0.58]." (Experiment 1)
- "Critically, the same cue that was used for place recognition was ignored for heading retrieval, although it was highly informative in both cases." (Discussion)
What it shows: mice used a wall feature to tell two identical rectangular chambers apart, but did not use the same feature to tell the correct corner from the diagonally opposite one. The equal-search result is a failure to reject equality (P = 0.14; P > 0.58), supported by a Bayes factor in the paper; it is not a measurement of exact equality.
Status: VERIFIED (full text).

#### 2.37 Keinath, Julian, Epstein & Muzzio 2017, "Environmental geometry aligns the hippocampal map during spatial reorientation", Curr Biol 27(3):309-317
Link: https://europepmc.org/article/PMC/PMC5296211 (author manuscript, fetched via NCBI efetch; Results, Discussion). Publisher: https://doi.org/10.1016/j.cub.2016.11.046
Quotes:
- "As illustrated by these rate maps, the place field of each cell either remained at the same location or rotated 180° to the geometrically-equivalent location from trial to trial, in clear contrast to the stability observed in oriented control mice (Figure S1B)." (rectangle)
- "Rather, geometrically consistent rotations by 0° or 180° yielded the best match more often than geometrically inconsistent rotations by 90° or 270° (paired t-tes t: t(8)=4.0, p=0.004), mirroring the rotational symmetry of the rectangular chamber. Moreover, 0° a nd 180° yielded the best match equally often (paired t-test: t(8)=0.9, p=0.38)." (spacing errors as in the source)
- "Simultaneously recorded cells also tended to orient coherently across trials: the patterns of best match rotations were more similar than expected by chance for the majority (77 of 115; 67.0%) of simultaneously recorded cell pairs (p<0.01; see Experimental Procedures)."
- "A repeated measures ANOVA indicated that the distribution of best match rotations did not differ from chance (F(2.6,20.8)=2.8, p=0.069; Greenhouse-Geisser corrected), mirroring the rotational symmetry of the chamber." (square)
- "From trial to trial, the orientation of the map varied in a manner that reflected the rotational symmetry of each chamber, despite the presence of nongeometric cues that could potentially disambiguate geometrically equivalent orientations." (Discussion)
What it shows: after disorientation, each cell's field stayed in place or rotated to a geometrically equivalent position from trial to trial, even though a visual cue could break the symmetry. Across trial pairs, the best-matching rotations were the ones that leave the chamber shape unchanged (0° and 180° in a rectangle; no departure from chance over the four rotations in a square). Limits on this reading:
- The analysis is per cell over pairwise trial comparisons, averaged within each animal (n = 9 mice in the rectangle). It does not give a per-trial orientation of the whole map.
- Coherence is partial: 77 of 115 simultaneously recorded pairs (67.0%) rotated together.
- 0° and 180° were not exclusive. Maps aligned by 90° or 270° still correlated (r = 0.64 ± 0.03 against 0.71 ± 0.02 for 0° or 180°).
- "Equally often" is a non-significant difference (p = 0.38), not a proof of equality. The verifier reports a rectangle Bayes factor of 1.72, which in the paper's convention leans toward a difference; I did not read that value myself.
- The square result is p = 0.069, close to the threshold.
I did not search the paper for within-trial firing at both symmetric positions, so I make no claim about it.
Status: VERIFIED (full text, author manuscript).

### S8c. Bidirectional head-direction cells

#### 2.38 Jacob, Casali, Spieser, Page, Overington & Jeffery 2017, "An independent, landmark-dominated head-direction signal in dysgranular retrosplenial cortex", Nat Neurosci 20(2):173-175
Link: https://europepmc.org/article/PMC/PMC5274535 (fetched as Europe PMC fullTextXML; main text, Methods). Publisher: https://doi.org/10.1038/nn.4465
Quotes:
- "We investigated how landmarks influence the brain's computation of head direction and found that in a bidirectionally symmetrical environment, some neurons in dysgranular retrosplenial cortex showed bidirectional firing patterns." (Abstract)
- "The box was divided into two equal rectangular sub-compartments by a 60 cm high wall, in the center of which was an aperture, 10 cm at the base and 15 cm at the top, which allowed free movement between compartments. The compartments were each polarized by a 20 cm wide x 40 cm high plastic white cue card attached to the short wall and located to the left when facing the doorway." (Methods)
- "Of 1090 RSC neurons (Supplementary Table 1), we identified 96 classic HD cells (9%), each with a single tuning curve that maintained a constant direction across compartments and thus reversed its relation to the local cues depending on odor context"
- "However, many neurons had two opposing head-direction tuning curves (Fig. 1b; Supplementary Fig. 3). We derived a measure of this bi-directional firing to identify 116 of these ‘bi-directional’ (BD) cells (11%)"
- "Forty-six of the BD neurons were compartment-specific (Fig. 1b and Supplementary Fig. 3), meaning that the cells actually had uni-directional firing but this reversed each time the rat passed through the doorway, producing a bi-directional pattern overall."
- "Unexpectedly, as well as the 46 cells described above that reversed firing between compartments, which we named between-compartment bi-directional cells (BC-BD), we found 70 cells that expressed a bi-directional pattern within each compartment"
- "To test whether the bi-directional pattern is dependent on the rotated local visual cues, we recorded 12 BD cells in darkness: they maintained their bi-directional pattern (Supplementary Fig. 9a-c), suggesting that multimodal inputs can support the directionality of firing. Interestingly, 9 BD cells recorded in an open field lost their bi-directional pattern (Supplementary Fig. 9d, e)."
What it shows: in a twofold-symmetric two-compartment box, classic head-direction cells keep one global direction, while a separate retrosplenial population follows the local layout and fires in two opposite directions. The bidirectional pattern needs the symmetric apparatus; it was absent in an open field (9 cells). `BIOLOGY_LEDGER.md` already records an egocentric-sampling reinterpretation of these cells by another group; that is not re-checked here.
Status: VERIFIED (full text).

### S8d. Two identical boxes

#### 2.39 Skaggs & McNaughton 1998, "Spatial firing properties of hippocampal CA1 populations in an environment containing two visually identical regions", J Neurosci 18(20):8455-8466
Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC6792855/ (PMC HTML fetched with curl; Abstract, Methods, Results). Publisher: https://doi.org/10.1523/JNEUROSCI.18-20-08455.1998
Quotes:
- "For each rat, a higher-than-chance fraction of cells had similarly shaped spatial firing fields in both boxes, but other cells had completely different fields in the two boxes. The level of correlation of fields in the two boxes differed greatly across rats and, for three of the four rats, across recording sessions." (Abstract)
- "It was also considered important to ensure that the two regions were identically oriented and to avoid disorienting the rats rotationally, so that the sense of direction could not be used to distinguish the regions." (Methods)
- "For rat 1 (Fig. 2 ), most firing fields were completely different in the N and S boxes, but there were a few cases of similar fields. For rat 2 (Fig. 3 ), in contrast, most fields were similar on both sides, but there were a few cases of strong difference, and most of these were maintained across both sessions. Rats 3 and 4, in common with rat 2, showed a majority of cells with symmetrical N–S fields, although the proportion was not quite as large as for rat 2." (Results)
- "First, the two boxes were physically interchanged. In no case did firing fields move along with the boxes." (Abstract)
What it shows: with the directional signal deliberately unable to separate the boxes, repetition was partial: 3 of 4 rats had a majority of repeated fields, 1 rat mostly had different fields. n = 4 rats.
Status: VERIFIED (full text).

### S8e. Calibration: first exposure, and change with experience

#### 2.40 Hill 1978, "First occurrence of hippocampal spatial firing in a new environment", Exp Neurol 62(2):282-297
Link attempted: https://doi.org/10.1016/0014-4886(78)90058-4. PubMed record PMID 729680 has no abstract. ScienceDirect blocked the fetch. A web search returned citations to the paper but no abstract text.
Status: NOT VERIFIED. Do not cite for a specific finding.

#### 2.41 Frank, Stanley & Brown 2004, "Hippocampal plasticity across multiple days of exposure to novel environments", J Neurosci 24(35):7681-7689
Link: https://europepmc.org/article/MED/15342735 (abstract). Publisher: https://doi.org/10.1523/JNEUROSCI.1958-04.2004
Quotes (abstract):
- "We found that many neurons showed very rapid changes on the first day of exposure to the novel place, including many cases in which a previously silent neuron developed a place field over the course of a single pass through the environment."
- "Across the population, the largest changes in neural activity occurred on day 2 of exposure to a novel place, but only if the animal had little experience (<4 min) in that location on day 1. Longer exposures on day 1 were associated with smaller changes on day 2, suggesting that hippocampal neurons required 5-6 min of experience to form a stable spatial representation."
Status: VERIFIED (abstract).

#### 2.42 Wilson & McNaughton 1993, "Dynamics of the hippocampal ensemble code for space", Science 261(5124):1055-1058
Link: https://europepmc.org/article/MED/8351520 (abstract). Publisher: https://doi.org/10.1126/science.8351520
Quote (abstract): "In a novel space, the ensemble code was initially less robust but improved rapidly with exploration."
Status: VERIFIED (abstract).

#### 2.43 Carpenter, Manson, Jeffery, Burgess & Barry 2015, "Grid cells form a global representation of connected environments", Curr Biol 25(9):1176-1182
Link: https://europepmc.org/article/PMC/PMC4425461 (fetched as Europe PMC fullTextXML; Results). Publisher: https://doi.org/10.1016/j.cub.2015.02.037
Quotes:
- "We investigated whether grid cell firing patterns are determined by local sensory cues or whether they provide a coherent global representation of space by recording from 85 medial entorhinal cortex (mEC) grid cells in eight rats as they foraged within an environment containing two perceptually identical compartments connected via a corridor (Figure 1A)."
- "During early sessions, periodic firing patterns typical of grid cells were present in the environment and were replicated between the two compartments (Figure 1B). However, with increasing experience, the similarity of the representations between the two compartments decreased (Figure 1C), apparent in a negative correlation between the session number and the spatial correlation of firing rates between the two compartments (r = −0.6674, r2 = 0.4455, p = 1.669 × 10−12; Figure 1D)."
- "In contrast to grid cells, head direction cells continued to show the same directional tuning in the two compartments, regardless of experience (Figures S1A–S1C)."
What it shows: grid maps first repeat across two identical compartments, then form one global pattern with experience. Head-direction tuning was the same in both compartments throughout, so the head-direction signal did not separate the compartments.
Status: VERIFIED (full text).

#### 2.44 Lever, Wills, Cacucci, Burgess & O'Keefe 2002, "Long-term plasticity in hippocampal place-cell representation of environmental geometry", Nature 416(6876):90-94
Link: https://europepmc.org/article/MED/11882899 (abstract). Publisher: https://doi.org/10.1038/416090a
Quote (abstract): "Here we report that, in rats repeatedly exposed to two differently shaped environments, the hippocampal-place-cell representations of those environments gradually and incrementally diverge; this divergence is specific to environmental shape, occurs independently of explicit reward, persists for periods of at least one month, and transfers to new enclosures of the same shape."
Status: VERIFIED (abstract).

For the first-exposure half of S8e, also see Langston et al. 2010 (2.9: "a rudimentary map of space is already present when 2 1/2-week-old rat pups explore an open environment outside the nest for the first time") and Wills et al. 2010 (2.10).

---

## 3. BibTeX for verified sources

DOIs below appeared on the fetched Europe PMC record, bioRxiv page or publisher page. Seven entries were also cross-checked against Crossref: langston2010, wills2010, okeefe1996, barry2007, eliav2021, harland2021, rich2014. No DOI is given where I did not see one (Cueva & Wei 2018, Yu et al. 2025).

```bibtex
@article{muller1987,
  author  = {Muller, Robert U. and Kubie, John L.},
  title   = {The effects of changes in the environment on the spatial firing of hippocampal complex-spike cells},
  journal = {The Journal of Neuroscience},
  year    = {1987}, volume = {7}, number = {7}, pages = {1951--1968},
  doi     = {10.1523/JNEUROSCI.07-07-01951.1987}}

@article{smith2021,
  author  = {Smith, Anna E. and Wood, Emma R. and Dudchenko, Paul A.},
  title   = {The stimulus control of local enclosures and barriers over head direction and place cell spatial firing},
  journal = {Brain and Behavior},
  year    = {2021}, volume = {11}, number = {5}, pages = {e02070},
  doi     = {10.1002/brb3.2070}}

@article{cheng2024,
  author  = {Cheng, Han Yin and Overington, Dorothy W. and Jeffery, Kate J.},
  title   = {A configural context signal simultaneously but separably drives positioning and orientation of hippocampal place fields},
  journal = {Hippocampus},
  year    = {2024}, volume = {34}, number = {2}, pages = {73--87},
  doi     = {10.1002/hipo.23589}}

@article{okeefe1996,
  author  = {O'Keefe, John and Burgess, Neil},
  title   = {Geometric determinants of the place fields of hippocampal neurons},
  journal = {Nature},
  year    = {1996}, volume = {381}, number = {6581}, pages = {425--428},
  doi     = {10.1038/381425a0}}

@article{krupic2015,
  author  = {Krupic, Julija and Bauza, Marius and Burton, Stephen and Barry, Caswell and O'Keefe, John},
  title   = {Grid cell symmetry is shaped by environmental geometry},
  journal = {Nature},
  year    = {2015}, volume = {518}, number = {7538}, pages = {232--235},
  doi     = {10.1038/nature14153}}

@article{barry2007,
  author  = {Barry, Caswell and Hayman, Robin and Burgess, Neil and Jeffery, Kathryn J.},
  title   = {Experience-dependent rescaling of entorhinal grids},
  journal = {Nature Neuroscience},
  year    = {2007}, volume = {10}, number = {6}, pages = {682--684},
  doi     = {10.1038/nn1905}}

@article{muessig2024,
  author  = {Muessig, Laurenz and Ribeiro Rodrigues, Fabio and Bjerknes, Tale L. and Towse, Benjamin W. and Barry, Caswell and Burgess, Neil and Moser, Edvard I. and Moser, May-Britt and Cacucci, Francesca and Wills, Thomas J.},
  title   = {Environment geometry alters subiculum boundary vector cell receptive fields in adulthood and early development},
  journal = {Nature Communications},
  year    = {2024}, volume = {15}, number = {1}, pages = {982},
  doi     = {10.1038/s41467-024-45098-1}}

@article{langston2010,
  author  = {Langston, Rosamund F. and Ainge, James A. and Couey, Jonathan J. and Canto, Cathrin B. and Bjerknes, Tale L. and Witter, Menno P. and Moser, Edvard I. and Moser, May-Britt},
  title   = {Development of the spatial representation system in the rat},
  journal = {Science},
  year    = {2010}, volume = {328}, number = {5985}, pages = {1576--1580},
  doi     = {10.1126/science.1188210}}

@article{wills2010,
  author  = {Wills, Tom J. and Cacucci, Francesca and Burgess, Neil and O'Keefe, John},
  title   = {Development of the hippocampal cognitive map in preweanling rats},
  journal = {Science},
  year    = {2010}, volume = {328}, number = {5985}, pages = {1573--1576},
  doi     = {10.1126/science.1188224}}

@article{tan2017,
  author  = {Tan, Hui Min and Wills, Thomas Joseph and Cacucci, Francesca},
  title   = {The development of spatial and memory circuits in the rat},
  journal = {Wiley Interdisciplinary Reviews: Cognitive Science},
  year    = {2017}, volume = {8}, number = {3}, pages = {e1424},
  doi     = {10.1002/wcs.1424}}

@article{tan2015,
  author  = {Tan, Hui Min and Bassett, Joshua Pope and O'Keefe, John and Cacucci, Francesca and Wills, Thomas Joseph},
  title   = {The development of the head direction system before eye opening in the rat},
  journal = {Current Biology},
  year    = {2015}, volume = {25}, number = {4}, pages = {479--483},
  doi     = {10.1016/j.cub.2014.12.030}}

@article{bjerknes2015,
  author  = {Bjerknes, Tale L. and Langston, Rosamund F. and Kruge, Ingvild U. and Moser, Edvard I. and Moser, May-Britt},
  title   = {Coherence among head direction cells before eye opening in rat pups},
  journal = {Current Biology},
  year    = {2015}, volume = {25}, number = {1}, pages = {103--108},
  doi     = {10.1016/j.cub.2014.11.009}}

@article{bjerknes2018,
  author  = {Bjerknes, Tale L. and Dagslott, Nenitha C. and Moser, Edvard I. and Moser, May-Britt},
  title   = {Path integration in place cells of developing rats},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2018}, volume = {115}, number = {7}, pages = {E1637--E1646},
  doi     = {10.1073/pnas.1719054115}}

@article{bjerknes2014,
  author  = {Bjerknes, Tale L. and Moser, Edvard I. and Moser, May-Britt},
  title   = {Representation of geometric borders in the developing rat},
  journal = {Neuron},
  year    = {2014}, volume = {82}, number = {1}, pages = {71--78},
  doi     = {10.1016/j.neuron.2014.02.014}}

@article{muessig2015,
  author  = {Muessig, Laurenz and Hauser, Jonas and Wills, Thomas Joseph and Cacucci, Francesca},
  title   = {A developmental switch in place cell accuracy coincides with grid cell maturation},
  journal = {Neuron},
  year    = {2015}, volume = {86}, number = {5}, pages = {1167--1173},
  doi     = {10.1016/j.neuron.2015.05.011}}

@article{farooq2024,
  author  = {Farooq, Usman and Dragoi, George},
  title   = {Experience of {Euclidean} geometry sculpts the development and dynamics of rodent hippocampal sequential cell assemblies},
  journal = {Nature Communications},
  year    = {2024}, volume = {15}, number = {1}, pages = {8417},
  doi     = {10.1038/s41467-024-52758-9}}

@article{ulsakerjanke2023,
  author  = {Ulsaker-Janke, Ingvild and Waaga, Torgeir and Waaga, Tanja and Moser, Edvard I. and Moser, May-Britt},
  title   = {Grid cells in rats deprived of geometric experience during development},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2023}, volume = {120}, number = {41}, pages = {e2310820120},
  doi     = {10.1073/pnas.2310820120}}

@article{save1998,
  author  = {Save, E. and Cressant, A. and Thinus-Blanc, C. and Poucet, B.},
  title   = {Spatial firing of hippocampal place cells in blind rats},
  journal = {The Journal of Neuroscience},
  year    = {1998}, volume = {18}, number = {5}, pages = {1818--1826},
  doi     = {10.1523/JNEUROSCI.18-05-01818.1998}}

@article{eliav2021,
  author  = {Eliav, Tamir and Maimon, Shir R. and Aljadeff, Johnatan and Tsodyks, Misha and Ginosar, Gily and Las, Liora and Ulanovsky, Nachum},
  title   = {Multiscale representation of very large environments in the hippocampus of flying bats},
  journal = {Science},
  year    = {2021}, volume = {372}, number = {6545}, pages = {eabg4020},
  doi     = {10.1126/science.abg4020}}

@article{harland2021,
  author  = {Harland, Bruce and Contreras, Marco and Souder, Madeline and Fellous, Jean-Marc},
  title   = {Dorsal {CA1} hippocampal place cells form a multi-scale representation of megaspace},
  journal = {Current Biology},
  year    = {2021}, volume = {31}, number = {10}, pages = {2178--2190.e6},
  doi     = {10.1016/j.cub.2021.03.003}}

@article{rich2014,
  author  = {Rich, P. Dylan and Liaw, Hua-Peng and Lee, Albert K.},
  title   = {Large environments reveal the statistical structure governing hippocampal representations},
  journal = {Science},
  year    = {2014}, volume = {345}, number = {6198}, pages = {814--817},
  doi     = {10.1126/science.1255635}}

@article{gutierrezguzman2026,
  author  = {Guti{\'e}rrez-Guzm{\'a}n, Blanca E. and Hern{\'a}ndez-P{\'e}rez, J. Jes{\'u}s and Dannenberg, Holger},
  title   = {Grid maps are disrupted after large-scale arena expansion and recover with experience},
  journal = {Nature Communications},
  year    = {2026}, volume = {17}, number = {1}, pages = {7035},
  doi     = {10.1038/s41467-026-72620-4}}

@article{abrate2026,
  author  = {Abrate, Marco P. and Muessig, Laurenz and Bassett, Joshua P. and Tan, Hui Min and Cacucci, Francesca and Wills, Thomas J. and Barry, Caswell},
  title   = {From movement to cognitive maps: recurrent neural networks reveal how locomotor development shapes hippocampal spatial coding},
  journal = {bioRxiv},
  year    = {2026}, note = {Preprint, version 2, posted 17 February 2026},
  doi     = {10.64898/2025.12.30.696864}}

@inproceedings{cueva2018,
  author    = {Cueva, Christopher J. and Wei, Xue-Xin},
  title     = {Emergence of grid-like representations by training recurrent neural networks to perform spatial localization},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}, note = {arXiv:1803.07770}}

@article{yu2025,
  author  = {Yu, Yingchao and Sun, Pengfei and Jin, Yaochu and Hao, Kuangrong and Zhang, Hao and Zhang, Yifeng and Pan, Wenxuan and Chen, Wei and Akarca, Danyal and Xiao, Yuchen},
  title   = {Self-motion as a structural prior for coherent and robust formation of cognitive maps},
  journal = {arXiv preprint arXiv:2512.20044},
  year    = {2025}}

@article{gornet2024,
  author  = {Gornet, James and Thomson, Matt},
  title   = {Automated construction of cognitive maps with visual predictive coding},
  journal = {Nature Machine Intelligence},
  year    = {2024}, volume = {6}, pages = {820--833},
  doi     = {10.1038/s42256-024-00863-1}}

@article{bennett2026,
  author  = {Bennett, Lauren and de Cothi, William and Muessig, Laurenz and Rodrigues, F{\'a}bio R. and Cacucci, Francesca and Wills, Tom J. and Sun, Yanjun and Giocomo, Lisa M. and Lever, Colin and Poulter, Steven and Barry, Caswell},
  title   = {Subicular spatial codes arise from predictive mapping},
  journal = {Nature Communications},
  year    = {2026}, volume = {17}, number = {1}, pages = {10373},
  doi     = {10.1038/s41467-026-76686-y}}

@article{jeffery2023,
  author  = {Jeffery, Kate J.},
  title   = {Symmetries and asymmetries in the neural encoding of {3D} space},
  journal = {Philosophical Transactions of the Royal Society B: Biological Sciences},
  year    = {2023}, volume = {378}, number = {1869}, pages = {20210452},
  doi     = {10.1098/rstb.2021.0452}}

@article{miller2022,
  author  = {Miller, Cory T. and Gire, David and Hoke, Kim and Huk, Alexander C. and Kelley, Darcy and Leopold, David A. and Smear, Matthew C. and Theunissen, Frederic and Yartsev, Michael and Niell, Cristopher M.},
  title   = {Natural behavior is the language of the brain},
  journal = {Current Biology},
  year    = {2022}, volume = {32}, number = {10}, pages = {R482--R493},
  doi     = {10.1016/j.cub.2022.03.031}}

% ---- S8 ----

@article{sharp1990,
  author  = {Sharp, P. E. and Kubie, J. L. and Muller, R. U.},
  title   = {Firing properties of hippocampal neurons in a visually symmetrical environment: contributions of multiple sensory cues and mnemonic processes},
  journal = {The Journal of Neuroscience},
  year    = {1990}, volume = {10}, number = {9}, pages = {3093--3105},
  doi     = {10.1523/JNEUROSCI.10-09-03093.1990}}

@article{cheng1986,
  author  = {Cheng, K.},
  title   = {A purely geometric module in the rat's spatial representation},
  journal = {Cognition},
  year    = {1986}, volume = {23}, number = {2}, pages = {149--178},
  doi     = {10.1016/0010-0277(86)90041-7}}

@article{hermer1994,
  author  = {Hermer, Linda and Spelke, Elizabeth S.},
  title   = {A geometric process for spatial reorientation in young children},
  journal = {Nature},
  year    = {1994}, volume = {370}, pages = {57--59},
  doi     = {10.1038/370057a0}}

@article{julian2015,
  author  = {Julian, Joshua B. and Keinath, Alexander T. and Muzzio, Isabel A. and Epstein, Russell A.},
  title   = {Place recognition and heading retrieval are mediated by dissociable cognitive systems in mice},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2015}, volume = {112}, number = {20}, pages = {6503--6508},
  doi     = {10.1073/pnas.1424194112}}

@article{keinath2017,
  author  = {Keinath, Alex T. and Julian, Joshua B. and Epstein, Russell A. and Muzzio, Isabel A.},
  title   = {Environmental geometry aligns the hippocampal map during spatial reorientation},
  journal = {Current Biology},
  year    = {2017}, volume = {27}, number = {3}, pages = {309--317},
  doi     = {10.1016/j.cub.2016.11.046}}

@article{jacob2017,
  author  = {Jacob, Pierre-Yves and Casali, Giulio and Spieser, Laure and Page, Hector and Overington, Dorothy and Jeffery, Kate},
  title   = {An independent, landmark-dominated head-direction signal in dysgranular retrosplenial cortex},
  journal = {Nature Neuroscience},
  year    = {2017}, volume = {20}, number = {2}, pages = {173--175},
  doi     = {10.1038/nn.4465}}

@article{skaggs1998,
  author  = {Skaggs, William E. and McNaughton, Bruce L.},
  title   = {Spatial firing properties of hippocampal {CA1} populations in an environment containing two visually identical regions},
  journal = {The Journal of Neuroscience},
  year    = {1998}, volume = {18}, number = {20}, pages = {8455--8466},
  doi     = {10.1523/JNEUROSCI.18-20-08455.1998}}

@article{frank2004,
  author  = {Frank, Loren M. and Stanley, Garrett B. and Brown, Emery N.},
  title   = {Hippocampal plasticity across multiple days of exposure to novel environments},
  journal = {The Journal of Neuroscience},
  year    = {2004}, volume = {24}, number = {35}, pages = {7681--7689},
  doi     = {10.1523/JNEUROSCI.1958-04.2004}}

@article{wilson1993,
  author  = {Wilson, M. A. and McNaughton, B. L.},
  title   = {Dynamics of the hippocampal ensemble code for space},
  journal = {Science},
  year    = {1993}, volume = {261}, number = {5124}, pages = {1055--1058},
  doi     = {10.1126/science.8351520}}

@article{carpenter2015,
  author  = {Carpenter, Francis and Manson, Daniel and Jeffery, Kate and Burgess, Neil and Barry, Caswell},
  title   = {Grid cells form a global representation of connected environments},
  journal = {Current Biology},
  year    = {2015}, volume = {25}, number = {9}, pages = {1176--1182},
  doi     = {10.1016/j.cub.2015.02.037}}

@article{lever2002,
  author  = {Lever, Colin and Wills, Tom and Cacucci, Francesca and Burgess, Neil and O'Keefe, John},
  title   = {Long-term plasticity in hippocampal place-cell representation of environmental geometry},
  journal = {Nature},
  year    = {2002}, volume = {416}, number = {6876}, pages = {90--94},
  doi     = {10.1038/416090a}}
```

S8 BibTeX notes:
- Names are as given by the fetched record. Sharp et al. 1990, Cheng 1986 and Wilson & McNaughton 1993 have initials only in the records I read. Hermer & Spelke 1994 names are from the Nature page metadata. Keinath's first name is "Alex T." in the Keinath 2017 record and Crossref, and "Alexander T." in the Julian 2015 record and Crossref; each entry follows its own record.
- The Hermer & Spelke issue number is not in the Nature page metadata I read (Europe PMC gives issue 6484). I left the issue out.

Notes on the BibTeX:
- Author names are as given in the fetched Europe PMC record or article XML. Save et al. 1998 has initials only, because the record gives only initials ("Save, E; Cressant, A; Thinus-Blanc, C; Poucet, B"). Cheng et al. 2024 and Jeffery 2023 use the given names in the article XML ("Han Yin", "Dorothy W", "Kate J"). Where the record gives a full first name plus a middle initial, I added a full stop after the initial.
- Bennett et al. 2026: Europe PMC gives the fourth author as "R Rodrigues, Fábio". The form in the entry is my normalisation.

---

## 4. Sources I could not fetch, sources fetched but not used, and the denominator

Not verified:
- Yoder, Peck & Taube 2015, J Neurosci 35:1354 (PMC4308588): Europe PMC fullTextXML returned HTTP 500. Not used.
- Dennis et al. 2021, "Systems neuroscience of natural behaviors in rodents", J Neurosci 41:911 (PMC7880287): NCBI reports that the publisher does not allow XML download. NOT VERIFIED. Not used.

Fetched in part:
- Muller & Kubie 1987 full text: jneurosci.org PDF and the Europe PMC PDF render both returned HTML. Abstract verified.
- Eliav et al. 2021, Langston et al. 2010, O'Keefe & Burgess 1996, Barry et al. 2007, Rich et al. 2014, Harland et al. 2021: no open full text; abstract verified only.

Fetched, but no statement relevant to S1 to S7 found, so not used:
- Jeffery 2025, "Unweaving the cognitive map: a personal history", Hippocampus 35:e23674 (PMC11656510, full text).
- Martinez-Trujillo & Piza 2026, "The visual Umwelt of primates and hippocampal representations of space", Hippocampus 36:e70053 (PMC12678880, full text).
- Geva-Sagiv, Las, Yovel & Ulanovsky 2015, Nat Rev Neurosci 16:94 (abstract only; the abstract does not make the S7 claim).

Denominator (one work counts once; counted from Sections 2 and 4 of this file):
- Works attempted: 34.
- Verified and used: 29 (Sections 2.1 to 2.32 hold 32 sections; Krupic, Eliav and Harland each appear twice and count once). Of those, 11 are verified in full text: Smith, Cheng, Krupic, Wills, Farooq, Ulsaker-Janke, Abrate, Cueva & Wei, Yu, Jeffery, Miller. 18 are at abstract level: Muller & Kubie, O'Keefe & Burgess, Barry, Muessig 2024, Langston, Tan 2017, Tan 2015, Bjerknes 2015, Bjerknes 2018, Bjerknes 2014, Muessig 2015, Save, Eliav, Harland, Rich, Gutiérrez-Guzmán, Bennett, and Gornet & Thomson (abstract here; body in the framing2 ledger).
- Fetched, not used: 3 (Jeffery 2025, Martinez-Trujillo & Piza 2026, Geva-Sagiv 2015).
- Not verified: 2 (Yoder 2015, Dennis 2021).
- Web-search summaries were not used as evidence.

S8 additions (same counting rule):
- Works attempted: 12 (Sharp 1990, Cheng 1986, Hermer & Spelke 1994, Julian 2015, Keinath 2017, Jacob 2017, Skaggs & McNaughton 1998, Hill 1978, Frank 2004, Wilson & McNaughton 1993, Carpenter 2015, Lever 2002).
- Verified: 11. Full text: 5 (Julian, Keinath, Jacob, Skaggs & McNaughton, Carpenter). Abstract only: 6 (Sharp, Cheng via the institutional repository, Hermer & Spelke, Frank, Wilson & McNaughton, Lever).
- Not verified: 1 (Hill 1978).

Running total for this file: 46 works attempted, 40 verified and used (16 full text, 24 abstract only), 3 fetched but not used, 3 not verified (Yoder 2015, Dennis 2021, Hill 1978).

---

## 5. Defects found in the manuscript's bibliography (outside S1 to S7, reported, not edited)

- `langston2010` in `Report/references.bib` lists "Bjaalie, Jan G." as the fifth author. The Europe PMC record and Crossref both give "Bjerknes, Tale L.". Jan G. Bjaalie is not an author of this paper in either record.
- `rich2014` lists "Liaw, Hue-Pei". Crossref gives "Liaw, Hua-Peng"; Europe PMC gives "Liaw, Hua-Peng".
- `keinath2017` lists "Keinath, Alexandra T.". Crossref and Europe PMC both give "Keinath, Alex T." for this paper.
- `skaggs1998`, `cheng1986` and `carpenter2015` in `references.bib` match the fetched records for title, journal, volume, pages and DOI where present.

---

## 6. Independent re-check of load-bearing quotes

A separate-context verifier received only the quotes, a one-line claim per source, and the source identifiers. It did not see this file. It fetched each source itself (Europe PMC REST, NCBI efetch, bioRxiv HTML, arXiv PDF).

| # | Source | Quote found | Claim fair | Correction made |
|---|---|---|---|---|
| 1 | Muller & Kubie 1987 | yes | yes | None. |
| 2 | Smith, Wood & Dudchenko 2021 | yes | yes | None. |
| 3 | Krupic et al. 2015 | yes | partly | The circle sentence is background cited to Hafting et al. 2005. Sections 2.4 and 2.6 now say so and add Krupic's own circle result. |
| 4 | Wills et al. 2010 | yes | yes | None. The experience effect is experience of the test enclosure, not rearing; Section 2.10 already says "test box". |
| 5 | Langston et al. 2010 | yes | yes | Fifth author confirmed as Bjerknes TL (Section 5). |
| 6 | Ulsaker-Janke et al. 2023 | yes | yes | None. |
| 7 | Farooq & Dragoi 2024 | yes | yes | None. The verifier notes that the Results report the symmetric-rate-map finding with a test (p = 0.018), and that recovery came from experience on several linear tracks. |
| 8 | Eliav et al. 2021 | yes | yes | None. |
| 9 | Harland et al. 2021 | yes | yes | "m2" corrected to "m²". |
| 10 | Jeffery 2023 | yes | yes | None. Section name confirmed. |
| 11 | Abrate et al. 2026 v2 | yes | yes | None. The verifier found no occurrence of "symmetr", "circular" or "circle" in the full text. |
| 12 | Cueva & Wei 2018 | yes | yes | None. |

The p = 0.018 value for item 7 comes from the verifier's report. I did not read it myself; do not use it in the manuscript without reading the Results of Farooq & Dragoi 2024.

### S8 re-check

A second separate-context verifier re-read 8 S8 sources. It received only the quotes, a one-line claim per source and the identifiers.

| # | Source | Quote found | Claim fair | Correction made |
|---|---|---|---|---|
| 1 | Sharp, Kubie & Muller 1990 | yes | partly | "The entry point decided" replaced with the source's "could be rotated 180 degrees by starting the rat by one card or the other"; 3 of 18 paired fields qualified as "in at least some sessions". |
| 2 | Keinath et al. 2017 | yes | partly | "Whole map coherent on each trial" replaced with per-cell best-match rotations, partial pair coherence (77 of 115), non-exclusive 0°/180°, and the p = 0.38 caveat. |
| 3 | Julian et al. 2015 | yes | yes | Quote 1 is from the single-chamber preliminary experiment; Section 2.36 already labels it so. |
| 4 | Jacob et al. 2017 | yes | yes | None. Counts confirmed: 96/1090, 116/1090, 46 + 70 = 116. |
| 5 | Skaggs & McNaughton 1998 | yes | yes | Added variation across sessions for 3 of 4 rats to the verdict row. |
| 6 | Carpenter et al. 2015 | yes | yes | None. |
| 7 | Cheng 1986 | yes | yes | None. The abstract says "sometimes", in both working-memory and reference-memory paradigms. |
| 8 | Frank et al. 2004 | yes | partly | "5 to 6 min" now attributed as the authors' inference; the day-2 change is conditional on less than 4 min of day-1 exposure (quoted in 2.41). |

Statistics in this table that I did not read myself (the rectangle Bayes factor 1.72 in Keinath et al.) are marked as the verifier's report where they appear above.
