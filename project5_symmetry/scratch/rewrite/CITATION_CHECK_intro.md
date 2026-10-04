# Citation check: abstract, Introduction, and the Discussion claims that use the same sources

Date: 2026-10-04. Manuscript: `Report/elife/main_best.tex` (branch `close-paper`). Bibliography: `Report/references.bib`.

Scope: 15 (citation, claim) items from the coordinator. The check is read-only. This file is the only file written in the repository.

Method:
- Skill: `verified-research`, in-session procedure. Mode: `scientific-manuscript-verification` AUDIT, citation auditor (Part VII) only.
- I read the five earlier files first (`LIT_CHECK_novelty.md`, `LIT_CHECK_round2.md`, `LIT_CHECK_development_stake.md`, `LIT_CHECK_framing2.md`, `Report/CITATION_PROVENANCE.md`).
- I fetched each remaining source with `curl` as full text (Europe PMC XML, NCBI efetch XML, PMC HTML, publisher PDF, author PDF, arXiv PDF, or an Internet Archive snapshot of the publisher page). No summarizer model read the text.
- A script checked each source quote in this file as an exact substring of the fetched text (Section 7).
- A separate-context verifier answered six questions from the source files only. It did not see my verdicts (Section 7).

Quote format:
- `> [ms:N] "..."` is a manuscript sentence that starts at line N of `main_best.tex` (TeX kept verbatim).
- `> [key] "..."` is a verbatim source quote. The key names the source file in Section 6.
- `> [earlier] "..."` is a quote that an earlier check file recorded. I did not fetch that source again.
- Source hyphens (U+2010 in Grieves 2016) are written as `-`. Typographical errors in a source are kept and marked [sic].

Verdict labels: SUPPORTED, PARTLY (the unsupported part is named), NOT SUPPORTED, COULD NOT ACCESS, ALREADY VERIFIED (file, section).

---

## 1. Verdict table

| # | Citation | Claim | Verdict |
|---|---|---|---|
| 1 | spiers2015 | Four identical compartments in a row; fields repeat; the two quotes | SUPPORTED |
| 2a | grieves2016 | Same compartments in parallel or at 60°; "significantly less place field repetition was apparent" | SUPPORTED. Quote ALREADY VERIFIED (`CITATION_PROVENANCE.md`, grieves2016) |
| 2b | grieves2016 | A separate cohort took significantly longer to learn in the parallel arrangement | SUPPORTED. ALREADY VERIFIED (`CITATION_PROVENANCE.md`, grieves2016); test statistic added here |
| 2c | grieves2016 | Authors attribute the difference to "directional information derived from the animal's self-motion" | PARTLY. The phrase is verbatim. The source sentence continues with a second cause |
| 3a | harland2017 | Lesions abolish the head-direction signal; repetition unchanged in parallel, increased in radial | SUPPORTED |
| 3b | harland2017 | Statistics in the paragraph "That experiment exists." | PARTLY. All 13 values are verbatim. Two t-tests are attached to percentages that they do not test |
| 4 | grieves2016, harland2017 | "accounts of the compartment results credit directional information derived from self-motion" | PARTLY. Grieves names self-motion and the layout of the compartments. Harland does not use the term self-motion |
| 5 | whitehead1991 | "the perceptual-aliasing problem" | SUPPORTED |
| 6 | levenstein2024 | A map depends on the objective and the movement signals; attractor map only with two or more steps and speed plus head direction | ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.24). "L-shaped" is not in the manuscript |
| 7 | jeffery2023 | "relates repetition to the translational symmetry of the layout and the rotational asymmetry of the head-direction signal" | PARTLY. The first half is verbatim. No sentence relates repetition to the rotational asymmetry of the head-direction signal |
| 8 | george2021, raju2024 | Learned-map models resolve aliased views by sequence; three Raju quotes | SUPPORTED (george2021). ALREADY VERIFIED (raju2024: `LIT_CHECK_framing2.md`, 2.20; `LIT_CHECK_novelty.md`, A) |
| 9 | ravindran2004, vanderpol2020 | Symmetry-based state abstraction merges states that a symmetry maps onto one another | SUPPORTED. Both sources define the equivalence on state-action pairs. Bib entry `ravindran2004` has a wrong author list |
| 10a | jacob2017, zhang2022, lachance2024 | Symmetry-following head-direction cells coexist in cortex with cells that break the symmetry | SUPPORTED |
| 10b | jacob2017 | "The axis bit behaves like the bidirectional head-direction cells of retrosplenial cortex" | PARTLY. True of 70 of 116 bidirectional cells, in dysgranular cortex, in a twofold-symmetric apparatus |
| 10c | lachance2024 | W = 207, p = 0.62; two identical cue cards make postrhinal and retrosplenial cells bidirectional | SUPPORTED |
| 11 | wills2010 | "the controlled-rearing studies called for by Wills et al." | SUPPORTED. ALREADY VERIFIED (`LIT_CHECK_development_stake.md`, 2.10); read again |
| 12 | keinath2017 | Disoriented mice adopt one of the symmetry-related orientations of their map | SUPPORTED. ALREADY VERIFIED (`LIT_CHECK_development_stake.md`, 2.37; `LIT_CHECK_novelty.md`, B); read again |
| 13 | calton2003 | Lesions in a cue-card cylinder; field count; in-field directional information | SUPPORTED for every number. PARTLY for the Outlook sentence (the arena is a cylinder, not a square; "no multiplication" is a non-significant difference) |
| 14 | fuhs2005 | Two identical boxes: shared map side by side, complete remapping at 180° | SUPPORTED |
| 15a | stachenfeld2017 | The state space is supplied; one state or two is an assumption | SUPPORTED. Preprint quote ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.23) |
| 15b | givan2003 | Cited for "a symmetry-induced homomorphism" | PARTLY. The paper defines stochastic bisimulation. The word "homomorphism" has 0 hits |
| 15c | li2006 | "the coarsest abstraction that preserves the agent's future observations" | PARTLY. The paper defines model-irrelevance abstraction for fully observed decision processes. It has no statement about observations |
| 15d | shalizi2001computational | Causal states: the coarsest partition of histories that preserves predicted futures | SUPPORTED |
| 15e | zhang2019causal | Recurrent predictors approximate causal states; one causal state implies bisimilar | SUPPORTED, two caveats. ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.15) |
| 15f | nguyen2023equivariant | Lemma 1, belief invariance | SUPPORTED. ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.12); read again |

No item is NOT SUPPORTED. No item is COULD NOT ACCESS.

---

## 2. Items that need a change, with the weakest wording the source supports

### 2c and 4. grieves2016, harland2017: the cause the authors name

Defect: the Discussion quotes half of a sentence. The Introduction and Table `tab:bio` repeat the half.

> [grieves2016] "These data suggest that directional information derived from the animal's self-motion, and from the overall shape of the environment (relative orientation of compartments to one another and the corridor), are sufficient to support differential firing between compartments in the radial configuration of the environment."

Proposed, line 1043 (Discussion):
```
... and the authors attribute it to ``directional information derived from the animal's self-motion,
and from the overall shape of the environment.''
```
Proposed, line 82 (Introduction), weakest form:
```
... and accounts of the compartment results credit directional information
\citep{grieves2016, harland2017}.
```
Alternative for line 82, with the detail kept:
```
... credit directional information, derived from the animal's self-motion and the layout of the
compartments \citep{grieves2016} and supplied by the head-direction system \citep{harland2017}.
```
Proposed, line 1394 (Table `tab:bio`): replace "attributed to self-motion" with "attributed to self-motion and the shape of the environment".

### 3b. harland2017: the two t-tests

Defect: the manuscript puts each t-test in parentheses after a pair of percentages. The tests compare per-animal mean correlations (Figure 1C). The percentages describe the pooled distribution of correlations (Figure 2A). The source reports no test on the percentages.

Proposed, line 1096:
```
In the parallel compartments the lesion did nothing: mean correlations between compartments did not
differ between shams and lesioned animals ($t(10) = 1.06$, $p = 0.31$), and $65\%$ of correlations
were high ($r \ge 0.5$) in shams against $63\%$ in lesioned animals. In the radial compartments it
restored the fold: mean correlations were higher in lesioned animals ($t(5.2) = 3.30$, $p = 0.021$);
$82\%$ of sham correlations were low ($r \le 0.5$), whereas $44\%$ of cells in lesioned animals
correlated at $r \ge 0.5$.
```

### 7. jeffery2023

Defect: the paper relates repetition to the translational symmetry of the environment and to directional information. The sentence on the "rotational asymmetry" of the head-direction signal is in the head-direction section. It contrasts with the translational symmetry of head-direction firing, not with place-field repetition.

Proposed, line 83 (Introduction):
```
\citet{jeffery2023} describes repetition across aligned compartments as a translational symmetry
that echoes the symmetry of the environment, and names directional information as the prime
symmetry-breaking cue for place cells.
```
Proposed, line 1326 (Discussion):
```
\citet{jeffery2023} observes that repetition between same-orientation compartments ``is a
translational symmetry, which echoes the translational symmetry of the environment,'' and that
``directional information is the prime symmetry-breaking cue for place cells.''
```

### 10b. jacob2017: the axis bit

Proposed, line 110:
```
The axis bit resembles the within-compartment bidirectional cells that \citet{jacob2017} recorded
in dysgranular retrosplenial cortex, in a layout with a half-turn symmetry.
```

### 13. calton2003: the Outlook sentence

Defect: Calton et al. recorded in a cylinder. Their field-count result is a non-significant difference with a higher mean in both lesion groups.

Proposed, line 1592:
```
... and the lesioned single-cue arena is the cylinder of \citet{calton2003}, who found no
significant increase in the number of fields per cell ($1.53$ against $1.29$ in controls) ...
```
The same wording note applies to "no field multiplies" at line 1177.

### 15b. givan2003

Proposed, line 1323, weakest form: remove `givan2003` from the citation.
```
... such as a symmetry-induced homomorphism \citep{ravindran2004, vanderpol2020}, would predict ...
```
Alternative that keeps the source:
```
... such as a stochastic bisimulation \citep{givan2003} or a symmetry-induced homomorphism
\citep{ravindran2004, vanderpol2020}, would predict ...
```

### 15c. li2006

Proposed, line 1323:
```
... so the folded code is the coarsest partition of histories that preserves the agent's future
observations \citep{shalizi2001computational, zhang2019causal}; for fully observed decision
processes the corresponding object is the model-irrelevance abstraction \citep{li2006}.
```

### 9. Bibliography

`ravindran2004` lists "Ravindran, Balaraman and Barto, Andrew G" as authors of the thesis. The title page gives one author, Balaraman Ravindran. Andrew G. Barto is the committee chair. The entry type is `@article` with the thesis in the `journal` field. Use `@phdthesis` with one author.

---

## 3. Evidence for each item

### 1. spiers2015

> [ms:44] "Place cells repeat. In a row of four visually identical compartments, CA1 place cells fire at the same relative location in each \citep{spiers2015}."

> [ms:1036] "\citet{spiers2015} recorded CA1 place cells in four visually identical compartments in a row and found ``a high degree of spatial repetition with a slight degree of rate-based discrimination''; those compartments are translationally related, and the authors conclude ``path integration is not used, or at least not spontaneously'' to separate them."

Source: Spiers, Hayman, Jovalekic, Marozzi and Jeffery (2015), Cerebral Cortex 25:10-25. https://pmc.ncbi.nlm.nih.gov/articles/PMC4400414/

> [spiers2015] "The environment contained 4 identical compartments, labeled consecutively 1–4, and each 40 cm long, 30 cm wide, connected by a corridor 120 cm long and 20 cm wide (Fig. 1A)."

(Materials and Methods.)

> [spiers2015] "As we show, place cells repeated their firing locations across these 4 compartments, even after extensive experience, and demonstrated some degree of rate-based discrimination."

(Introduction.)

> [spiers2015] "place fields showed a high degree of spatial repetition with a slight degree of rate-based discrimination"

(Abstract.)

> [spiers2015] "Our findings instead suggest the opposite—that path integration is not used, or at least not spontaneously."

(Discussion.)

> [spiers2015] "Histological analysis confirmed that cells from 9 of the rats were recorded from hippocampal subfield CA1; the electrode track could not be identified in the remaining rat but the calculated depth putatively placed this in CA1 also."

(Results.)

Verdict: SUPPORTED. Both manuscript quotes are verbatim. Note: histology confirmed CA1 in 9 of 10 rats.

### 2. grieves2016

> [ms:46] "\citet{grieves2016} set the same four compartments side by side, so that a translation relates them, or at $60^\circ$ to one another, so that a rotation relates them; in the rotated arrangement ``significantly less place field repetition was apparent.'' A separate cohort of rats also took significantly longer to learn to tell the compartments apart in the parallel arrangement than in the radial one."

> [ms:1043] "The dissociation survived removal of the orientation landmark, so it is not carried by extra-maze vision, and the authors attribute it to ``directional information derived from the animal's self-motion.''"

Source: Grieves, Jenkins, Harland, Wood and Dudchenko (2016), Hippocampus 26:118-134. https://pmc.ncbi.nlm.nih.gov/articles/PMC4745022/

2a. Arrangement and quote.

> [grieves2016] "we recorded from hippocampal place cells as rats explored four parallel compartments, and with the same compartments oriented at a 60° angle to one another (radial)"

(Introduction.)

> [grieves2016] "In the parallel compartments, individual place cells often exhibited repeated fields (Fig. 4B). However, when the same compartments were arranged radially, significantly less place field repetition was apparent."

(Results.)

> [grieves2016] "all correlations: t(5251) = 29.5, P < 0.00001 (independent samples t-test); all cells: t(1287) = 22.3, P < .0001 (independent samples t-test); cells active in both maze configurations: t(369) = 17.4, P < 0.0001 (paired t-test)"

(Results. Supports "(all $p < 0.0001$)" at line 1043.)

Verdict 2a: SUPPORTED. The quote is ALREADY VERIFIED in `CITATION_PROVENANCE.md` (grieves2016).

2b. Separate cohort.

> [grieves2016] "Overall, the animals in the parallel compartments required significantly more days of training than those in the radial compartments (Fig. 3A; F(1,10) = 70.8, P < 0.001)."

> [grieves2016] "only 4/6 rats trained in the parallel compartments reached criterion at the three-compartment stage, and only 2/6 reached criterion in the four-compartment stage"

> [grieves2016] "Learning of the odor-location task in the parallel compartments was significantly impaired relative to learning in the radially arranged compartments."

> [grieves2016] "Together, these results imply that place field repetition constrains spatial learning."

(Results, Results, Abstract, Abstract.)

Verdict 2b: SUPPORTED. The behavioural rats (Experiment 1, 12 rats) and the recorded rats were different groups. The paraphrase is ALREADY VERIFIED in `CITATION_PROVENANCE.md`; the F test above is new. The manuscript quotes "was significantly impaired" and "place field repetition constrains spatial learning" (lines 1053 and 1055) are verbatim. The source verb is "imply", and the manuscript says "conclude".

2c. The attribution phrase.

The exact phrase "directional information derived from the animal's self-motion" is in the Discussion. The full sentence is in Section 2 above. Two more statements of the same attribution:

> [grieves2016] "indicating that the relative orientation of the compartments and self-motion cues are likely to allow place fields to discriminate among the radial, but not the parallel, compartments"

(Introduction.)

> [grieves2016] "suggesting that directional information provided by the configuration of the radial maze and/or angular self-motion is sufficient to allow place field discrimination between visually and geometrically similar local compartments"

(Discussion.)

Verdict 2c: PARTLY. The phrase is verbatim. The authors name two sources of directional information in the same sentence: self-motion, and the overall shape of the environment. The manuscript quote stops before the second source. Rewording: Section 2.

### 3. harland2017

> [ms:49] "The head-direction system appears to be what separates rotated rooms: lesions of the lateral mammillary nuclei, which abolish the head-direction signal, left repetition across parallel compartments unchanged and increased it across radial ones \citep{harland2017}"

> [ms:1096] "In the parallel compartments the lesion did nothing: $65\%$ of compartment pairs correlated at $r \ge 0.5$ in shams against $63\%$ in lesioned animals ($t(10) = 1.06$, $p = 0.31$). In the radial compartments it restored the fold: $82\%$ of sham correlations were low ($r \le 0.5$), whereas $44\%$ of lesioned cells correlated at $r \ge 0.5$ ($t(5.2) = 3.30$, $p = 0.021$). The maze-by-group interaction is large ($F(1,10) = 13.60$, $p < 0.005$, $\eta^2 = 0.58$), and the effect sizes against the shuffle move exactly as the account requires: parallel repetition is unchanged by the lesion ($d = 1.08$ sham, $1.02$ lesioned) while radial repetition rises from nothing to intermediate ($d = 0.07$ sham, $0.53$ lesioned)."

Source: Harland, Grieves, Bett, Stentiford, Wood and Dudchenko (2017), Current Biology 27:2706-2712. https://pmc.ncbi.nlm.nih.gov/articles/PMC5607353/

3a. The Introduction sentence.

> [harland2017] "lesions of this structure abolish the head direction (HD) signal in the anterior dorsal thalamus (ADN) [21, 22]"

(Discussion. References 21 and 22 are prior lesion studies; reference 22 is Blair et al. 1999.)

> [harland2017] "parallel maze correlations were equally high in both the Lesion and Sham group (Figure 1C; independent samples t test: t(10) = 1.06; p = 0.31)"

> [harland2017] "correlations between radial maze compartment maps were much higher in the Lesion group (independent samples t test [equal variances not assumed]: t(5.2) = 3.30; p = 0.021)"

(Results.)

Verdict 3a: SUPPORTED. Two limits from the source. The lesions were not all complete:

> [harland2017] "Bilateral infusions of ibotenic acid produced a range of cell loss within the LMN from 62.7% to 100% with a mean lesion size of 82.7%."

> [harland2017] "the diminished sensitivity to compartment orientation was not complete in all animals"

The study did not record head-direction cells. The statement that the lesion abolishes the signal rests on the cited prior work.

3b. The statistics. n = 6 lesioned and 6 sham rats (12 rats in the analysis; 3 excluded).

> [harland2017] "maze × group interaction: F(1,10) = 13.60, p < 0.005; η2 = 0.58"

> [harland2017] "the majority of correlations between compartments were high (r ≥ 0.5; 65% for the Sham group; 63% for the LMN-lesion group)"

> [harland2017] "the majority of their correlations (82%) here were low (r ≤ 0.5). In contrast, a substantial fraction (44%) of cells in the LMN-lesioned animals showed high (r ≥ 0.5) correlations between compartments in the radial configuration."

> [harland2017] "Similar, large effect sizes were found for the Sham parallel (d = 1.08) and LMN-lesion parallel (d = 1.02) observed versus shuffled correlations."

> [harland2017] "the effect size for the LMN radial correlations (d = 0.53) was at an intermediate level between the effect size for the Sham radial correlations (d = 0.07) and those seen in the parallel maze."

(All Results.)

Value by value: 65%, 63%, t(10) = 1.06, p = 0.31, 82%, 44%, t(5.2) = 3.30, p = 0.021, F(1,10) = 13.60, p < 0.005, η2 = 0.58, d = 1.08, 1.02, 0.07, 0.53. All are verbatim in the source.

The two further statements in the same manuscript paragraph are also in the source:

> [harland2017] "Before conducting correlations, the radial configuration compartment rate maps were rotated so as to align them with their longest axis vertical and the doorway positioned to the bottom for each cell."

> [harland2017] "No directionally polarizing cues were provided within this enclosure (aside from the multi-compartment apparatus themselves)."

(STAR Methods.)

Verdict 3b: PARTLY. Every value is correct. The t-tests compare the per-animal mean correlation between groups (Figure 1C). The percentages are shares of the pooled correlations of cells active in both sessions (Figure 2A). The manuscript attaches each test to a pair of percentages. Rewording: Section 2.

### 4. grieves2016 and harland2017: is "directional information derived from self-motion" a fair summary?

> [ms:82] "where the full heading separates them well, and accounts of the compartment results credit directional information derived from self-motion \citep{grieves2016, harland2017}."

grieves2016: the three statements in item 2c. Each names self-motion together with the layout of the compartments ("and", "and/or").

harland2017: the text has 0 occurrences of "self-motion" and 0 of "path integration" outside the reference list. Its interpretation is:

> [harland2017] "directional information provided by the head direction cell system appears essential for the angular disambiguation by place cells of visually identical compartments"

(Summary.)

> [harland2017] "We hypothesize that the head direction cell system provides an invariant representation of direction across compartments, which combines with an input representing boundaries to yield place fields."

(Discussion.)

> [harland2017] "This suggests that angular integration, most likely represented in the activity of head direction cells, underlies global representations of complex space."

(Conclusions.)

Verdict: PARTLY. Both papers credit "directional information". Grieves et al. derive it from self-motion and from the shape of the environment. Harland et al. credit the head-direction cell system and name "angular integration" once. "derived from self-motion" is the authors' interpretation in neither paper without qualification. Rewording: Section 2.

### 5. whitehead1991

> [ms:69] "If the agent is also as likely to start at one position as at the other, and moves in the same way from both, no learner can separate them. This is the perceptual-aliasing problem \citep{whitehead1991}."

Source: Whitehead and Ballard (1991), Machine Learning 7:45-83. https://doi.org/10.1007/BF00058926 (publisher PDF, text layer from optical character recognition).

> [whitehead1991] "the use of deictic representations results in internal states that confuse states in the external world. We term this phenomenon perceptual aliasing"

(Section 1, Introduction.)

> [whitehead1991] "We call this overlapping between the world and the agent's internal representation perceptual aliasing."

(Section 3, "Perceptual aliasing". The sentence before it says that "a single internal state" "may represent multiple world states", and that one world state may map to several internal states.)

> [whitehead1991] "Perceptual aliasing has a devastating impact on the decision subsystem's ability to learn an adequate control policy because it causes the system to confound world states that it must necessarily distinguish in order to solve the task."

(Section 3.)

Verdict: SUPPORTED. The paper defines the term. Scope note: the definition comes from active (deictic) perception and is a many-to-many mapping. The manuscript uses the many-to-one half and extends it to whole input histories. The paper does not discuss symmetric arenas.

### 6. levenstein2024

> [ms:78] "A network can discard a signal its objective does not reward: in the predictive network we build on, whether a spatial map forms at all depends on the training objective and on the movement signals the network receives \citep{levenstein2024}."

> [ms:767] "\citet{levenstein2024} also varied the horizon, in networks that predict masked observations, and found an attractor map only when at least two steps were predicted with speed and head-direction inputs"

Verdict: ALREADY VERIFIED (`LIT_CHECK_framing2.md`, Section 2.24; v2 of the preprint, https://www.biorxiv.org/content/10.1101/2024.04.28.591528v2.full.pdf). The two quotes recorded there:

> [earlier] "Interestingly, despite the ability of all masked networks to solve the prediction task and develop spatially tuned cells, only sequential networks trained with speed and head direction (HD) formed a cognitive map (Figure 3e, f)."

> [earlier] "Specifically, an attractive manifold (low SW Dist) only emerged in networks trained to predict at least two time-steps of masked observations (Figure 3e) and the mapping to space (high sRSA) didn't emerge in one-step masked networks or in sequential networks receiving action identity or speed and angular velocity"

Both manuscript sentences match these quotes. L-shaped arena: `main_best.tex` has 0 occurrences of "L-shaped", so there is no claim to check.

### 7. jeffery2023

> [ms:83] "\citet{jeffery2023} relates repetition to the translational symmetry of the layout and the rotational asymmetry of the head-direction signal."

> [ms:1326] "The symmetry itself has been noticed before: \citet{jeffery2023} observes that repetition between same-orientation compartments ``is a translational symmetry, which echoes the translational symmetry of the environment,'' while ``the head direction signal has a rotational asymmetry.''"

Bib entry: `jeffery2023` exists. Crossref gives Jeffery, Kate J.; Phil. Trans. R. Soc. B 378(1869):20210452; DOI 10.1098/rstb.2021.0452. The entry matches. Source text: https://pmc.ncbi.nlm.nih.gov/articles/PMC9745873/

> [jeffery2023] "The repeating of place fields between one environmental sub-compartment and the next, in situations where the boxes have the same orientation in the room, is a translational symmetry, which echoes the translational symmetry of the environment itself."

(Section 2(a), Place cells.)

> [jeffery2023] "Overall, these experiments suggest that directional information is the prime symmetry-breaking cue for place cells, such that in similar environments that have the same alignment the cells will produce the same pattern, while in similar environments with different alignment they will remap."

(Section 2(a), Place cells.)

> [jeffery2023] "The activity of head direction cells on an ordinary flat surface has a continuous translational symmetry, in that the firing direction of a given neuron tends to be the same regardless of the animal's position (figure 4a)"

(Section 2(b), Head direction cells.)

> [jeffery2023] "By contrast with this translational symmetry, the head direction signal has a rotational asymmetry: that is to say, it shows only a onefold rotational symmetry, in which each tuning curve, when plotted radially in a polar plot, has to be rotated a full 360° to map to itself."

(Section 2(b), main text after Figure 4. "this translational symmetry" is the translational symmetry of head-direction firing.)

> [jeffery2023] "With head direction cells, as with place cells, it is initially the rotational asymmetry that is salient, because it imposes a polarization on an otherwise rotationally symmetric environment: this then lays the foundation for the other asymmetric signals such as the place and grid cells."

(Section 3, Discussion.)

Verdict: PARTLY.
- Supported: repetition is described as a translational symmetry that echoes the environment. Both Discussion quotes are verbatim.
- Not supported: no sentence relates place-field repetition to the rotational asymmetry of the head-direction signal. The text has 4 occurrences of "rotational asymmetry" or "rotationally asymmetric". None is in a sentence about repetition. The paper's link between repetition and direction is the "prime symmetry-breaking cue" sentence, which names directional information and not the head-direction signal. The Discussion joins two quotes from two sections with "while", which makes a contrast the source does not make.
- Rewording: Section 2.

Correction to an earlier file: `LIT_CHECK_framing2.md` 2.30 places these quotes in "Section 3(a)", "3(b)" and the "Fig. 4 legend". The sections are 2(a) and 2(b), and the "rotational asymmetry" sentence is main text.

### 8. george2021 and raju2024

> [ms:85] "Learned-map models resolve aliased views by the sequence that led to them \citep{george2021, raju2024}"

george2021: George et al. (2021), Nature Communications 12:2392. https://pmc.ncbi.nlm.nih.gov/articles/PMC8062558/

> [george2021] "Higher-order information can be recovered by cloning the state C for different contexts"

(Figure 1 legend.)

> [george2021] "Creating different clones for different temporal contexts is similar to the idea of synthetic items used to address state aliasing"

(Discussion.)

raju2024: ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.20; `LIT_CHECK_novelty.md`, A). https://pmc.ncbi.nlm.nih.gov/articles/PMC11290523/ The three Discussion quotes at line 1323 are in the earlier-session copy of the full text:

> [raju2024] "place field repetition persists in the modified layout"

> [raju2024] "the place field repetition disappeared"

> [raju2024] "an external head direction input"

> [raju2024] "A CSCG was first trained on a layout comprising two visually identical rooms in the same orientation connected by a corridor."

(Results; Fig. 4C legend; Results; Fig. 4B legend.)

Verdict: SUPPORTED. The manuscript already states that the "persists" result is a transfer test, as `LIT_CHECK_framing2.md` 2.20 required.

### 9. ravindran2004 and vanderpol2020

> [ms:86] "and symmetry-based state abstraction merges states that a symmetry maps onto one another \citep{ravindran2004, vanderpol2020}."

vanderpol2020: van der Pol et al. (2020), NeurIPS. https://arxiv.org/pdf/2006.16908

> [vanderpol2020] "MDP homomorphism is a map between MDPs, preserving the essential structure of the original MDP, while removing redundancies in the problem description, i.e., equivalent state-action pairs."

(Introduction.)

> [vanderpol2020] "class is encoded by h by mapping all equivalent state-action pairs to the same abstract state-actions."

(Figure 2 legend.)

ravindran2004: Ravindran (2004), PhD thesis, University of Massachusetts Amherst. https://www.cse.iitm.ac.in/~ravi/papers/thesis.pdf

> [ravindran2004] "pairs (s1, a1) and (s2, a2) ∈ Ψ are symmetrically equivalent if for some G ≤ AutM,"

> [ravindran2004] "The partition BG is a reward respecting SSP partition of M."

(Chapter 4; Theorem 7. PDF extraction puts spaces inside the brackets.)

Verdict: SUPPORTED. Precision note: both sources define the equivalence on state-action pairs, with a state-dependent mapping of actions. van der Pol et al. build the symmetry into the policy and value networks; they do not compute a merged state space. Bibliography defect: Section 2.

### 10. jacob2017, zhang2022, lachance2024

10a. Coexistence.

> [ms:88] "and no animal experiment can do so cleanly: a lesion removes the whole signal, changing the cues changes what the animal sees, and head-direction cells whose tuning follows the symmetry of a layout coexist in cortex with cells that break it \citep{jacob2017, zhang2022, lachance2024}."

jacob2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5274535/ (ALREADY VERIFIED, `LIT_CHECK_development_stake.md` 2.38; read again).

> [jacob2017] "we identified 96 classic HD cells (9%), each with a single tuning curve that maintained a constant direction across compartments"

> [jacob2017] "However, many neurons had two opposing head-direction tuning curves (Fig. 1b; Supplementary Fig. 3). We derived a measure of this bi-directional firing to identify 116 of these ‘bi-directional’ (BD) cells (11%)"

> [jacob2017] "BD cells were recorded simultaneously with the non-reversing HD cells"

zhang2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC9761682/

> [zhang2022] "Consistent with our hypothesis we found many neurons with tuning curve symmetries that mirrored these environment symmetries, having twofold, fourfold, or onefold symmetric tuning, respectively."

> [zhang2022] "An intermingled population of directional neurons were classic head direction cells with globally referenced directional tuning."

(Abstract.)

lachance2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC11399390/

> [lachance2024] "Despite the population shift toward bidirectionality, RSC HD cells appeared to be segregated into a unidirectional subpopulation and a bidirectional subpopulation"

(Results.)

Verdict 10a: SUPPORTED by all three sources.

10b. The axis bit.

> [ms:110] "The axis bit behaves like the bidirectional head-direction cells of retrosplenial cortex \citep{jacob2017}."

> [jacob2017] "Forty-six of the BD neurons were compartment-specific (Fig. 1b and Supplementary Fig. 3), meaning that the cells actually had uni-directional firing but this reversed each time the rat passed through the doorway, producing a bi-directional pattern overall."

> [jacob2017] "we found 70 cells that expressed a bi-directional pattern within each compartment"

> [jacob2017] "histology revealed that BD cells were recorded exclusively in the dysgranular RSC, while HD cells were distributed across both granular and dysgranular RSC"

> [jacob2017] "Interestingly, 9 BD cells recorded in an open field lost their bi-directional pattern (Supplementary Fig. 9d, e)."

Verdict 10b: PARTLY.
- Supported: 70 of 116 bidirectional cells fired in two opposite directions in each compartment. The axis bit reads the same for opposite headings, so it matches these cells.
- Not supported as written: 46 of 116 were unidirectional in each compartment. The cells were in dysgranular retrosplenial cortex only. The pattern was recorded in a twofold-symmetric apparatus, and 9 cells lost it in an open field. The axis bit is bidirectional in every arena.
- Rewording: Section 2.

10c. LaChance statistics.

> [ms:1210] "\citet{lachance2024} produce the same object more cleanly, by changing the symmetry and holding the cells fixed: duplicating a cue card so two identical cards face each other across a square makes postrhinal head-direction cells fire in two opposite directions ($n = 34$, $W = 1$, $p = 2\times10^{-10}$) and retrosplenial ones likewise ($n = 37$, $W = 111$, $p = 1\times10^{-4}$), while entorhinal head-direction cells show no detectable increase ($n = 30$, $W = 207$, $p = 0.62$, a failure to reject, on a test with no reported power, which we treat as such)."

> [ms:1580] "\citet{lachance2024} showed that two identical cue cards on opposite walls make postrhinal and retrosplenial head-direction cells bidirectional, a cortical compass invariant under a $180^\circ$ rotation."

> [lachance2024] "we duplicated a familiar landmark (cue A, a white cue card along the south wall) along the opposite wall (cue B; session order: A1, AB, A2; Fig. 4B; Supplementary Fig. 12). In this AB condition with two cues, POR HD cells (n = 34) became strongly bidirectionally tuned"

> [lachance2024] "Like POR, the overall population of RSC HD cells (n = 37) became significantly bidirectional in the AB session"

> [lachance2024] "However, unlike in POR and RSC, HD cells in MEC/PaS (n = 30) did not become bidirectional in the AB session (Fig. 4I, J; Fig. 5C)."

(Results.)

> [lachance2024] "AB vs. A1: W = 1, P = 2.33e-10"

> [lachance2024] "bidirectionality: A1 vs. AB, W = 111, P = 1.41e-4"

> [lachance2024] "Same as (C–E) but for MEC/PaS HD cells (two-sided Wilcoxon signed-rank test, W = 207, P = 0.62)."

(Figure 4 legend.)

> [lachance2024] "a second identical white cardboard sheet was placed along the north wall of the environment (cue B; AB session)"

(Methods.)

> [lachance2024] "In some animals (n = 3; all habituated to square), tetrodes were advanced beyond the ventral POR border and grid cells (n = 64) were recorded from the adjacent MEC or PaS"

(Results. Supports "in the same animals" at line 1583.)

> [lachance2024] "Interestingly, POR HD cells remained slightly bidirectional in the A2 session, though to a lesser extent than the AB session (Fig. 4D)."

(Results. Supports "hysteresis" at line 1599.)

Verdict 10c: SUPPORTED. W = 207, P = 0.62, n = 30 are verbatim. Precision note: the source group is "MEC/PaS", medial entorhinal cortex or parasubiculum. The manuscript calls these cells "entorhinal". The second-peak tests at line 1216 are also in the Figure 4 legend (W = 49, P = 3.53e-5; W = 3, P = 7.28e-11).

Zhang 2022 values used in the same Discussion section, checked in the same pass:

> [zhang2022] "48/575 cells (8.3%; mean firing rates 5.4 Hz) passed the criteria for bidirectionality"

> [zhang2022] "67/743 (9%) of cells (mean firing rates, 5.0 Hz) met the criteria for tetradirectionality"

> [zhang2022] "only 1/8 had a BD score higher than shuffle, and 3/65 cells had TD scores higher than the shuffle in both trials"

> [zhang2022] "75% maintained their four-way pattern in the first dark trial (n = 21/28)"

> [zhang2022] "a significantly higher proportion of MD cells (76%) than HD cells (9%) was found in the dysgranular RSC"

> [zhang2022] "although the preservation of a global HD signal also allows for the possibility of disambiguation"

Peak-to-trough latency (Table 3): `162.75 ± 7.99` for classic head-direction cells and `402.39 ± 13.72` for tetradirectional cells. The manuscript values 163 and 402 match.

> [zhang2022] "162.75 ± 7.99"

> [zhang2022] "402.39 ± 13.72"

### 11. wills2010

> [ms:163] "And the networks are trained once in a fixed arena: they show what experience of a symmetric world builds into a predictive map, not how a developing animal builds one, the question that the controlled-rearing studies called for by \citet{wills2010} would address."

Source: Wills, Cacucci, Burgess and O'Keefe (2010), Science 328:1573-1576. Author manuscript: https://pmc.ncbi.nlm.nih.gov/articles/PMC3543985/

> [wills2010] "Controlled rearing studies will be required to further disentangle the dependencies of these different spatial representations on each other and on experiential and innate processes."

(Main text, last paragraph but one.)

Verdict: SUPPORTED. The authors call for controlled rearing studies in these words. ALREADY VERIFIED (`LIT_CHECK_development_stake.md`, 2.10); I read the sentence again in a new fetch. Scope note: the call is about the dependence of directional, place and grid representations on each other and on experience. It does not mention symmetric environments, and the manuscript does not say that it does.

### 12. keinath2017

> [ms:1542] "Disoriented mice in a symmetric chamber adopt one of the symmetry-related orientations of their map \citep{keinath2017}, whereas our networks fold."

Source: Keinath, Julian, Epstein and Muzzio (2017), Current Biology 27:309-317. Author manuscript: https://pmc.ncbi.nlm.nih.gov/articles/PMC5296211/

> [keinath2017] "the place field of each cell either remained at the same location or rotated 180° to the geometrically-equivalent location from trial to trial, in clear contrast to the stability observed in oriented control mice (Figure S1B)"

(Results, rectangular chamber; 48 place cells, 9 mice.)

> [keinath2017] "Rather, this distribution reflects four equally likely orientations of a reliable hippocampal map (see also Figure S1D)."

(Results, square chamber.)

> [keinath2017] "Together, these results demonstrate that a reliable and coherent hippocampal map, as observed on similar timescales in oriented mice [40], is recovered following disorientation, and that this map is oriented by spatial geometry."

(Results.)

Verdict: SUPPORTED. ALREADY VERIFIED (`LIT_CHECK_development_stake.md`, 2.37; `LIT_CHECK_novelty.md`, B); read again. Three limits from the source, already recorded in the earlier file:

> [keinath2017] "the patterns of best match rotations were more similar than expected by chance for the majority (77 of 115; 67.0%) of simultaneously recorded cell pairs (p<0.01; see Experimental Procedures)"

> [keinath2017] "Moreover, 0° a nd 180° yielded the best match equally often (paired t-test: t(8)=0.9, p=0.38)."

([sic] "a nd".)

> [keinath2017] "A visual cue that had been previously shown to be discriminable to both oriented and disoriented mice was present along one wall [6]."

The symmetry is that of the chamber shape. A polarising visual cue was present, and the map did not follow it. "Equally often" is a non-significant difference.

### 13. calton2003

> [ms:1177] "Yet anterodorsal and postsubicular lesions in a cylinder degrade place fields, lowering spatial coherence and information content and, after postsubicular lesions, leaving fields unstable from session to session; field number ($1.29$ to $1.53$), size and in-field rate do not change significantly, and no field multiplies \citep{calton2003}."

> [ms:1178] "Calton et al.\ recorded in a cylinder whose inside was ``featureless, except for a white card occupying $\sim 100^\circ$ of arc'', a polarising landmark at a definite bearing, which breaks the rotational symmetry."

> [ms:1413] "The same lesion \emph{raises} in-field directional information ($0.25 \to 0.48$ bits per spike)"

Source: Calton, Stackman, Goodridge, Archey, Dudchenko and Taube (2003), J. Neurosci. 23:9719-9731. https://pmc.ncbi.nlm.nih.gov/articles/PMC6740880/ (607 cells from 28 animals; place cells: 45 control, 17 anterodorsal-lesion, 32 postsubiculum-lesion in Table 2.)

> [calton2003] "The inside of the enclosure was featureless, except for a white card occupying ∼100° of arc attached to the wall."

(Materials and Methods.)

> [calton2003] "For some cells, there was more than one contiguous area that qualified as a place field. For these cells, the largest place field was used for the analyses. There was no notable difference between groups in terms of the frequency of finding cells with multiple place fields (F(2,91) = 1.58; p > 0.05); the mean number of place fields per cell was 1.29 ± 0.08, 1.53 ± 0.19, and 1.53 ± 0.13 for control, ADN-lesioned, and PoS-lesioned animals, respectively."

(Materials and Methods, Data analysis.)

> [calton2003] "Cells from animals with lesions did not differ significantly from those of control animals on measures of place-field size, mean overall firing rate, mean infield firing rate, maximum infield firing rate, and sparsity."

(Results.)

> [calton2003] "Although place cells from lesioned animals did not differ from controls on many place-field characteristics, such as place-field size and infield firing rate, the signal was significantly degraded with respect to measures of outfield firing rate, spatial coherence, and information content."

> [calton2003] "Rotation of the landmark cue showed that place fields from PoS-lesioned animals were not controlled by the cue and shifted unpredictably between sessions."

(Abstract.)

Table 2, row "Directional information content (bits/spike)": 0.25 ± 0.03 (control), 0.48 ± 0.10 (anterodorsal lesion), 0.48 ± 0.08 (postsubiculum lesion); both lesion values carry the p < 0.05 mark.

> [calton2003] "Without an intact HD system, the convergence of directionally dependent sensory information onto the place cell system could result in “directional fragmentation” of the place field"

(Discussion. Supports the "directional fragmentation" quote at line 1418.)

Verdict: SUPPORTED for every number in the paragraph at line 1177 and in the two Calton rows of Table `tab:bio` (1.29, 1.53, 0.25, 0.48, the cue-card quote). Two notes:
- Spatial information content. The abstract says it was significantly degraded. The Results say less:

> [calton2003] "Spatial information content was noticeably lower in both lesioned groups, with the difference between control and PoS-lesioned animals being significant when tested as a planned comparison, but the omnibus F test of these differences failed to reach significance (F(2,91) = 2.04; p > 0.05)."

- "no field multiplies" (line 1177) and "found no multiplication of fields" (line 1593) restate a non-significant difference (p > 0.05). The mean count is higher in both lesion groups (1.53 against 1.29).

PARTLY for the Outlook sentence:

> [ms:1592] "and the lesioned single-cue square is \citet{calton2003}, who found no multiplication of fields because a cue-controlled arena has no symmetry to fold onto."

The arena was a cylinder (76 cm diameter), not a square. Rewording: Section 2.

Process note: my first search pass missed the field-count sentence, because the output line was cut before the match. A second pass with context extraction found it. The separate-context verifier found it independently.

### 14. fuhs2005

> [ms:1063] "\citet{fuhs2005} ran rats between two identical boxes in a curtained enclosure, counterbalanced within animals on the same days: side by side (a translation), or abutted after rotating each by $90^\circ$ in opposite senses so their orientations differed by $180^\circ$ (a rotation)."

> [ms:1067] "Under translation there was no remapping: the median between-box correlation was $0.71$, identical to the within-box $0.71$ ($p > 0.5$), present already in the first two days. Under rotation the maps separated completely (median between-box correlation $0.06$, indistinguishable from complete remapping)."

> [ms:1435] "Two visually identical boxes, walked between, are not distinguished when related by a translation and remap completely when related by a $180^\circ$ rotation"

Source: Fuhs, VanRhoads, Casale, McNaughton and Touretzky (2005), J. Neurophysiol. 94:2603-2616. The publisher page returned HTTP 403. Full text read from the Internet Archive snapshot of the publisher page: http://web.archive.org/web/20080725213148/http://jn.physiology.org/cgi/content/full/94/4/2603 . Abstract also read at https://pubmed.ncbi.nlm.nih.gov/15958602/ . n = 3 rats.

> [fuhs2005] "there was no evidence for remapping between boxes in the corresponding condition in this study"

> [fuhs2005] "The median correlation values of the same box (SA1 x SA2) and different box (SA x SB) distributions were both 0.71. Post hoc comparisons between same box and different box correlations revealed no significant difference (P > 0.5)."

> [fuhs2005] "OA x OB After Remap distribution (median correlation 0.06)"

> [fuhs2005] "All three rats eventually exhibited different maps in the two boxes when their orientations were 180° apart. For rats 2 and 3, however, this result did not emerge until the second or third box B visit, respectively."

> [fuhs2005] "Linear path integration appears easily overridden by visual landmarks, whereas angular path integration is more sensitive to cue discordance."

> [fuhs2005] "it cannot be explained as a direct consequence of a sensory manipulation"

> [fuhs2005] "Fields in box B were rotated 180° before correlations were calculated."

> [fuhs2005] "Distally, black curtains devoid of cues encircled the boxes."

(Results; Results; Results; Discussion; Discussion; Discussion; Methods; Methods.)

Verdict: SUPPORTED. The values 0.71, 0.71, P > 0.5 and 0.06, both quotes, the delay in two of three rats, and the 180°-rotated copy before remapping are in the source. One context note for "present already in the first two days":

> [fuhs2005] "our rats had already undergone 16–23 days of trials in the same-orientation configuration"

The authors examined the first 2 days of that exposure separately and report no partial remapping there.

### 15. The theory citations in "Relation to other models of the spatial code" (line 1319 to line 1323)

15a. stachenfeld2017.

> [ms:1318] "The successor representation \citep{stachenfeld2017, momennejad2017successor} is predictive, but over a state space that is supplied rather than inferred from aliased observations, so whether two symmetric compartments are one state or two is an assumption, not a result."

Preprint: ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.23; https://www.biorxiv.org/content/10.1101/097170v1.full.pdf).

> [earlier] "Corresponding states in the different rooms were mapped to the same index in the adjacency matrix to simulate local state aliasing as the initial condition."

Journal version (Nature Neuroscience 20:1643-1653, https://doi.org/10.1038/nn.4650): Europe PMC lists no open copy. An earlier session left a copy of the journal PDF at `/tmp/litfind/stachenfeld2017_nn.pdf`. Its download address is not recorded. It contains:

> [stachenfeld2017] "Although the SR can be applied to arbitrary state spaces, we focus here on spatial domains where states index locations."

> [stachenfeld2017] "We simulated this experiment by initializing grid fields to a local eigenvector model, in which the animal has not yet learned how the compartments fit together. After the SR eigenvectors have been learned, we relax the constraint that representations be the same in both rooms and let the model learn eigenvectors and the SR for the full environment."

Verdict: SUPPORTED. The states are given as locations, and the repetition across rooms is a constraint that the modeller sets and then removes.

15b. givan2003.

> [ms:1323] "The half-turn is a symmetry of that process under every encoding, so a label taken from it, such as a symmetry-induced homomorphism \citep{givan2003, ravindran2004, vanderpol2020}, would predict a fold under \textit{full} and \textit{parity} as well, which the data reject."

Source: Givan, Dean and Greig (2003), Artificial Intelligence 147:163-223. Author copy: https://engineering.purdue.edu/~givan/papers/mm.pdf

> [givan2003] "The coarsest bisimulation (stochastic bisimilarity) gives the smallest model, which we call the “minimal model” of the"

Counts in the 62-page text: "homomorph" 0 hits. "symmetr" 13 hits, all "reflexive symmetric transitive closure" or proof phrasing. No symmetry group, automorphism or orbit.

Verdict: PARTLY. The paper defines stochastic bisimulation and the minimal model. It does not define or use a symmetry-induced homomorphism. That term belongs to `ravindran2004` and `vanderpol2020`. Rewording: Section 2.

15c. li2006.

> [ms:1323] "Recurrent networks trained to predict their next observation approximate them \citep{zhang2019causal}, and histories in one causal state are bisimilar \citep{ferns2004, zhang2019causal}, so the folded code is the coarsest abstraction that preserves the agent's future observations \citep{li2006}."

Source: Li, Walsh and Littman (2006), ISAIM. http://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf

> [li2006] "bisimulation is essentially a type of abstraction that preserves the one-step model of an MDP (i.e., the transition and reward functions)"

> [li2006] "Intuitively, φmodel preserves the one-step model (e.g., bisimulation [11])"

Verdict: PARTLY.
- Supported: the term "abstraction" and the model-irrelevance abstraction, which preserves transitions and rewards of a fully observed decision process.
- Not supported: "the coarsest abstraction that preserves the agent's future observations". The paper has no statement about observations, histories or partially observable problems. In its Theorem 2 ordering, the model-irrelevance abstraction is the finest of the five abstractions, not the coarsest.
- The "coarsest" statement is in `shalizi2001computational` and `zhang2019causal` (15d, 15e). Rewording: Section 2.
- The fetched PDF has 6 pages. I did not check the bib page range 531 to 539.

15d. shalizi2001computational.

> [ms:1323] "The right objects are the causal states of the observation process, the coarsest partition of histories that preserves their predicted futures \citep{shalizi2001computational}."

Source: Shalizi and Crutchfield (2001), J. Stat. Phys. 104. https://arxiv.org/pdf/cond-mat/9907176 . Definition recorded in `LIT_CHECK_framing2.md` 2.17:

> [earlier] "we could define an equivalence relation ∼ǫ such that two histories are equivalent if and only if they have the same conditional distribution of futures, and then define causal states as the equivalence classes generated by ∼ǫ ."

New in this check:

> [shalizi2001] "Theorem 2 (Causal States Are Minimal)"

> [shalizi2001] "we have also shown that causal states are minimal sufficient statistics"

Lemma 7 (Refinement Lemma) states that each state of a rival partition with the same predictive power lies inside one causal state, up to a set of measure 0. So the causal states are the coarsest such partition.

Verdict: SUPPORTED. Scope note: the paper treats a process with no inputs. The manuscript's process has action inputs.

15e. zhang2019causal. ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.15); read again. https://arxiv.org/pdf/1906.10437

> [zhang2019] "are the coarsest partition of the joint history of actions and observations in partially-observable Markov decision processes (POMDP). Our method learns approximate causal state representations from RNNs trained to predict subsequent observations given the history."

> [zhang2019] "Theorem 1 (Causal States are Bisimilar) If two observation sequences belong to the same causal state as per Theorem 1, they are also bisimilar as per Theorem 4."

Verdict: SUPPORTED, with the two caveats in the earlier file. The training also uses a reward loss. The theorem runs in one direction, with the reward folded into the observation.

15f. nguyen2023equivariant, Lemma 1.

> [ms:304] "The argument is the belief invariance of group-invariant partially observable processes \citep[][Lemma~1]{nguyen2023equivariant}, specialised to a group under which every input is unchanged."

> [ms:1321] "Under $G$-equivariance, with a $G$-invariant prior and a policy measurable with respect to the aliased belief, the agent's belief process descends to a Markov process on $X/G$, because $G$-related states are belief-indistinguishable \citep[][Lemma~1]{nguyen2023equivariant}."

Source: https://arxiv.org/pdf/2408.14336 (Appendix B).

> [nguyen2023] "Lemma 1. The belief function of a group-invariant POMDP (as defined by Definition 1) is group-invariant, Pr(gs | gh) = Pr(s | h) ."

Verdict: SUPPORTED. ALREADY VERIFIED (`LIT_CHECK_framing2.md`, 2.12); read again. The lemma gives Pr(gs | gh) = Pr(s | h). "Belief-indistinguishable" needs gh = h, which line 304 states. The "Markov process on X/G" step is the manuscript's own and is not in the lemma.

---

## 4. Findings outside the 15 items (seen in the same sources; not requested)

1. Line 1176, harland2017. The manuscript says lesioned place cells "were less sparse ($0.32$ to $0.37$)" and gives spatial information in "bits per spike". The source wording is the opposite word, and the unit is abbreviated:

> [harland2017] "lower spatial information (LMN: mean 1.05 b/s, SEM: 0.044; Sham: mean: 1.29 b/s, SEM: 0.041; F(1,10) = 20.32, p < 0.002; η2 = 0.67), higher sparsity (LMN: mean 0.37, SEM: 0.012; Sham: mean: 0.32, SEM: 0.009; F(1,10) = 16.95, p < 0.005; η2 = 0.63)"

   The numbers are correct. Use the source's words: "had higher sparsity ($0.32$ to $0.37$)". The text I fetched does not expand "b/s".
2. Lines 1214, 1293 and 1584, lachance2024. "entorhinal head-direction cells" are "MEC/PaS" cells in the source (medial entorhinal cortex or parasubiculum).
3. Lines 1295 and 1612, lachance2024. The manuscript says the authors name a discriminating shape "as necessary future work". The one sentence I found with "future experiments" is about a different question:

> [lachance2024] "future experiments in more complex environments (e.g., trapezoid or asymmetric triangle) will be necessary to determine if POR EB cells are truly computing the environment centroid or if they more closely follow some other global boundary-encoding framework"

   It concerns egocentric-bearing cells and the centroid, not head-direction cells and symmetry.
4. Line 1569, stachenfeld2017. The paper is cited for "a single domain-general objective, predict the next observation". The successor representation predicts future state occupancy from a given state space. It is not a next-observation predictor.
5. Line 1040. "\citet{grieves2016} then ran the same four compartments" follows the Spiers sentence. Grieves et al. used their own apparatus (35 × 40 cm compartments; Spiers et al.: 40 × 30 cm). "the same" is true only within Grieves et al.
6. Line 1093. The lesions in Harland et al. caused 62.7% to 100% cell loss in the nuclei (mean 82.7%), and the authors report a trend with lesion size:

> [harland2017] "In part, this could reflect variability in LMN-lesion size, as animals with larger lesions tended to show more place field repetition in the radial compartments."

7. `LIT_CHECK_framing2.md` 2.30 gives wrong section labels for the Jeffery quotes (item 7).
8. Bib: `george2021` has no DOI (10.1038/s41467-021-22559-5). `shalizi2001computational` has no page range.

---

## 5. Findings in the `scientific-manuscript-verification` schema (citation auditor)

No citation contradicts its sentence, so there is no BLOCKER. MAJOR means the citation does not support a sub-claim as worded. MINOR means a wording or precision defect.

```json
[
 {"id":"CIT-001","module":"citation-auditor","severity":"MAJOR","location":{"line":1043,"object":"cite:grieves2016"},"rule":"citation-supports-sentence","message":"Quoted attribution stops before the second cause the authors name (overall shape of the environment). Same truncation at line 82 and line 1394.","auto_fixable":false},
 {"id":"CIT-002","module":"citation-auditor","severity":"MAJOR","location":{"line":82,"object":"cite:harland2017"},"rule":"citation-supports-sentence","message":"Harland et al. credit the head-direction cell system; 'self-motion' has 0 occurrences in the text.","auto_fixable":false},
 {"id":"CIT-003","module":"citation-auditor","severity":"MINOR","location":{"line":1096,"object":"cite:harland2017"},"rule":"statistical-interpretation","message":"Two t-tests on per-animal mean correlations are attached to percentages of pooled correlations.","auto_fixable":false},
 {"id":"CIT-004","module":"citation-auditor","severity":"MAJOR","location":{"line":83,"object":"cite:jeffery2023"},"rule":"citation-supports-sentence","message":"No sentence relates repetition to the rotational asymmetry of the head-direction signal; line 1326 joins two quotes from two sections with 'while'.","auto_fixable":false},
 {"id":"CIT-005","module":"citation-auditor","severity":"MINOR","location":{"line":110,"object":"cite:jacob2017"},"rule":"citation-supports-sentence","message":"Analogy holds for 70 of 116 bidirectional cells, in dysgranular cortex, in a twofold-symmetric apparatus.","auto_fixable":false},
 {"id":"CIT-006","module":"citation-auditor","severity":"MINOR","location":{"line":1592,"object":"cite:calton2003"},"rule":"citation-supports-sentence","message":"Arena was a cylinder, not a square; 'no multiplication of fields' restates a non-significant difference (1.29 vs 1.53).","auto_fixable":false},
 {"id":"CIT-007","module":"citation-auditor","severity":"MAJOR","location":{"line":1323,"object":"cite:givan2003"},"rule":"citation-supports-sentence","message":"Cited for 'symmetry-induced homomorphism'; the paper defines stochastic bisimulation and has 0 hits for 'homomorph'.","auto_fixable":false},
 {"id":"CIT-008","module":"citation-auditor","severity":"MAJOR","location":{"line":1323,"object":"cite:li2006"},"rule":"citation-supports-sentence","message":"Cited for 'coarsest abstraction that preserves future observations'; the paper treats fully observed decision processes and has no such statement.","auto_fixable":false},
 {"id":"CIT-009","module":"citation-auditor","severity":"MINOR","location":{"object":"bib:ravindran2004"},"rule":"bibliography-record","message":"Single-author thesis listed with two authors, as @article.","auto_fixable":false}
]
```

---

## 6. Fetch log

All requests on 2026-10-04. Local copies are in `/tmp/citecheck/` and are not kept in the repository.

| Key | Source address | Result | Local file |
|---|---|---|---|
| harland2017 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5607353/fullTextXML | 200 | `PMC5607353.txt` |
| jeffery2023 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9745873/fullTextXML | 200 | `PMC9745873.txt` |
| jacob2017 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5274535/fullTextXML | 200 | `PMC5274535.txt` |
| zhang2022 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9761682/fullTextXML | 200 | `PMC9761682.txt` |
| lachance2024 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11399390/fullTextXML | 200 | `PMC11399390.txt` |
| spiers2015 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4400414/fullTextXML | 200 | `PMC4400414.txt` |
| grieves2016 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4745022/fullTextXML | 200 | `PMC4745022.txt` |
| george2021 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8062558/fullTextXML | 200 | `PMC8062558.txt` |
| wills2010 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3543985/fullTextXML | 500 | none |
| wills2010 | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=3543985&rettype=xml | 200 | `PMC3543985.txt` |
| keinath2017 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5296211/fullTextXML | 500 | none |
| keinath2017 | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=5296211&rettype=xml | 200 | `PMC5296211.txt` |
| calton2003 | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6740880/fullTextXML | 500 | none |
| calton2003 | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=6740880&rettype=xml | 200, abstract only | `PMC6740880.txt` |
| calton2003 | https://pmc.ncbi.nlm.nih.gov/articles/PMC6740880/ | 200, full text | `calton2003.txt` |
| calton2003 | https://www.jneurosci.org/content/23/30/9719.full and `.full.pdf` | 403 | none |
| fuhs2005 | https://journals.physiology.org/doi/full/10.1152/jn.00132.2005 (also `/doi/pdf/`, `/doi/epdf/`) | 403 | none |
| fuhs2005 | https://www.cs.cmu.edu/~dst/pubs/ | 200, no copy of the paper | none |
| fuhs2005 | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=15958602&rettype=abstract&retmode=text | 200, abstract | `fuhs2_73b927.out` |
| fuhs2005 | https://archive.org/wayback/available?url=jn.physiology.org/cgi/content/full/94/4/2603 | 200 | none |
| fuhs2005 | http://web.archive.org/web/20080725213148/http://jn.physiology.org/cgi/content/full/94/4/2603 | 200, full text | `fuhs2005.txt` |
| fuhs2005 | https://api.semanticscholar.org/graph/v1/paper/DOI:10.1152/jn.00132.2005 | 200, metadata | none |
| fuhs2005 | https://api.unpaywall.org/v2/10.1152/jn.00132.2005 | 200, "closed" | none |
| whitehead1991 | https://link.springer.com/content/pdf/10.1007/BF00058926.pdf | `curl`: challenge page. WebFetch: PDF, 2.3 MB | `whitehead1991.pdf`, `whitehead1991.txt` |
| whitehead1991 | https://api.crossref.org/works?query.bibliographic=... ; https://api.openalex.org/works/doi:10.1007/BF00058926 | 200, metadata, no abstract | none |
| givan2003 | https://engineering.purdue.edu/~givan/papers/mm.pdf | 200 | `givan2003.txt` |
| li2006 | http://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf | 200 | `li2006_raw.txt` |
| shalizi2001 | https://arxiv.org/pdf/cond-mat/9907176 | 200 | `shalizi2001.txt` |
| zhang2019 | https://arxiv.org/pdf/1906.10437 | 200 | `zhang2019.txt` |
| nguyen2023 | https://arxiv.org/pdf/2408.14336 | 200 | `nguyen2023.txt` |
| vanderpol2020 | https://arxiv.org/pdf/2006.16908 | 200 | `vdp2020.txt` |
| ravindran2004 | https://www.cse.iitm.ac.in/~ravi/papers/thesis.pdf | 200 | `ravindran2004.txt` |
| raju2024 | not fetched; earlier-session copy of PMC11290523 | n/a | `/tmp/PMC11290523.txt` |
| stachenfeld2017 | not fetched; earlier-session copy of the journal PDF | n/a | `/tmp/litfind/stachenfeld2017_nn.raw.txt` |
| levenstein2024 | not fetched; quotes from `LIT_CHECK_framing2.md` 2.24 | n/a | none |
| record checks | https://api.crossref.org/works/{DOI} for 8 DOIs; https://www.ebi.ac.uk/europepmc/webservices/rest/search for 6 DOIs | 200 | none |

One web search ran (query: the Fuhs 2005 title plus "pdf"). It returned the publisher and PubMed links only.

Error to report: the Unpaywall request carried the user's e-mail address as the `email` parameter that the service requires. That was my error. The address went to one service, in one request.

---

## 7. Counts and limits

Counts: `/tmp/citecheck/check_md.py` computes the counts from this file and writes them in the last lines of this section.

Separate-context check: one verifier agent received six neutral questions and the source files for calton2003, harland2017, grieves2016, givan2003, li2006 and jeffery2023. It did not see this file or my verdicts. Its answers agree with items 2c, 3b, 7, 13, 15b and 15c. I confirmed three quotes from its report by substring.

Limits:
- The verdicts on "fair summary" (items 4, 7, 10b) are my reading of the quoted sentences. A quote check cannot settle them.
- fuhs2005: the full text is a 2008 archive snapshot of the publisher's page, not the current publisher page.
- whitehead1991: the PDF text layer comes from optical character recognition. The abstract has recognition errors, so I quoted Sections 1 and 3.
- stachenfeld2017: the journal PDF is an earlier-session copy with no recorded download address.
- levenstein2024: I did not fetch the preprint again and did not check for a later version.
- harland2017: I did not open the supplementary figures.
- I did not check `blair1999`, `bassett2007`, `smith2019`, `ferns2004`, `momennejad2017successor`, `whittington2020tolman`, `julian2018` or `skaggs1998`. They are outside the 15 items.

<!-- counts:start -->
- Sources in the fetch log: 23. Read as full text from a fetch in this session: 20. Not fetched again: 3 (raju2024, stachenfeld2017, levenstein2024).
- Verdict rows in Section 1: 25. Rows with a PARTLY verdict: 8 (2c, 3b, 4, 7, 10b, 13, 15b, 15c).
- Source quotes checked: 111. Found by exact match: 106. Found only after removal of PDF line-break hyphens: 5. Not found: 0.
- Manuscript sentences checked against `main_best.tex` at the stated line: 33. Matched: 33. Not matched: 0.
- Quotes carried from earlier files and not checked again: 4.
<!-- counts:end -->
