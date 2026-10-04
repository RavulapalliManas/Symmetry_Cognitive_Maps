# Literature check: are the three candidate contributions new? (2026-10-03)

Method: verified-research in-session fallback (user did not start /deep-research). Three parallel
finder subagents, one per candidate; each returns URL + exact quote + the claim the quote supports.
Load-bearing quotes are spot-checked against the primary source before they enter any text.

## Candidates (stated operationally, no framing)
A. Matched-information dissociation. Two heading encodings carry the same number of bits (one bit
   each). One is invariant under the arena's 180-degree rotation, the other is not. The learned
   spatial code folds (partners indistinguishable) under the invariant one only. Claim to check:
   has a model or theory shown that whether self-motion/heading input disambiguates repeated or
   symmetric environments depends on how the input transforms under the symmetry (rotation vs
   translation), with information content matched?
B. Group-specific floors. In a 4-fold symmetric arena, a code with no heading folds onto the C4
   quotient (4-way phase at 1/4), a code with axis heading folds only onto C2 (4-way phase at 1/2).
   Claim to check: has anyone predicted or measured that a learned or neural spatial code collapses
   onto exactly the quotient by the subgroup under which its inputs are invariant?
C. Transient room memory on entry. In two identical rooms related by translation, room identity is
   decodable only in the first few steps after entering a room (0.63), then falls to chance.
   Claim to check: has this been reported in rodents (place cells in identical/multicompartment
   environments discriminating rooms transiently after entry, or depending on the path taken in),
   or in models?

## Sufficient answer
For each candidate: the closest prior work (author, year, link, exact quote), and a verdict:
NEW / PARTLY KNOWN (what is known, what is not) / KNOWN. UNVERIFIED stays its own category.

## Results
(filled from the subagent reports after spot checks)

### A. Matched-information dissociation -- PARTLY KNOWN (finder report 2026-10-03; spot checks below)
Known:
- Grieves et al. 2016, Hippocampus, https://europepmc.org/articles/PMC4745022 -- repetition in parallel,
  not radial, compartments; AND behaviour: "Learning of the odor‐location task in the parallel
  compartments was significantly impaired relative to learning in the radially arranged
  compartments." [SPOT-CHECKED verbatim in full text, /tmp/grieves2016.txt]. HD mechanism stated as
  speculation. => behavioural counterpart of our C2 TD result.
- Harland et al. 2017, Curr Biol, https://pmc.ncbi.nlm.nih.gov/articles/PMC5607353/ -- HD lesions give
  repetition in both arrangements; "the head direction cell system provides an invariant
  representation of direction across compartments" [finder quote; not yet spot-checked].
- Fuhs et al. 2005, J Neurophysiol, https://doi.org/10.1152/jn.00132.2005 -- remapping between boxes
  rotated 180 degrees, not between same-orientation boxes [abstract only].
- Grieves, Duvelle & Dudchenko 2018, BVC model of repetition, https://discovery.ucl.ac.uk/id/eprint/10046414/
  -- allocentric BVC frame explains parallel vs radial; no alternative heading signals compared.
- Raju et al. 2024, Sci Adv, https://europepmc.org/articles/PMC11290523 -- CLOSEST PRECEDENT:
  "in the absence of an external “compass,” we observe that place field repetition persists in the
  modified layout, even after the introduction of an asymmetric connection between the two rooms."
  and "If the sensory input to CSCG is augmented with an external head direction input, then the
  different orientation setting results in unique place fields in CSCGs" [both SPOT-CHECKED verbatim,
  /tmp/PMC11290523.txt]. Adds information; does not match it; no invariance/equivariance framing.
- Theory: Nguyen et al. 2023 Lemma 1 (belief invariance under a joint group action); van der Pol et
  al. 2020 (MDP homomorphisms merge state-action pairs). Neither applied to place-field repetition.
NOT FOUND (searches listed in finder report): a general statement that the outcome depends on how the
self-motion signal transforms under the arena's group; an information-matched contrast with opposite
outcomes. Not opened: TEM (Whittington 2020), Ravindran & Barto. Verdict wording for the paper:
"the information-matched invariant/equivariant contrast, and its group-specific prediction, are ours;
the parallel/radial phenomenon, the HD-lesion result and the CSCG compass result are not."

### C. Transient room memory on entry -- PARTLY KNOWN (finder report 2026-10-03; spot checks below)
Known:
- Coding of where the animal came from: Frank, Brown & Wilson 2000; Wood et al. 2000; Ferbinteanu &
  Shapiro 2003; Tanila 1999 (two identical boxes) [finder quotes, abstracts only, not spot-checked].
- Keinath, Nieto-Posadas, Robinson & Brandon 2020, Nat Commun, https://doi.org/10.1038/s41467-020-16825-1
  (MICE; one compartment, two entryways) -- CLOSEST MATCH, and it points the OTHER way on time course:
  "In both CA1 and CA3, only segmentation by the most recent entryway yielded reliable
  representation." / "reliable remapping was observed when including only data recorded at least 5 s
  since entering the compartment in both CA1 and CA3" / "The magnitude of remapping was negatively
  correlated with the distance to the nearest entryway in CA1 (Pearson’s correlation, r = −0.279,
  p = 4.920e–4) but not CA3" [all three SPOT-CHECKED verbatim, /tmp/keinath.txt = PMC7296021].
- Repetition across identical compartments: Spiers 2015 ("high degree of spatial repetition with a
  slight degree of rate-based discrimination"); Fuhs 2005 (same orientation); Carpenter 2015 (early
  sessions) [Carpenter quote VERIFIED 2026-10-03 in round 2: Summary sentences 5-6, /tmp/genlit/carpenter2015.txt].
- Skaggs & McNaughton 1998: a first-visit transient appeared only after the start box was switched
  [abstract only].
- Models: Baumann & Mallot (gateway-triggered remapping, held for the whole visit); Raju 2024 (CSCG,
  repetition; no entry transient) [finder quotes, not spot-checked].
NOT FOUND: room identity readable only briefly after entry and then fading to repetition within one
visit, in animals or models. Implication for the paper: our model PREDICTS decay within ~10 steps;
the closest animal data (Keinath 2020, mice, different layout) show an entry code that PERSISTS
>= 5 s. State it as a model prediction that differs from the nearest data, not as a match. Steps are
not calibrated to seconds in this model, so no time-scale comparison is possible.

### B. Group-specific floors -- PARTLY KNOWN (finder report 2026-10-03; spot checks below)
Known:
- Keinath, Julian, Epstein & Muzzio 2017, Curr Biol (NOT Hippocampus), https://pmc.ncbi.nlm.nih.gov/articles/PMC5296211/
  (disoriented MICE, CA1): rectangle: "geometrically consistent rotations by 0° or 180° yielded the
  best match more often than geometrically inconsistent rotations by 90° or 270° (paired t-tes t:
  t(8)=4.0, p=0.004), mirroring the rotational symmetry of the rectangular chamber"; square: "This
  distribution did not differ from chance, mirroring the rotational symmetry of the square chamber";
  triangle: "Only a rotation of 0° yielded the best match more often than chance" [all SPOT-CHECKED,
  /tmp/keinath2017.html]. The square "also contained a discriminable visual cue along one wall that
  uniquely specified orientations" [SPOT-CHECKED]. => the map's per-trial orientation spreads over the
  chamber's rotation group: ANCHORING per trial, group-structured across trials. Our networks FOLD
  within a trial instead. Same group structure, different expression.
- Cheng 1986 / Margules & Gallistel 1988 via Cheng's chapter (/tmp/asc.txt) [SPOT-CHECKED]: "Each rat
  made a significant number of rotational errors. The advantage of correct choices over rotational
  errors (not statistically significant in any rat) is attributed to the fact that the rats were not
  disoriented during the delay." With disorientation (Margules & Gallistel 1988): "The rats then make
  approximately equal numbers of correct choices and rotational errors." Exact Cheng 1986 percentages
  NOT obtained (paywall). Reviews disagree on whether the 1986 rats were disoriented (finder).
- Harland 2017 (HD lesion widens the confusion set to rotated compartments); Zhang, Grieves & Jeffery
  2022 (retrosplenial tuning with 2-, 4-, 1-fold symmetry matching the environment); Sharp 1990 (13 of
  18 cells break 2-fold symmetry); Cheng, Overington & Jeffery 2024 ("no place cells rotated their
  place fields") [finder quotes, not spot-checked].
- Theory: Kaba & Ravanbakhsh 2023, Curie's principle (stabilizer of output contains stabilizer of
  input) [read via summarizer only: UNVERIFIED wording].
NOT FOUND: a prediction or measurement that a learned code's confusion set equals the orbit under the
exact invariance subgroup of each input, graded by the heading input within one arena; any "orbit
phase" decoding; causal states applied to navigation symmetry (searches in finder report).

## Summary verdicts (2026-10-03)
A PARTLY KNOWN: ours = information-matched invariant/equivariant contrast + group-graded prediction.
B PARTLY KNOWN: ours = confusion set equals the orbit of each input's invariance subgroup, graded
  within one arena; animals show the same group structure but by per-trial anchoring, not folding.
C PARTLY KNOWN: entry-memory decay NOT FOUND in animals; nearest mouse data (Keinath 2020) persist
  >= 5 s. Present as a differing model prediction.
