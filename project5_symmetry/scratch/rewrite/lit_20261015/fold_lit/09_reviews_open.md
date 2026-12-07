# Open questions named in reviews and perspectives (2018-2026)

Status: partial. Two sources were read as verbatim PDF text. Two were read as HTML or bioRxiv text through a fetch-and-extract step. Two primary reviews were not reachable. Search covered a few 2023-2026 venues only.

## Sources

| ID | Source | URL | How read |
|---|---|---|---|
| W22 | Whittington, McCaffary, Bakermans, Behrens. How to build a cognitive map. Nat Rev Neurosci 2022, DOI 10.1038/s41593-022-01153-y | https://arxiv.org/html/2202.01682 | Fetch-extract (arXiv HTML, preprint text; 100000 of 140088 chars read) |
| B18 | Behrens et al. What is a cognitive map? Neuron 2018, DOI 10.1016/j.neuron.2018.10.002 | https://www.biorxiv.org/content/10.1101/365593v1.full | Fetch-extract (bioRxiv preprint text; Neuron version not read) |
| M24 | Momennejad. Memory and Planning in Brains and Machines: Multiscale Predictive Representations (book chapter) | https://arxiv.org/pdf/2401.09491 | Verbatim (pdftotext at /tmp/fold_lit/09_momennejad_chapter.txt) |
| FV26 | Fernandez Velasco, Coutrot, Spiers. Human Navigation Behaviour and Brain Dynamics in Real-world Contexts (review) | https://arxiv.org/pdf/2603.11347 | Verbatim (pdftotext at /tmp/fold_lit/09_fernandez_velasco_2026.txt) |

Not read: Peer, Brunec, Newcombe, Epstein 2021 (https://pmc.ncbi.nlm.nih.gov/articles/PMC7746605 returned a reCAPTCHA page). Momennejad 2020 and Sanders and Gershman reviews (search found no match). Nat Neurosci, Neuron, TINS, and Curr Opin Neurobiol 2023-2026 (one search, no matching review found). Bellmund 2018 (not searched).

## SUPPORTED: quotes checked against verbatim text

Generalization and transfer
- M24, section 4 on SR and deep SR, https://arxiv.org/pdf/2401.09491: "A standing challenge in this area and for future studies involves the observed dichotomy between the learning rules in deep SR, or deep successor feature agents, and the emergent structure of learned representations."
- M24, same section: "Future studies are required to better understand efficient and optimal learning and use of SR and deep SR in hierarchical learning and problem solving."

Replay
- M24, section on replay priority (PARSR): "Future research is required in this area to better elucidate the usefulness of these different approaches."
- M24, section on fast replay in study design, https://arxiv.org/pdf/2401.09491: "the feasibility and reliability of this approach for other study designs that may require longer learning and relearning phases as well as rest periods remains to be established."

Ecological and naturalistic environments
- FV26, Conclusion, https://arxiv.org/pdf/2603.11347: "There are also many gaps, both methodologically and in terms of the varieties of real-world behaviour."
- FV26, Conclusion: "Existing research does not capture the wide range of environments that humans navigate (e.g. few to none experiments at sea), or the cultural diversity of wayfinding techniques [7]."
- FV26, Real-world testing section: "A key question with the development of testing environments is: does it predict navigation in the real-world?"
- FV26, Real-world testing section: "While ecological validity might hold for younger participants it is unclear that testing older participants who are less familiar with VR would produce a similar pattern."

Note: section headings for M24 are from the chapter's numbered structure as read in the extract. The exact heading strings were not separately checked.

## UNVERIFIED: wording returned by fetch-and-extract, not checked against raw text

Generalization, abstraction, and transfer
- W22, Box 2 "Building latent state representations from sequences", https://arxiv.org/html/2202.01682: "By contrast, CSCG has to learn each map de novo and cannot benefit from having learnt similar maps before."
- W22, "The cognitive mapping problem > Reinforcement learning and planning": "Learning, or attending to, the appropriate abstraction is a central issue of the cognitive mapping problem"
- W22, "Cognitive maps and behaviour": "It remains unclear, however, whether hippocampal neurons could represent the vanishingly small differences in SR"
- W22, "From sequences to other domains of cognition": "Thus, it is not clear if organising principles similar to space play a role in learning these abstractions."
- B18, "Inferences, abstractions and factorised representations of tasks", https://www.biorxiv.org/content/10.1101/365593v1.full: "But how does the brain come by such a representation each time it encounters a new problem?"
- B18, "Structural inferences for generalised learning": "In our view, structural abstractions and inferences are a key element to this endeavour."

Development and experience
- B18, "What should be built by evolution, and what should be learnt from your environment?": "It is still unclear how much of the bias observed in the brain" and "is completely hard-coded versus learned through early life experience."
- W22, "The role of time in memory and cognitive maps": "The discussion of cognitive map models so far assumes that learned representations remain stable over time."

Replay
- W22, "Replay: offline state-space construction": "To test this framework against data, it will be interesting to build a formal understanding of optimal replay"

Ecological versus lab
- W22, Conclusion: "they have been hard to relate to complex real-world behaviours."

Cited but not read
- Peer et al. 2021 (Trends Cogn Sci 25:37-54). From a search snippet only: maps and graphs may coexist, and use depends on environment and task demands. No quote. Not verified.

## INFERENCE: mapping to the modeling paper

Claim under test: maps fold under arena symmetries that self-motion cannot break; networks over-fold under approximate symmetry; transfer occurs between symmetry partners.

- Transfer between related maps (W22 CSCG sentence, UNVERIFIED wording): the paper's transfer test between symmetry partners addresses the question whether related maps share learned structure. Partly answerable.
- "Learning ... the appropriate abstraction" (W22): the paper can test which symmetry a network folds over, for arenas with known symmetry. It cannot test this for natural environments.
- Deep SR learning rules versus emergent structure (M24, SUPPORTED): the paper can report whether learned similarity structure follows the symmetry group or a tabular SR. Partly answerable.
- Ecological validity and real-world prediction (FV26, SUPPORTED): a synthetic arena study cannot answer these. The paper must state this as a limit.
- Replay, development, and aliasing (B18, W22, M24): the paper has no replay or developmental manipulation. Not answerable.

No review named the symmetry-driven aliasing question in the terms the paper uses. This is an inference from the text read, not a search result.

## Counts

- SUPPORTED quotes: 8 (M24: 4, FV26: 4). Recount: grep -c "^- M24\|^- FV26" /tmp/fold_lit/09_reviews_open.md returns 8.
- UNVERIFIED quotes: 10 (W22: 7, B18: 3). Recount the UNVERIFIED list by hand; this count was made from the file as written.
- Sources read: 4 of 6 listed. 2 verbatim, 2 fetch-extract.
