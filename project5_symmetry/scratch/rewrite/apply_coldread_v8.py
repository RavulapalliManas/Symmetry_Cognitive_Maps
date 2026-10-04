"""Apply the v8 cold-read fixes (coldread_v8_experimentalist.md, coldread_v8_modeler.md). Asserted, one pass."""
import pathlib, re
V = pathlib.Path(__file__).resolve().parent / 'v8'
miss = []
def edit(fname, pairs):
    p = V / fname; s = p.read_text()
    for a, b in pairs:
        a_re = re.escape(a).replace(r'\ ', r'\s+').replace('\\\n', r'\s+')
        a_re = re.sub(r'(\\s\+)+', r'\\s+', a_re)
        s2, n = re.subn(a_re, lambda m: b, s, count=1)
        if n == 0: miss.append((fname, a[:70]))
        s = s2
    p.write_text(s)

edit('00_front.tex', [
 ("received one of two heading signals that carry one bit each, with identical statistics: one reads the same after a half-turn, the other flips.",
  "received one of two heading signals that carry one bit each about the current heading: one reads the same after a half-turn, the other flips."),
 ("Call two positions \\emph{twins} if a half-turn of the arena about its centre carries one onto the other; in an arena with fourfold symmetry a position has three twins, and in two identical rooms the twin of a spot is the same spot in the other room.",
  "Call two positions \\emph{twins} if a symmetry of the layout carries one onto the other: a half-turn gives each position one twin, the turns of a fourfold arena give it three, and in two identical rooms the twin of a spot is the same spot in the other room. In an arena with no symmetry we keep the name for positions a half-turn apart, as a control."),
 ("These two carry exactly one bit each, with the same statistics, and differ only in what a half-turn does to them.",
  "These two carry exactly one bit each about the current heading, and differ in what a half-turn does to them. They also differ in how often a turn changes them, and the asymmetric arena controls for that."),
 ("The answer is unambiguous. In the half-turn arena,", "In the half-turn arena,"),
])

edit('10_results_a.tex', [
 ("and a decoder tested at cells it had never seen read out the room at $0.987$.",
  "and a decoder tested at positions it had not been trained on read out the room at $0.987$."),
 ("Tested on paths it never saw in training, a decoder reads the room at $0.497$, which is chance.",
  "In a replicate set of eight networks per maze, a decoder tested on paths it never saw in training reads the translated room at $0.497$, which is chance."),
 ("give the same picture (Fig.~\\ref{fig:rooms}b): fields repeat across all four (repetition $0.994$), and with whole paths held out the room decodes at $0.238$ against a chance of $0.25$.",
  "give the same picture: fields repeat across all four (repetition $0.994$; Fig.~\\ref{fig:rooms}b), and with whole paths held out, in a replicate set, the room decodes at $0.238$ against a chance of $0.25$ (Methods)."),
 ("room decoding at cells the decoder never saw\n(chance $0.5$)", "room decoding at positions the decoder was not trained on (chance $0.5$)"),
 ("Its\nconditions hold in every experiment here, because the agent follows a random walk with the same action probabilities at every position and heading. They would fail",
  "Its conditions hold exactly in the open arenas, where the agent follows a random walk with the same action probabilities at every position and heading; the room mazes meet them only approximately, because the corridor between the rooms breaks the symmetry (Methods). They would fail"),
 ("The theorem is only an upper bound. It tells us which positions no learner can separate, but not whether a given learner will separate the others, and there are two reasons it might not. Its objective might not require it: a network could predict its next view well without knowing which of two twins it is at.",
  "The theorem is only an upper bound: it says which positions no learner can separate, not whether a given network will separate the others. A network might fail to, for two reasons. Its training objective might not require it: a network could predict its next view well without knowing which of two twins it is at."),
 ("reverses it. Nothing else distinguishes the two.",
  "reverses it. The two differ in one more respect: every quarter-turn of the agent changes \\textit{axis}, but only half of them change \\textit{flip}, so the two signals report turns differently. The asymmetric arena controls for this, because there the half-turn is no symmetry and any effect of how the signals report turns would still show."),
 ("\\textit{axis} and \\textit{flip} carry one bit each and differ\nonly in whether a half-turn leaves them unchanged.",
  "\\textit{axis} and \\textit{flip} carry one bit each and differ in whether a half-turn leaves them unchanged."),
])

edit('11_results_b.tex', [
 ("A decoder at chance is a negative result, and a code that had simply broken down would give one too. The theorem predicts something sharper, which a broken code would not produce: a code folded by a set of $|G|$ rotations should name the twin at $1/|G|$, no lower and no higher. The quarter-turn arena tests two such ceilings at once (Fig.~\\ref{fig:foldmap}a). Here a decoder must name which of four twins the agent occupies, so chance is $0.25$. \\textit{const} is unchanged by every quarter-turn, and its accuracy sits on $1/4$ ($0.248$). \\textit{axis} is unchanged by the half-turn but not by the quarter-turn, so it can tell the two half-turn pairs apart and no more, and its accuracy lies just under $1/2$ ($0.472$). Neither ceiling was fitted.",
  "A decoder at chance is a negative result, and a code that had simply broken down would give one too. The theorem predicts something sharper. It caps a code folded by a set of $|G|$ rotations at $1/|G|$, so a code that still maps the folded arena should reach that cap, while a broken code sits at chance. The quarter-turn arena tests this (Fig.~\\ref{fig:foldmap}a). Here a decoder must name which of four twins the agent occupies, so chance is $0.25$. \\textit{axis} is unchanged by the half-turn but not by the quarter-turn, so its cap is $1/2$: it can tell the two half-turn pairs apart and no more. It comes close to the cap ($0.472$), far above chance. \\textit{const} is unchanged by every quarter-turn, so its cap, $1/4$, equals chance, and its accuracy sits there ($0.248$); position within one quarter of the arena is still decodable from it (Methods). Neither value was fitted."),
 ("and the eight exceptions, \\textit{const} in the quarter-turn arena, keep position within one quarter instead (Methods).",
  "and the eight exceptions, \\textit{const} in the quarter-turn arena, keep position within one quarter instead (tested in four networks; Methods)."),
 ("lies closest to\nthe median of the $40$ most informative units of that network.",
  "lies closest to the median of the $40$ most informative units of that network, so the three values in a row are similar by construction."),
 ("Distance between the states\nat a cell and at its twin, in units of the distance to an adjacent cell.",
  "Distance between the states at a position and at its twin, in units of the distance to an adjacent position."),
 ("one point per arena\ncell,", "one point per position,"),
])

edit('12_results_c.tex', [
 ("\\subsection{A better predictor need not make a better map}", "\\subsection{Prediction, not reconstruction, makes the networks use the heading}"),
 ("The clearest demonstration is a learner that predicts well and maps nothing.",
  "The clearest demonstration is a learner that predicts well and still separates no twins."),
 ("yet it separated\nno twins ($0.492$, $n = 5$).",
  "yet a linear decoder could not read from its states which twin the agent occupied ($0.492$, $n = 5$)."),
 ("Our recurrent networks separate about as much as their current input allows.",
  "Our recurrent networks separate about as much as their current input allows, and no more."),
 ("Memory could in principle carry a network beyond this limit in the asymmetric arena; we did not see it do so.",
  "Memory could in principle carry a network beyond this limit in the asymmetric arena; we did not see it do so, which suggests that the networks separate twins from what they currently see and the heading they currently receive."),
 ("Prediction is what makes the networks use the heading at all.",
  "If the objective never requires twin identity, why do the recurrent networks learn it? Because prediction makes them use the heading signal, and a network that uses a signal that differs between twins separates them as a by-product."),
 ("Reconstructing the present never requires knowing which twin you are at, so the\nautoencoder never learns it.",
  "Reconstructing the present needs neither the heading nor which twin you are at, and the autoencoder learns neither."),
])

edit('13_results_d.tex', [
 ("and the theorem predicts\ndifferent consequences for each.", "and the account predicts different consequences for each."),
 ("We silenced the head-direction signal of networks trained with it intact, by setting it to zero on a fraction of steps at test time. We silenced it rather than randomising it because an ablated head-direction system carries no signal \\citep{bassett2007}.",
  "We silenced the head-direction signal of networks trained with the full heading, by setting it to zero on a fraction of steps at test time. We silenced it rather than randomising it because an ablated head-direction system carries no signal \\citep{bassett2007}. This is an acute silencing, not a lesion: the networks never saw a zero heading in training, so part of any loss may reflect the unfamiliar input, and we therefore compare arenas, which share that property."),
 ("The part of the code that varies from one set of twins to the next, which is the map of the folded arena, shrinks by about a third in every arena, between $31\\%$ and $38\\%$, and the loss is not ordered by symmetry (Methods). Disambiguation accuracy behaves differently. With the signal silenced on every step, it falls to near chance in the half-turn and quarter-turn arenas ($0.566$ and $0.567$) and holds at $0.862$ in the asymmetric arena, where every network stays above every network of the symmetric arenas. These accuracies come from an earlier decoder whose reading on a fully folded code is near $0.55$ rather than $0.5$, and which can partly recognise paths, so $0.862$ is an upper estimate; we compare arenas within that one decoder (Methods).",
  "Silencing shrinks the map of the folded arena, the share of the code explained by which set of twins the agent is in, by $31\\%$ to $38\\%$ in every arena, and the loss is not ordered by symmetry (Methods). Disambiguation accuracy behaves differently. Read here with the orbit-held-out decoder, which reads about $0.55$ on a fully folded code and can partly recognise paths (Methods), it falls to that level in the half-turn and quarter-turn arenas ($0.566$ and $0.567$) when the signal is silenced on every step, and holds at $0.862$, an upper estimate, in the asymmetric arena, where every network stays above every network of the symmetric arenas."),
 ("With the\nsignal silenced on every step, fields repeat across rotated rooms (repetition $0.958$, against $-0.137$ intact)",
  "In a second set of networks (six per maze; Methods), with the signal silenced on every step, fields repeat across rotated rooms (repetition $0.958$, against $-0.137$ intact)"),
 ("Silencing on a fraction of steps gives a graded version of the same pattern (Fig.~\\ref{fig:lesion}c).",
  "In the original two-room networks, silencing on a fraction of steps gives a graded version of the same pattern (Fig.~\\ref{fig:lesion}c): with the signal silenced on up to $0.6$ of steps, repetition across translated rooms stays at $0.996$, and across rotated rooms it rises from $-0.198$ to $-0.025$."),
 ("The Discussion compares this with the lesion experiments.", "The Discussion compares these results with the lesion experiments."),
 ("The theorem requires the goal to reach the twins the signal cannot tell apart; that it goes no further is the measured part. One condition has no such account: under \\textit{flip}, $0.209$ of the goal reaches one of the twins a quarter-turn away (Supplementary Information).",
  "The theorem requires the goal to reach the twins the signal cannot tell apart. That it goes no further is not required by the theorem; we measured it. Under \\textit{flip}, which a quarter-turn leaves unchanged for half of the headings, some value reaches the quarter-turn twins, but unequally ($0.209$ and $0.083$), which the account does not explain (Supplementary Information)."),
 ("A fold can also speed learning.", "A fold can also speed learning, for goals that respect the symmetry."),
 ("Here it predicts the measured curves with nothing fitted: in\n$591$ of $592$ cases the predicted curve",
  "Here it predicts the measured curves with nothing fitted (the ridge is fixed in advance): in $591$ of $592$ learning curves the predicted curve"),
 ("against $19.9$ for the \\textit{full} code (predicted: $9.8$ and\n$21.6$).",
  "against $19.9$ for the \\textit{full} code (predicted: $9.8$ and $21.6$), because such a goal already lies in the directions that the folded code keeps."),
 ("ended at the goal in\n$0.904$ of trials, against $0.50$ for an untrained network.",
  "ended at the goal in $0.904$ of trials, against $0.50$ for an untrained network (a readout of the true position reaches $0.97$, random actions $0.025$)."),
 ("Silencing also lowers discrimination within a room,",
  "Silencing half of the steps leaves seven of eight networks near $1.0$, and one falls to $0.52$ after first reaching criterion. Silencing also lowers discrimination within a room,"),
])

edit('14_results_e.tex', [
 ("it averages $0.61$ over all units of six networks (Fig.~\\ref{fig:recordings}a), yet twins there are decoded at $0.964$. A high symmetry index therefore reports a heading signal that the rotation leaves unchanged, not a fold, and a fold has to be tested in the population.",
  "it averages $0.61$ over all units of six networks (Fig.~\\ref{fig:recordings}a; smoothed maps of all units, so the value differs from the $0.90$ of the example network in Fig.~\\ref{fig:matched}b), yet twins there are decoded at $0.964$. Where the map is folded the index reaches about $0.97$, so it is not uninformative, but it is confounded: an unchanged heading signal raises it with or without a fold. A fold has to be tested in the population."),
 ("The account also makes a prediction that a recording can test.", "The account also predicts what repeated fields should look like in a recording."),
 ("with the same-orientation\ncorrelation the higher of the two in every network (Methods).",
  "with the same-orientation correlation the higher of the two in every network (Methods). This pattern is not unique to a fold, however: cells that each prefer one running direction, with no fold at all, would show it too."),
 ("In the CA1 recordings of \\citet{hockeimer2023} from such a maze, the same-orientation correlation is present but smaller ($r = 0.23$; $127$ pairs of fields from $40$ cells in $5$ rats). A code that combines place and running direction would produce the same correlation with no fold at all, and those data cannot tell the two apart, so this reanalysis is exploratory (Supplementary Information).",
  "In the CA1 recordings of \\citet{hockeimer2023} from such a maze, the same-orientation correlation is $0.23$ ($127$ pairs of fields from $40$ cells in $5$ rats), a value that the directional tuning of single cells alone reproduces (Methods). The data are consistent with the account but do not test it, so this reanalysis is exploratory (Supplementary Information)."),
 ("(\\textbf{b}) A prediction for the directional tuning of repeated fields, in networks trained on a city-block maze:",
  "(\\textbf{b}) The directional tuning of repeated fields, in networks trained on a city-block maze:"),
])

edit('20_discussion_a.tex', [
 ("Why does a head-direction signal keep rotated rooms apart? Not because of how much it says about heading,",
  "Why does a head-direction signal keep rotated rooms apart? In our networks, not because of how much it says about heading,"),
 ("The lesion experiments supply the decisive test, because the account makes a signed prediction for them.",
  "The lesion experiments test a signed prediction of the account."),
 ("which abolishes the head-direction signal \\citep{blair1999, bassett2007}, and found exactly this pattern:",
  "which abolishes the head-direction signal in the anterior thalamus \\citep{blair1999, bassett2007}, and found this pattern:"),
 ("repetition across parallel compartments was unchanged,", "repetition across parallel (translated) compartments was unchanged,"),
 ("and across radial compartments it came back,", "and across radial (rotated) compartments it came back,"),
 ("Silencing the signal in our networks reproduces the direction of both results,",
  "Acute silencing of the signal in our networks reproduces the direction of both results,"),
 ("Our networks show both outcomes (Fig.~\\ref{fig:lesion}d), although in the asymmetric arena our field count falls where Calton and colleagues saw no change.",
  "Our networks show the increase in the symmetric arenas ($16\\%$ and $20\\%$; Fig.~\\ref{fig:lesion}d). In the asymmetric arena the field count falls by $11\\%$, where Calton and colleagues saw no change."),
 ("Two of the four have close precedents: the intact single-cue arena gives an ordinary place map, and the lesioned single-cue arena is the cylinder of \\citet{calton2003}. The fourth is open, and a failure to find repetition there would count against the account. The test rests on two assumptions that must be checked: that the symmetric cortical cells survive the lesion, and that the entorhinal signal stays unidirectional after a single-cue baseline.",
  "Two of the four have close precedents: the intact single-cue arena gives an ordinary place map, and the lesioned single-cue arena is the cylinder of \\citet{calton2003}. Both two-cue conditions are open for place cells. Repetition with a lesion and none without would support the account; repetition in both, or in neither, would count against it. The prediction for the lesion does not depend on the symmetric cortical cells, because a signal that is symmetric and a signal that is absent both fold the map. The prediction for the intact rat does depend on one assumption, that the entorhinal signal stays unidirectional after a single-cue baseline."),
 ("it says that a predictive code folds along the symmetries that the signal \\emph{it reads} cannot distinguish,",
  "it says that a predictive code folds along every symmetry that leaves the signal \\emph{it reads} unchanged,"),
 ("Under \\textit{axis} in\nthe asymmetric arena, $93\\%$ of units are bidirectional while twins stay separated, so a symmetric tuning\ncurve says nothing on its own about the map. That removes the apparent paradox in",
  "Under \\textit{axis} in the asymmetric arena, $93\\%$ of the directional tuning of an average unit lies in its two-peaked component (Methods), yet twins stay separated, so a symmetric tuning curve says nothing on its own about the map. That suggests one resolution of the apparent paradox in"),
 ("where postrhinal cells became bidirectional while entorhinal grid maps did not\nmove.",
  "where postrhinal cells became bidirectional while the firing of entorhinal and parasubicular grid cells did not change."),
 ("\\citep{raju2024}, which is our claim reached independently,", "\\citep{raju2024}, which agrees with our result,"),
 ("Each network is trained once, in a fixed arena,",
  "Silencing is acute, at test time, and is not a model of a lesion with recovery. Each network is trained once, in a fixed arena,"),
])

edit('30_methods.tex', [
 ("Fig.~\\ref{fig:lesion}c & a further set of two-room networks ($8$ per maze) & repetition; position within a room \\\\",
  "Fig.~\\ref{fig:lesion}c & original two-room networks, fresh sample of trajectories ($8$ per maze) & repetition; position within a room \\\\"),
 ("steps $0$--$2$ / $2$--$5$ / $5$--$10$ / $10+$ after entry & $0.71$ / $0.92$ / $0.98$ / $0.99$",
  "steps $0$--$1$ / $2$--$4$ / $5$--$9$ / $10+$ after entry & $0.71$ / $0.92$ / $0.98$ / $0.99$"),
 ("smaller effect (rotation $0.938$, all $8$ networks reach criterion).",
  "smaller effect (rotation $0.938$ on average: seven networks end above $0.99$, and one ends at $0.52$ after reaching criterion at episode $5$)."),
 ("the amplitudes of its first and second circular harmonics relative to its mean.",
  "the amplitudes of its first and second circular harmonics relative to its mean. The two-peaked share of a unit's tuning is $|F_2|^2/(|F_1|^2+|F_2|^2)$, averaged over units with $m_1 + m_2 > 0.10$ (about $409$ of $500$ per network under \\textit{axis} in the asymmetric arena)."),
 ("\\emph{Silencing:}\nthe variance of the code between orbits falls by",
  "\\emph{Silencing:} silencing sets the heading block of the action input to zero, at test time, in networks trained with \\textit{full}; the unsilenced network is labelled sham in Fig.~\\ref{fig:lesion}. The map of the folded arena is measured as the variance of each unit explained by the orbit the agent is in, averaged over units, and reported as a change from the unsilenced network. It falls by"),
 ("With the signal silenced\non every step in two rooms, a value readout",
  "The partial-silencing panel (Fig.~\\ref{fig:lesion}c) uses the original two-room networks on a fresh sample of trajectories, on which their intact rotated-room repetition is $-0.198$ (against $-0.080$ in Fig.~\\ref{fig:rooms}a). With the signal silenced on every step in two rooms, a value readout"),
])
print('missed:', len(miss)); [print('  ', m) for m in miss]
