# Edit log, batch 11 (2026-10-04 overnight)

## B11-01 [CLAIM] abstract + Introduction replaced by draft v4c
OLD (full text in scratch/rewrite/main_best_pre_front_v4.tex):
```
\begin{abstract}
\noindent
Place cells fire at the same relative location in every identical compartment of a maze. This
repetition is usually read as the hippocampus failing to tell the rooms apart. We show it is instead
what a predictive code must do when its own sense of self-motion cannot resolve the symmetry, and that
prediction, the objective that builds the map, also gives the network its capacity to replay.

A recurrent network trained only to predict its next observation \citep{levenstein2024} does not
represent physical space $X$. It represents the quotient $X/G$: it writes every set of positions its
self-motion signal cannot tell apart as a single place. The group $G$ is not the environment's
symmetry group. It is the subgroup \emph{of} it that self-motion fails to break, fixed by equivariance
and not by information, and both conditions are needed. Two head-direction encodings of one bit each,
one invariant under a $180^\circ$ rotation and one not, carry the same entropy yet separate completely
in a symmetric arena ($p=1.1\times10^{-5}$) and are identical where there is no symmetry ($p=0.39$).
Read through the $C_4$ quotient, the code falls to the group-theoretic $1/|G|$ ceiling.

What breaks the account is reconstructing the current view instead of predicting the next one. A
matched autoencoder discards the compass,
folds every encoding alike ($p=0.59$), and never generates more than $0.37\times$ waking coverage
offline. One step of prediction recruits the compass, restores the fold, and lets the network replay.
Across head-direction encodings the two then come apart: the fold follows how the heading signal
transforms, and the extent of replay follows how much heading information it carries. A learned, unanchored
compass builds the fold on its own.

The pure predictive code folds completely, apart from a memory of the last room entry that fades
within three steps. A graded symmetry-breaking cue sweep, powered to resolve a genuine information
ramp, found no rate-based signature of the partial repetition reported in rodents \citep{spiers2015}. A cognitive map represents space only up to the symmetries its own motion cannot break.
\end{abstract}

\section{Introduction}

In a maze of visually identical compartments, a place cell fires at the same location in each room:
one cell reports several rooms as a single place. \citet{spiers2015} recorded CA1 place cells in
four identical compartments arranged in a row off a connecting corridor, and found a high degree of
spatial repetition. \citet{grieves2016} then ran the same four compartments in two arrangements.
Kept in parallel, place cells often repeated their fields across compartments. Set $60^\circ$ apart
on a radial arm, so that a rotation rather than a translation relates them, the repetition largely
disappeared. A separate cohort of rats also took significantly longer to learn to tell the
compartments apart in the parallel arrangement than in the radial one, a behavioural cost that tracked
the neural one (full description in Results). This repetition is usually read as a limit of the
hippocampal map, an inability to tell identical rooms apart. We show the opposite. It is a necessary
consequence of learning to predict, and it reveals what a learned spatial code represents when the
world is symmetric.

Start with the simplest version of the problem. You are dropped into one of two identical rooms and
asked which one you are in. Vision cannot help: the rooms look the same from every corresponding spot.
Your only other source of information is your own movement, a sense of which way you face and how far
you have walked. But sliding one room over to sit beside the other does not change which way you face
inside it, and a compass reads the same in both. So no amount of tracking your own motion separates
two rooms related by a translation: whatever you predict about what you will see next is identical in
the two. Turn one room relative to the other, and your compass now \emph{does} read differently
between them, so your own motion can tell them apart.

That is the whole idea in miniature. What a self-motion signal can resolve is exactly the set of
symmetries under which it is not itself invariant. A code learning only to predict its future
observations must therefore collapse together every pair of positions its self-motion signal leaves
looking identical, and keep apart only those it can distinguish. It represents space not as it is, but
modulo the symmetries its own motion cannot feel.

\citet{levenstein2024} showed that a recurrent network trained to predict its own future observations
develops spatially tuned units with no spatial supervision, and validated this in an L-shaped arena
chosen so that every position has a unique visual fingerprint. Most rodent electrophysiology, however,
uses square arenas, which are rotationally symmetric, and symmetric landmarks make distinct positions
look identical. This is the classical perceptual-aliasing problem \citep{whitehead1991}, and it raises
a question the field has not asked of any learned spatial code: when distinct places look and feel the
same, what does the map represent? The question is not peculiar to one model. The successor
representation \citep{stachenfeld2017}, the standard theory linking prediction to spatial coding,
inherits it exactly, because positions related by a symmetry of the transition structure have
identical expected future occupancy. Existing accounts largely assume the answer rather than derive
it: the successor representation is defined over a state space that is supplied, continuous-attractor
models \citep{burak2009} build the metric in by construction, and boundary-vector models
\citep{hartley2000} read firing from local geometry. None asks what a code \emph{learned} from aliased
observations must represent.

We show that the learned map represents not physical space $X$ but its \emph{quotient} $X/G$. It
writes each orbit of symmetry-related positions as a single place, discarding which copy of the
fundamental domain the agent occupies while keeping where it is inside that copy. In the language of
Markov decision process theory this quotient is a \emph{bisimulation}, the coarsest state abstraction
that preserves a process's entire future \citep{givan2003, li2006}. Here it arises with no explicit
abstraction step and no reward, both absent, simply as the state a network converges to when the only
thing it is asked to do is predict. Two things fix the group $G$, and both are needed. First, $G$ is a
symmetry of the environment: with none, there is nothing to fold. Second, $G$ is a symmetry the
self-motion signal fails to break: a compass not invariant under a rotation resolves it, and the fold
lifts. $G$ is the intersection of the two, the symmetries the world has and the compass cannot feel,
and every experiment here varies one factor at a time across it. Formally, if the head-direction
encoding $\phi$ is invariant under a symmetry $g$ of the arena, $\phi(h+g)=\phi(h)$, then the whole
(observation, action) input stream is $G$-equivariant, the posterior over position is $G$-invariant,
and no downstream reading of that stream can lift the ambiguity. What matters is therefore not the
\emph{amount} of information the compass carries but its \emph{equivariance}, how it transforms under
the group: an encoding carrying exactly the same number of bits, but not invariant under $g$, lifts
the fold completely. Head direction is here an \emph{instrument}, not the subject of the paper; it is
the self-motion signal we can manipulate cleanly. The statement is general. Any self-motion signal
resolves exactly the symmetries under which it is not invariant, and a pure speed cue, invariant under
all of them, resolves none. Both halves are load-bearing. An invariant compass in an arena with no
symmetry folds nothing: a network given no compass at all still separates $x$ from its $180^\circ$
image in the $C_1$ arena, at $0.960$. And a symmetric arena read by a compass that breaks the symmetry
folds nothing either.

The rest of the paper establishes this quotient law and its consequences. The fold shows first in
single-cell tuning: fields grown with no spatial supervision repeat at symmetry-related locations
when the compass is invariant, once under $C_2$ and four times under $C_4$. But it cannot be
\emph{read} from tuning alone, and much of what follows is why. An invariant compass makes the code
look symmetric whether or not the arena is, so every single-cell measure of symmetry we tried reports
a fold even in the $C_1$ arena, where none is possible; we therefore measure the fold throughout by
orbit-phase decoding, the one readout whose null survives that arena. A controlled experiment that
holds information fixed and varies only equivariance separates the two completely. Read through the
$C_4$ quotient, the fold hits a parameter-free $1/|G|$ ceiling. Of the objectives tested, only
prediction builds it: a matched objective that reconstructs the current view folds every encoding
alike, and
it arises unaided from a learned, unanchored compass, surviving one corrupted on a third of its
steps. The law then earns its name against data: it explains why place fields in identical
compartments repeat when the compartments are translationally related and separate when they are
rotationally related \citep{grieves2016, spiers2015}, and why abolishing the head-direction signal
makes rotation-related rooms fold too \citep{harland2017}. Throughout, we keep a folded code distinct
from a broken one: the folded networks build a reproducible map of the fundamental domain and merely
forget which copy of it they are in.

```
NEW:
```
\begin{abstract}
\noindent
Place cells repeat their firing fields across identical rooms related by a translation and far less
across rooms related by a rotation, and lesions of the head-direction system increase repetition across
rotated rooms. Two properties of a head-direction signal could separate rotated rooms: how much it tells
about heading, and whether it reads differently at corresponding places in the two rooms. A lesion removes
both. We separated them in recurrent networks trained only to predict their next view. Two head-direction
signals were single bits with identical statistics: one reports the axis faced, east--west or
north--south, and reads the same at a place and at its half-turn partner; the other groups east with
south and reads differently. In a half-turn-symmetric arena, the second bit let networks tell each place
from its partner (decoding accuracy $0.952$; chance $0.5$) and the first did not ($0.501$); without
symmetry the two performed alike. What separates places is whether the signal differs between them, not
how much it tells. The networks give one code to exactly the places whose inputs coincide and separate
the rest as far as their inputs allow, and this sets what can be learned from the map: a value taught at
one place spreads to exactly its partners, and rooms that share a code cannot be given different values,
as predicted from the code's statistics with nothing fitted. Silencing the head-direction signal makes
rotated rooms as hard to tell apart as translated ones, in the direction of the impaired learning of
lesioned rats.
\end{abstract}

\section{Introduction}

Place cells repeat. In a row of four visually identical compartments, CA1 place cells fire at the same
relative location in each \citep{spiers2015}. Whether they do depends on how the rooms are arranged.
\citet{grieves2016} set the same four compartments side by side, so that a translation relates them, or
at $60^\circ$ to one another, so that a rotation relates them, and repetition largely disappeared in the
rotated arrangement. A separate cohort of rats also took significantly longer to learn to tell the
compartments apart in the parallel arrangement than in the radial one. The head-direction system appears
to be what separates rotated rooms: lesions of the lateral mammillary nuclei, which abolish the
head-direction signal, left repetition across parallel compartments unchanged and increased it across
radial ones \citep{harland2017}, and only half of lesioned rats learned a discrimination between
compartments set at $60^\circ$, against all sham-operated rats \citep{smith2019}. A head-direction signal
has two properties that could do this work. It carries information about heading, and it reads
differently at corresponding places in rooms related by a rotation. A lesion removes both. So the
experiments leave open which property separates rotated rooms, and what the resulting code then lets an
animal learn.

Part of the answer is forced. Imagine being placed in one of two identical rooms, without having walked between them,
and asked which one you are in. What you see cannot help, because the rooms look the same from every corresponding spot. Your own
movement can help, but only in some arrangements. Slide one room beside the other and your heading reads
the same in both; turn one room relative to the other and your heading reads differently between them.
For a network that predicts its next view from its current view and its own movement, this becomes exact
in an arena whose whole layout has the symmetry. If a symmetry leaves the views and the movement signals
unchanged, a trajectory from a position and its image from the partner position present identical inputs
at every step, and a network driven by identical inputs from the same starting state passes through
identical states, whatever it has learned. If the agent is also as likely to start at one position as at
the other, and moves in the same way from both, no learner can separate them. This is the
perceptual-aliasing problem \citep{whitehead1991}. Rooms in a maze only approximate it, because the
corridor between them breaks the symmetry, and an animal that walks from one room to the other can also
track how far it has moved.

The rest is not forced. The argument says which positions a learner cannot separate; it does not say
whether a learner separates the ones it could. Prediction itself does not demand it: the next view can be
predicted from the turns the agent makes and the views it has seen, without knowing which of two partner
positions it is at. A network can discard a signal its objective does not
reward: in the predictive network we build on, whether a spatial map forms at all depends on the training
objective and on the movement signals the network receives \citep{levenstein2024}. Nor does the argument
say how much a signal must carry. A single bit that differs between partners might separate them weakly
where the full heading separates them well, and accounts of the compartment results credit the amount of
directional information derived from self-motion \citep{grieves2016, harland2017}. \citet{jeffery2023}
relates repetition to the translational symmetry of the layout and the rotational asymmetry of the
head-direction signal. Learned-map models resolve aliased views by the sequence that led to them
\citep{george2021, raju2024}, and symmetry-based state abstraction merges states that a symmetry maps
onto one another \citep{ravindran2004, vanderpol2020}. None separates how much a signal tells about
heading from whether it reads differently at symmetric places, and no animal experiment can do so cleanly: a lesion removes the whole signal,
changing the cues changes what the animal sees, and head-direction cells whose tuning follows the
symmetry of a layout coexist in cortex with cells that break it \citep{jacob2017, zhang2022, lachance2024}.

The answer matters in two places. For measurement: repetition is usually scored cell by cell, and in our
networks a single-cell score of symmetry reports repetition even in an arena that has no symmetry,
whenever the head-direction signal reads the same at a place and at its partner (Results). A score of this
kind therefore cannot by itself show that a map gives two places one code. For learning: a code that
gives two places one state transfers anything learned at one to the other, which helps when the two
should be treated alike and costs when they should not. Which places a code merges therefore decides what
can be learned from it, and the compartment experiments measured this cost in rats
\citep{grieves2016, smith2019}.

We trained recurrent networks only to predict their upcoming egocentric views, small images of the
surrounding grid \citep{levenstein2024}, in arenas whose landmark layouts have no symmetry ($C_1$), a
half-turn symmetry ($C_2$) or a quarter-turn symmetry ($C_4$), and in mazes of identical rooms modelled
on the rodent experiments. The agent faces one of four headings and moves on a grid. Besides the view,
each network receives its speed and one of four head-direction signals, and no other movement signal:
the full heading; the \emph{axis bit}, which reports east--west or north--south and reads the same at a
position and at its half-turn partner; the \emph{flipped bit}, which groups east with south and west
with north and reads differently at the two; or nothing. The two bits carry the same information about heading, with identical
statistics, and differ only in whether they read the same at half-turn partners. The axis bit behaves like the bidirectional
head-direction cells of retrosplenial cortex \citep{jacob2017}. We also changed the objective while
holding the network and its inputs fixed, from predicting upcoming views to reconstructing the current
one, and silenced the head-direction signal in trained networks to model a lesion.

Four terms carry the rest of the paper. A position's \emph{partner} is its image under a rotation of the
arena about its centre, a half-turn or a quarter-turn, whether or not the layout has that symmetry, and a
position with its partners is an \emph{orbit}. A rotation splits the arena into \emph{copies}, regions
that it maps onto one another. A map \emph{folds} when partners land on the same
population state, so that the population traces out a single copy, the quotient $X/G$ of the set of
positions $X$ by the group $G$ of rotations that leave both the layout and the inputs unchanged. We measure the fold by
orbit-phase decoding, where phase means which partner the agent is at, not theta phase: a linear
decoder, tested on trajectories and orbits it has never seen, must tell a position from its partner, and
a folded map leaves it at chance.

The results separate what the argument forces from what it does not. Forced: under the axis bit and with
no heading, partners pass through identical states, so in the $C_2$ arena orbit-phase accuracy is
$0.501$; silencing the head-direction signal must fold rotated rooms in the same way. Not forced are five
results. First, one bit of the right kind is nearly enough: the flipped bit lets networks tell partners
apart almost as well as the full heading ($0.952$ against $0.967$; $n = 10$ networks each), and in the
$C_1$ arena the two bits are indistinguishable ($0.963$ and $0.964$; Table~\ref{tab:phase}). Second, the
networks reach the limit their inputs set. Accuracy matches the fraction of partners that the inputs
distinguish to within $0.024$ on average across twelve combinations of arena and signal
(Table~\ref{tab:bound}), and in the $C_4$ arena each signal stops at the limit of the group it leaves
unchanged ($0.248$ against $0.250$ with no heading; $0.472$ against $0.5$ with the axis bit;
Table~\ref{tab:c4}). Reaching the limit is not automatic: a transformer trained on the same views predicts
them better than the recurrent networks do, yet separates no partners even under the full heading
(Supplementary Information). Third, among
the objectives tested, only prediction uses the head-direction signal: trained to reconstruct its current
view, which needs no memory, the network's orbit-phase accuracy differs by at most $0.005$ across the four
signals (Table~\ref{tab:horizon}). Fourth, the fold's consequences for learning take the predicted form and size.
Given the fold, a value taught in one copy of an arena must spread to the copies the signal cannot tell
apart, and a value readout cannot separate translated rooms; both hold (Table~\ref{tab:leak}), while
rotated rooms are separated within $1$ to $8$ training episodes. Beyond that, learning in one translated
room erodes the value learned in the other, and blocking learning in that room removes the loss; and the
learning curves of a linear readout are predicted, with nothing fitted, from how the trained code's
variance is spread across its dimensions (Section~\ref{sec:learnable}). Fifth, under the axis bit or with no heading, single-cell
scores of symmetry report a fold even in the $C_1$ arena, where none can exist, so they cannot by
themselves establish one (Section~\ref{sec:fingerprints}). The compartment networks
then reproduce three animal results in direction: repetition across translated rooms and its absence
across rotated ones \citep{grieves2016}, more repetition across rotated rooms after a head-direction lesion
\citep{harland2017}, and slower learning to tell rotated rooms apart after the lesion \citep{smith2019}.

Three limits frame what follows. The networks fold translated rooms more completely than rats do, and
their learning is all-or-none where the rats' is graded: apart from a memory of the last room entry that
fades within three steps, they keep no trace of which translated room they are in, and they show none of
the rate differences between repeated fields that \citet{spiers2015} report. Head direction is supplied
as an input rather than learned, except in one control in which the network integrates angular velocity
and folds the same symmetries (Fig.~\ref{fig:generality}b). And the networks are trained once in a fixed
arena: they show what experience of a symmetric world builds into a predictive map, not how a developing
animal builds one, which is a question for controlled rearing \citep{wills2010}.

```

## B11-02 [NUMBER] theorem-section decoder description
OLD:
```
holding out whole orbits
across cross-validation folds so the decoder must generalise a phase direction to positions it has
never seen.
```
NEW:
```
holding out whole trajectories
and whole orbits from training (Methods), so the decoder must generalise a phase direction to positions
and paths it has never seen.
```
