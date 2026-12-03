# The βLys132 covalent fragment screen

Design for the Program A primary campaign proposed in [TARGET_PROGRAMS.md](TARGET_PROGRAMS.md):
find weak, reversible-covalent fragments that adduct **βLys132** *because* a recognition element
reads the βVal6 donor face, and therefore prefer HbS over HbA.

Characterising the anchor before designing the screen changed the design twice, and corrected
something I asserted in the previous round. Both are in §1.

---

## 1. Two things that changed before the first experiment

### βLys132 is a deliberately bad nucleophile — confirmed two independent ways

Measured in this repo across all four structures (`analyze_target_sites.py`, plus the anchor
characterisation below):

- βLys132 NZ is **salt-bridged to βGlu7**, at 2.50–3.45 Å, **conserved in all 8 β chains across all
  4 structures** (T and R, HbS and HbA). A Lys–Glu ion pair stabilises the *protonated* ammonium,
  raising its pKa and shrinking the free-base fraction that is nucleophilic.
- It ranks **27th of 48 primary amines** in the tetramer by NZ exposure (29.0 Å²), well behind
  αLys16 and βLys8 (both 58.0 Å²).

The literature agrees on the specific point, by completely orthogonal evidence. Ito et al. mapped
*in vivo* glycation across human hemoglobin and found glycated lysines at **αK16, αK56, βK8, βK82,
βK144** — and explicitly listed **βK132 among the four non-glycated lysines**. They proposed a
structural rule: *the absence of a nearby Asp or Glu favours glycation.*

I tested that rule against my own measurements (`analyze_anchor.py`), and **it is weak — 5 of 9
mapped lysines are consistent**:

| lysine | carboxylate within 6 Å of NZ | glycated in vivo? | rule? |
| --- | --- | --- | --- |
| βLys8 | none | yes | consistent |
| βLys66 | none | yes | consistent |
| βLys82 | none | yes | consistent |
| αLys7 | Asp74 at 2.91 Å | no | consistent |
| **βLys132** | **Glu7 at 3.19 Å** | **no** | **consistent** |
| βLys144 | Glu90 at 3.06 Å | **yes** | **contradicts** |
| αLys16 | Glu116 at 4.18 Å | yes | contradicts |
| αLys56 | Glu30 at 4.49 Å | yes | contradicts |
| αLys40 | none | no | contradicts |

βLys144 is salt-bridged at 3.06 Å and glycated anyway, so carboxylate proximity is not a reliable
predictor and this analysis should not be used to claim it is.

**What survives is narrower, and sufficient.** For βLys132 specifically, two independent
observations point the same way: it is reported non-glycated, *and* it carries a conserved 3.2 Å
salt bridge with only middling exposure. Expect a poor nucleophile. The argument rests on that
residue's own data, not on the general rule.

One qualifier that cuts the other way, and matters: **glycation is a slow reaction with glucose at
5 mM and zero binding affinity.** It reports intrinsic reactivity, which is exactly what a targeted
covalent ligand is designed not to depend on. "Not glycated in vivo" is suggestive, not
disqualifying.

**This is a feature, but only if the screen is built around it.** The whole logic of targeted
covalent ligands is a weak electrophile plus a poorly reactive nucleophile, so that reaction happens
only when a binding event holds them together at high effective concentration. If βLys132 were the
*most* reactive amine in hemoglobin, selectivity would be unobtainable — every electrophile would
hit it. Because it is unreactive by default, **any labelling you observe at βLys132 is necessarily
binding-driven.** The cost is real: expect a 10–100× rate penalty versus a freely solvated lysine,
which the binding element has to pay back in proximity.

There is also a nice twist. `start_here/2.md` wanted **Glu7** as a conjugation anchor, and
SCIENCE_REVIEW.md §3.4 dismissed it as a bystander (5.0 Å² buried). Both were wrong about *why* it
matters: Glu7 is not a conjugation target, it is **the latch that positions the real anchor.** And
βLys8, which §3.4 dismissed as being on the wrong face, turns out to be the **most exposed β-chain
lysine and a known glycation site** — which makes it the screen's single biggest selectivity
liability, and also, as §3 explains, its most useful control.

### Correction: an irreversible warhead breaks the stoichiometry argument

In the previous round I wrote that both programs are stoichiometric — "~1 g/day, forever" — and
concluded the mechanism is inherently dose-limited. **That is true for a reversible binder and false
for an irreversible one,** and the difference is large enough to drive warhead choice.

A reversible ligand's occupancy is set instantaneously by free concentration, so you must maintain
~K_d/4 free drug continuously against clearance. An **irreversible** adduct instead *accumulates
over the red cell's lifetime*, so you only have to supply the loss rate, which is set by red-cell
turnover. Body pool ≈ 11.6 mmol Hb tetramer, and 20% occupancy = 2.32 mmol of adduct at steady
state, so required input = (1/lifespan) × 2.32 mmol:

| red-cell lifespan | turnover | input needed | reacted drug at MW 300 | at 1–10% efficiency |
| --- | --- | --- | --- | --- |
| 120 d (healthy) | 0.83%/day | 19 µmol/day | 5.8 mg/day | 58 mg – 580 mg/day |
| **~16 d (sickle cell disease)** | **6.3%/day** | **145 µmol/day** | **44 mg/day** | **0.4 – 4.4 g/day** |

**The disease shortens the advantage substantially, and the second row is the one that matters.**
Red cells in sickle cell disease survive 10–20 days, not 120, so the accumulation benefit shrinks
from ~250× to roughly 7–8× versus the reversible case. That is still worth having — a few hundred mg
instead of 1.5 g — but it is one order of magnitude, not three.

**HbA1c is both the existence proof and the cautionary tale.** Glucose at ~5 mM, through a slow
non-enzymatic reaction with no binding affinity at all, accumulates to 5% of hemoglobin in health
and 7–12% in diabetes purely by integrating over the red cell's life — so an accumulating adduct
plainly can reach therapeutically relevant occupancy. And the reason **HbA1c is clinically
unreliable in sickle cell disease, where fructosamine is used instead, is exactly this shortened
red-cell survival.** The same physiology that invalidates HbA1c in these patients erodes the
irreversible-warhead dose advantage, and it is well enough documented that it should be built into
the PK model from the start, not discovered later.

There is a favourable feedback worth noting: if the compound works, sickling and hemolysis fall,
red-cell survival lengthens, accumulation improves and occupancy rises further. The mechanism is
self-reinforcing — which also means occupancy will drift upward over months, so dose-finding is
non-linear and the safety margin must be set against the *converged* occupancy, not the starting one.

The trade-offs are serious and have to be stated:

- You permanently modify ~20% of the oxygen carrier. Errors accumulate and cannot be withdrawn;
  the safety margin builds slowly and clears slowly.
- Off-target irreversible adducts on other long-lived proteins accumulate too.
- Reticulocytes and new red cells are always unprotected, so there is a floor on efficacy.
- **If modification shortens red-cell lifespan, it worsens the anemia you are treating.** This is
  the most likely dose-limiting toxicity and it must be measured early.

Conclusion for the screen: **carry both reversible and slow-irreversible warhead classes through the
primary screen in parallel**, and measure adduct half-life as a primary parameter rather than
choosing a chemistry up front.

---

## 2. The anchor, characterised

| property | βLys132 | consequence for the screen |
| --- | --- | --- |
| distance, Val6 side chain → NZ | **8.4 Å** (β B), 9.7 Å (β D) | 5–7 bonds of linker; compatible with ≤400 Da |
| distance, nearest donor-face atom → NZ | 5.2 Å | recognition element and warhead can share a small scaffold |
| NZ SASA, T-state HbS | 29.0 Å² (β B), 10.4 Å² (β D) | labelable, but not generously |
| NZ SASA, R-state HbS | 24.6 / 24.1 Å² | — |
| NZ SASA, HbA T / R | 24.6–22.4 / 21.3 Å² | — |
| **state dependence** | **essentially none (21–29 Å²)** | **primary screen can run aerobically — no glovebox** |
| salt bridge | Glu7, 2.50–3.45 Å, fully conserved | raised pKa, 10–100× rate penalty, low background |
| rank among 48 tetramer amines | 27th by NZ exposure | selectivity must come from binding, not reactivity |
| in vivo glycation | not a glycation site (Ito et al.) | corroborates low intrinsic reactivity, though glycation reports intrinsic reactivity only |

The state-independence is the most useful practical finding here: the entire primary screen and site
mapping can be done on air-stable oxy- or CO-hemoglobin. Only the polymerization assays (§6, Tier 4)
need anaerobic handling.

The chain asymmetry in 2HBS (29.0 vs 10.4 Å²) is not reproduced in the other three structures, which
are symmetric at 21–25 Å². Treat it as crystal-packing variability of a long flexible side chain
rather than a real T-state feature.

---

## 3. Design decision: two anchors, one experiment

βLys132's low reactivity is a gamble. Rather than bet the campaign on it, run **two anchors
simultaneously** — they are detected in the same LC-MS/MS run from the same sample, so the second
one costs nothing.

| | **Anchor 1 — βLys132** | **Anchor 2 — βLys8** |
| --- | --- | --- |
| distance from Val6 | 8.4 Å | 10.2 Å |
| NZ exposure | 29.0 Å² (rank 27/48) | **58.0 Å² (rank 2/48)** |
| NZ exposure, other β chain | 10.4 Å² | 4.9 Å² — both side chains are mobile |
| nearby carboxylate | Glu7 at 3.19 Å | none |
| known to label in vivo? | **no** | **yes (glycation site)** |
| background labelling | very low | high |
| risk | may not label at all | labels indiscriminately |
| **selectivity readout** | **K132 : K8 ratio** | **HbS : HbA ratio at K8** |

The two readouts are different in kind, and each solves the other's problem:

- **For βLys132, the control is internal.** βLys8 is the most reactive β-chain lysine, 10 Å away on
  the same chain. A compound that labels K8 is simply reacting; a compound that labels K132 over K8
  is being positioned. The **K132:K8 ratio** is a direct, same-chain, same-injection measure of
  binding-driven versus reactivity-driven labelling. No separate counter-screen needed.
- **For βLys8, the control is the genotype.** Lys8 is identical in HbA and HbS, so any preference
  for HbS can only come from the recognition element reading Val6. Intrinsic reactivity cancels.

So you are not choosing an anchor — you are measuring which one the chemistry can exploit.

### The one experiment that decides it

The tryptic chemistry is unusually kind here. Modification of a lysine blocks trypsin at that site,
producing a diagnostic missed-cleavage peptide. For Lys8, **that peptide contains residue 6**:

| peptide | sequence | [M] mono | reports |
| --- | --- | --- | --- |
| β1–8 | VHLTPVEK | 921.528 | HbS, K8 **un**modified |
| β1–8 | VHLTPEEK | 951.503 | HbA, K8 unmodified |
| **β1–17** | **VHLTPVEKSAVTALWGK** | **1835.030** | **HbS, K8 modified** |
| **β1–17** | **VHLTPEEKSAVTALWGK** | **1865.005** | **HbA, K8 modified** |
| β121–132 | EFTPPVQAAYQK | 1377.693 | K132 **un**modified |
| **β121–144** | **EFTPPVQAAYQKVVAGVANALAHK** | **2508.349** | **K132 modified** |

(Monoisotopic neutral masses; HbS/HbA offset is **29.974 Da**, i.e. 14.987 m/z on the 2+ ion.)

Therefore: **mix equimolar HbA and HbS in one tube**, react with the fragment, digest, and inject
once. Both genotypes appear as the same peptide 29.974 Da apart, so each is the other's internal
standard. Any adduct ratio ≠ 1 is pure recognition-driven selectivity, with pipetting, reaction and
run-to-run variability cancelled exactly.

This is the highest-information, lowest-artefact experiment in the whole plan, and it falls out of
the peptide chemistry rather than having to be engineered.

One complication to design around: **βLys144 is itself a glycation site** and sits at the C-terminus
of the β121–144 peptide. If both K132 and K144 are modified you get β121–146 instead. Monitor both.

---

## 4. Warhead selection

The default failure mode of any aldehyde campaign on hemoglobin is that **the N-terminal α-amines
win.** Val1α and Val1β have pKa ~7.8 versus ~10.5 for a lysine ε-amine, so a far larger fraction is
unprotonated at pH 7.4. This is precisely the chemistry voxelotor and 5-HMF exploit. A salicylaldehyde
library screened naively will return α-Val1 adducts almost exclusively.

| class | example | reversible? | Lys vs α-amine | why include it |
| --- | --- | --- | --- | --- |
| salicylaldehyde / 2-formylphenoxyacetate | voxelotor, 5-HMF chemotype | yes (imine, ortho-OH stabilised) | **favours α-amine** | proven oral, RBC-permeant, reversible; the benchmark class even though selectivity is against us |
| **2-acetyl/2-formyl-phenylboronic acid (iminoboronate)** | — | yes (B–N stabilised) | **favours Lys ε-amine** | the best fit: boron's dative bond stabilises the imine specifically at ε-amines |
| aryl aldehyde, no ortho-OH | — | yes, weakly | neutral | reactivity floor; tests whether binding alone can drive adduct formation |
| **aryl sulfonyl fluoride (SuFEx)** | — | **no** | context-driven (Lys/Tyr/His) | only reacts when positioned; unlocks the accumulation dose arithmetic of §1 |
| acyl imidazole / activated carbamate | — | slow, effectively irreversible | Lys | second irreversible chemotype, different geometry |
| *NHS ester, isocyanate, EDC* | — | — | — | **excluded** — hydrolyse in minutes, label albumin first (SCIENCE_REVIEW.md §3.5) |

Three design consequences:

1. **Iminoboronates are the first-choice reversible chemistry here**, not salicylaldehydes, because
   they bias toward ε-amines and away from the α-amine sink.
2. **Include sulfonyl fluorides despite their irreversibility**, because §1's arithmetic says an
   irreversible hit needs 1–2 orders of magnitude less drug.
3. Measure **adduct half-life** on every hit (dilute 100× into buffer, follow decay by intact MS).
   It is a primary parameter, not a footnote: it sets the dosing model.

---

## 5. Library and reagents

### Fragment library (~1,500–2,000 compounds)

Recognition element brief, taken from the structure rather than guessed:

- **Val6** — a small hydrophobic cup for two methyls. Isopropyl, cyclopropyl, gem-dimethyl,
  thiophene, small fused aromatics.
- **Thr4** — a **hydrogen-bond acceptor**, not a donor. Thr4's hydroxyl normally *donates* to Asp73;
  a ligand should take over that role. Carbonyl, nitrile, sulfone, triazole/tetrazole N.
- **Ser9 / Ala10** — a shallow polar shelf; small H-bond donor or acceptor.
- **Reach to the warhead** — 8.4 Å from Val6 to Lys132 NZ, or 10.2 Å to Lys8 NZ: roughly 5–7 bonds
  of linker. Both are achievable while staying under ~400 Da.

Physicochemistry, driven by the dose constraint and by having to get inside a red cell:

- MW 200–400 including warhead. **Ligand efficiency is the objective, not potency** (§0 of
  TARGET_PROGRAMS.md: anything under ~1 mM K_d suffices).
- cLogP 1–3, tPSA < 90, ≤1 anionic group. Red cells are permeable to lipophilic neutrals; the
  aromatic-aldehyde anti-sickling series shows carboxylates are tolerated but they cost permeability.

**Matched triples are mandatory**, one per chemotype — the warhead alone, the recognition element
alone (no warhead), and the conjugate. Without these a covalent screen cannot distinguish binding
from reactivity, and most published covalent fragment screens that fail replication lack them.

### Protein reagents

| reagent | source | purpose |
| --- | --- | --- |
| HbA | outdated blood-bank packed red cells | abundant, cheap; the selectivity comparator |
| HbS | SS patient blood (IRB) or recombinant | the target |
| **βK132Q** | recombinant | **anchor knockout — the mechanism proof** |
| βK8R | recombinant | removes the competing reactive lysine; sharpens K132 detection |
| β6A | recombinant | Val6→Ala: does not polymerize; tests whether the hydrophobe drives recognition |
| β6E (= HbA) | — | genotype control, as above |

**βK132Q is the single most valuable reagent in the plan.** If a hit's adduct *and* its
anti-polymerization activity both disappear in K132Q, mechanism is proven. If the activity survives,
the compound is working somewhere else and the structural hypothesis is wrong — which is also worth
knowing early.

Recombinant human Hb with correct N-terminal processing requires co-expression with methionine
aminopeptidase (the Shen/Ho *E. coli* system) — budget time for this; it is the critical-path item.

---

## 6. Assay cascade

### Tier 1 — primary screen, intact-protein LC-MS

- 50 µM Hb tetramer (100 µM β chain), fragment at 500 µM (10× — deliberately the weak-binding
  regime), PBS pH 7.4, 37 °C, timepoints at 4 h and 24 h.
- Pool 8 fragments per well by resolvable mass. ~250 wells × 2 timepoints.
- Aerobic, on oxy- or CO-Hb (justified by the state-independence in §2).
- Desalt, LC-ESI-MS of intact globin chains. Heme is lost under denaturing conditions, which
  conveniently leaves clean α (15.126 kDa) and β (15.867 kDa) apo-chains.
- Split every well ±NaCNBH₃ reductive trapping, to capture labile imine adducts that would otherwise
  hydrolyse during workup.
- **Primary filter: β-chain-selective labelling.** A fragment labelling α and β equally is reading
  nothing, or is reading the α N-terminus like voxelotor. Require **β:α ≥ 2:1**.
- Cheap orthogonal triage if MS time is tight: cation-exchange HPLC or IEF detects charge-changing
  adducts — the same infrastructure that measures HbA1c clinically.

### Tier 2 — site mapping

- Trypsin digest → LC-MS/MS; quantify occupancy at all 44 lysines + 4 α-amines.
- Targeted PRM on the six diagnostic peptides in §3.
- **Pass: K132 occupancy ≥ 10% at ≤500 µM / 4 h, with K132:K8 ≥ 1:1 and α-N-terminal adduct < 20%
  of total.**
- Use Glu-C or chymotrypsin as an orthogonal protease for any contested site assignment.

### Tier 3 — the selectivity experiment

- The equimolar HbA/HbS mixed-genotype assay of §3, single injection.
- **Pass: HbS:HbA adduct ratio ≥ 3 at the same site.**
- Orthogonal confirmation: βK132Q (adduct should vanish) and β6A (occupancy should drop if the Val6
  hydrophobe drives recognition).

### Tier 4 — function (anaerobic)

- **c_sat** — deoxy-HbS solubility by ultracentrifugation under N₂/dithionite, 4 °C vs 37 °C,
  supernatant Hb by Soret or Drabkin. The thermodynamic readout; an inhibitor raises it.
- **Delay time** — turbidity / light scattering at 700 nm after temperature-jump deoxygenation. The
  hypersensitive readout (t_d ∝ c⁻³⁰), so it shows effects at low occupancy.
- Plot both against **measured Lys132 occupancy from Tier 2**, not against compound concentration.
  The predicted relationship is the whole hypothesis; test it directly.
- **Copolymerization check** — pellet the polymer, and measure the modified:unmodified β-chain ratio
  in pellet versus supernatant by LC-MS. This tests whether a modified tetramer is *excluded* like
  HbF or *incorporated* like HbA, which sets how much each percent of occupancy is worth. Flagged as
  a caveat in TARGET_PROGRAMS.md; it is directly measurable and should not be deferred.

### Tier 5 — safety gate, in parallel from Tier 2 onward

Not a late counter-screen. The thing that withdrew voxelotor goes early.

- **O₂ equilibrium curves** (Hemox / tonometry): p50, Hill coefficient n, Bohr effect.
  **Kill: Δp50 > 3 mmHg or Δn > 0.2 at functionally active occupancy.** Program A should pass this on
  geography (30.7 Å from the heme); failure is an early signal the compound is *not* binding where
  the hypothesis says.
- 2,3-BPG responsiveness: p50 ± BPG. Loss of response implicates the effector site.
- Met-Hb formation over 24 h by visible spectra — aldehydes and boronates can promote oxidation.
- **Whole-blood labelling**, run early and cheaply: dose intact blood, then measure Lys132 occupancy
  in the recovered Hb. The compound must cross the membrane and survive ~600 µM albumin with
  ~59 lysines. Many Tier-2 hits will die here; better now than later.
- Red-cell lifespan surrogates (osmotic fragility, phosphatidylserine exposure, hemolysis) —
  mandatory for any irreversible chemotype, per §1.

### Tier 6 — cellular

- Sickling under controlled deoxygenation: point-of-sickling by oxygenscan, deformability by
  ektacytometry, % sickled cells by imaging.
- Close the loop: measure occupancy and phenotype in the *same* ex vivo blood sample.

---

## 7. Decision gates

| gate | criterion | if it fails |
| --- | --- | --- |
| **1** (Tier 1–2) | some fragment reaches ≥10% βLys132 occupancy at ≤500 µM / 4 h with β:α ≥ 2:1 | the salt-bridged anchor is unlabelable. Fall back to the βLys8 arm, whose selectivity readout is independent |
| **2** (Tier 3) | HbS:HbA ≥ 3 at the same site | you are labelling a lysine, not reading Val6. The recognition element is not engaging — redesign the library before spending more |
| **3** (Tier 4) | c_sat rises measurably at ≥20% occupancy | occupancy does not translate; most likely copolymerization. Stop |
| **4** (Tier 5) | Δp50 ≤ 3 mmHg | unexpected given the geometry; means off-site binding. Diagnose before continuing |
| **5** (Tier 5) | no reduction in red-cell lifespan surrogates | fatal for an irreversible chemotype; revert to reversible and accept the gram-scale dose |

**Gate 2 is the one that matters.** Gate 1 only asks whether a lysine can be labelled; Gate 2 asks
whether the structural hypothesis — that a ligand can read the Val6 donor face — is true at all.
Everything downstream is engineering; Gate 2 is the science.

## 8. Run a non-covalent arm in parallel

Do not make the campaign conditional on a disfavoured nucleophile. In parallel, at low cost:

- **¹⁹F or ¹H ligand-observed NMR** (CPMG / STD) fragment screening against HbS, counter-screened on
  HbA. Detects weak non-covalent binding in exactly the 100 µM–1 mM range that §0 of
  TARGET_PROGRAMS.md says is sufficient — no warhead required.
- Any non-covalent hit that shows HbS preference is immediately useful: it validates the face as
  ligandable, and it supplies the recognition element that the covalent arm needs.

If the covalent arm fails Gate 1 but the NMR arm finds HbS-selective binders, the program survives
with a different endgame (reversible, higher dose). If both fail, the donor face is unliganded and
that is a clean, early, cheap answer.

## 8a. What calibrates this screen

The donor face has exactly one positive control: β6 itself. Everything else about Program A is
uncalibrated — the occupancy→c_sat transfer function, whether a blocked tetramer is excluded from the
polymer, and what R-state stabilisation looks like in your hands (the confound most likely to produce
a false positive here). All three are measurable on the *acceptor* side, where four genetic positive
controls exist. See [PROBE_CAMPAIGN.md](PROBE_CAMPAIGN.md) §8; run it alongside, not afterwards.

## 9. Risks specific to this plan

- **α-amine dominance.** Mitigated by the β:α filter, site mapping, and leading with iminoboronates
  rather than salicylaldehydes.
- **The salt bridge may simply win.** The honest base rate for labelling a non-glycated,
  carboxylate-paired lysine is low. Gate 1 exists to find this out in months, not years.
- **Reversible adducts lost in workup.** Mitigated by ±NaCNBH₃ trapping and native-MS confirmation.
  Note that trapping reports where the equilibrium sits, not adduct stability — measure half-life
  separately.
- **Heme interference** in optical assays; use Soret-corrected readouts or CO-Hb.
- **Patient HbS variability.** Prefer recombinant for anything quantitative, especially the controls.
- **βLys144 co-modification** confounding the K132 peptide (§3).
- **Recombinant Hb expression is the critical path**, not the screen.

## 10. Rough shape

| phase | duration | notes |
| --- | --- | --- |
| reagents: HbA/HbS purification, recombinant K132Q / K8R / β6A | 3–4 months | critical path |
| library acquisition and QC, matched triples synthesised | parallel | ~1,500–2,000 fragments |
| Tier 1–2 primary screen + site mapping | 2 months | needs dedicated LC-MS time |
| Tier 3–4 selectivity and function | 3 months | anaerobic capability required for Tier 4 |
| non-covalent NMR arm | parallel, 2 months | needs an NMR with protein capability |

≈9–12 months to Gate 3, with 1–2 FTEs plus shared MS and NMR access.

## 11. Caveats

- **Both candidate anchors are flexible side chains with large inter-chain spread** in the same
  tetramer: βLys132 NZ is 29.0 Å² in chain B and 10.4 Å² in chain D; βLys8 NZ is 58.0 Å² and 4.9 Å².
  The rank orderings in §3 are therefore indicative, not precise. Side-chain conformer sampling (MD,
  or several structures) would firm them up, and the screen itself is the real test.
- All distances, exposures and the salt bridge come from crystal structures of the *free* tetramer,
  which is the right state (that is what the drug binds), but side-chain conformations of long
  flexible lysines are mobile and crystal packing influences them. The Lys132–Glu7 salt bridge is
  robust (8/8 chains, 4 structures); the absolute NZ exposures are softer.
- The Ito glycation assignments are from one dataset, read here via its abstract. Worth reading in
  full before committing to the K132-vs-K8 framing, since that framing is load-bearing. Note that
  their proposed carboxylate rule only reproduces for 5 of 9 mapped lysines (§1), so treat the
  dataset as evidence about individual residues rather than as a predictive model.
- Peptide masses in §3 are computed monoisotopic neutral masses for unmodified peptides; confirm
  against your own digest before building a PRM method.
- The accumulation arithmetic in §1 is presented for both healthy and disease-appropriate red-cell
  survival. The 16-day figure is a mid-range estimate; actual survival in sickle cell disease varies
  widely with genotype, hydroxyurea use and transfusion status, so model it as a distribution rather
  than a point value.
