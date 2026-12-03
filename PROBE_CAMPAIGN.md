# The acceptor-side tool compound campaign

Design for the Program B effort recommended in [TARGET_PROGRAMS.md](TARGET_PROGRAMS.md): a
**chemical probe** against the βAla70/βPhe85/βLeu88 acceptor depression — not a lead series.

Program B has all the human genetic validation (β^T87Q is in an approved therapy, Hb Korle-Bu at
Asp73, γ87Gln in HbF) and a disqualifying drug liability (4.0 Å from the proximal heme histidine,
with the heme itself burying 49 Å² at the contact). That combination is a poor drug target and an
unusually good probe target, for the reasons in §2.

---

## 1. What the probe is for

**One question, sharply posed:**

> The genetics says the acceptor *position* can be blocked without allosteric cost.
> Can **chemistry** block it without allosteric cost?

β^T87Q answers the first half. The variant is "almost as potent an inhibitor of HbS polymerization
as γ-globin" and its oxygen affinity is normal — p50 ≈ 31.1 mmHg versus 32.7 for wild-type β in
transgenic mice, described as within the wild-type range. So a *substitution in a folded chain* at
this position delivers anti-polymerization activity at no measurable cost to oxygen transport.

Whether a *ligand* can do the same is a completely different question, because a ligand has to sit
against the F helix and the heme edge rather than be built into the fold. That is what the probe
tests, and nothing in the genetics predicts the answer.

Three secondary questions the same reagents answer, all of which matter to Program A:

2. **Is a face-blocked tetramer excluded from the polymer, or does it copolymerize?** This sets how
   much each percent of occupancy is worth, and it is currently assumed rather than measured in both
   programs (flagged as a caveat in TARGET_PROGRAMS.md). Measurable directly — §6, E5.
3. **What is the occupancy → phenotype transfer function?** The ~30th-power concentration dependence
   predicts enormous leverage from partial occupancy. Never tested with a ligand.
4. **Does the assay cascade work?** Program A will need all of these assays on a site with *no*
   positive controls. Here there are four genetic ones. Commission the cascade where ground truth
   exists.

**Success is a definitive answer, including a negative one.** A probe showing that acceptor-face
occupancy inevitably shifts p50 would kill Program B, be publishable, and sharpen Program A's risk
model. That is a good outcome, not a failed campaign.

## 2. Why the constraints invert

Nearly everything that disqualifies Program B as a drug program is irrelevant to a probe, and the
reagents ruled out earlier in this repo come back onto the menu:

| constraint | as a drug | as a probe |
| --- | --- | --- |
| oral bioavailability | required | irrelevant |
| red-cell permeability | required | irrelevant (purified Hb; hypotonic loading for cell work) |
| molecular weight | ≤400 Da, dose-driven (SCREEN_DESIGN.md §1) | **unconstrained** |
| gram-scale stoichiometry | fatal | irrelevant |
| 4.0 Å from His92 | disqualifying | **the thing being measured** |
| NHS esters, maleimides, bifunctional crosslinkers | excluded (SCIENCE_REVIEW.md §3.5) | **fine** |
| macrocyclic peptides, display-derived binders | excluded on dose grounds | **preferred** |
| irreversible chemistry | a safety liability | **an advantage** — see §5 |

What a probe needs instead, and a drug does not:

- **A defined binding site**, confirmed structurally. Non-negotiable.
- **A matched inactive control compound** — same chemistry, same anchor, recognition element
  disabled. The single most common reason chemical-probe literature fails to replicate.
- **Measured occupancy**, not inferred from concentration.
- **Interpretability**: the block must be attributable to occupying *this face*. A reagent that
  inhibits polymerization by sheer bulk teaches nothing — which is why nanobodies and other
  protein binders are rejected in §5 despite being easy to make.

## 3. The two poles the experiment sits between

Unusually, both reference points already exist in the literature, which makes the central experiment
interpretable on day one.

| pole | what it is | p50 / cooperativity | polymerization |
| --- | --- | --- | --- |
| **β^T87Q** (genetic) | Thr87→Gln, as in HbF and lovo-cel | **normal** (≈31.1 vs 32.7 mmHg, mouse) | strongly inhibited |
| **NEM–βCys93** (chemical) | N-ethylmaleimide on the reactive thiol | **raised affinity, lowered cooperativity, reduced Bohr effect** | — |

So: a genetic change at the acceptor face costs nothing allosterically; a convenient chemical
modification nearby costs a great deal. **The probe's job is to find out which pole chemical
occupancy of the acceptor face resembles.** Run both as controls in every oxygen-binding
measurement.

Caveat, stated because the campaign leans on it: the β^T87Q p50 figures come from transgenic-mouse
examples in a patent, not a human study, and mouse p50 (~32 mmHg) differs from human (~26 mmHg).
Confirm on recombinant human β^T87Q in-house before treating it as the benchmark.

## 4. Anchor selection — and why not the obvious one

Measured on 2HBS β chain B (`analyze_target_sites.py`, plus the anchor comparison below). "Buried at
contact" is from the ΔSASA ranking in SCIENCE_REVIEW.md §4.

| handle | SASA | → face | → heme Fe | → His92 | → BPG site | buried at contact | nearby carboxylate | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **βLys95 NZ** | 29.5 Å² | 9.3 Å | **12.7 Å** | 9.0 Å | 22.7 Å | **26.7 Å²** | Asp94, 4.94 Å | **primary** |
| βLys66 NZ | 37.2 Å² | 9.2 Å | 8.5 Å | 9.8 Å | 28.0 Å | 15.7 Å² | none | **backup** |
| βThr87 OG1 | 45.5 Å² | 6.7 Å | 13.3 Å | 9.9 Å | 19.0 Å | **65.1 Å²** | none | ideal site, poor nucleophile |
| βThr84 OG1 | 9.6 Å² | 6.0 Å | 15.7 Å | 13.8 Å | 14.6 Å | 29.8 Å² | none | poor nucleophile, low exposure |
| βLys82 NZ | 17.5 Å² | 8.6 Å | 16.6 Å | 13.8 Å | **4.8 Å** | 0 | none | **rejected — it *is* the 2,3-BPG site** |
| βLys144 NZ | 23.0 Å² | 9.7 Å | 15.9 Å | 11.4 Å | 15.2 Å | 0 | Glu90, 3.06 Å | **rejected — T-state salt-bridge network** |
| βLys65 NZ | 33.4 Å² | 10.7 Å | 14.9 Å | 16.5 Å | 29.9 Å | 0 | Asp21, 2.90 Å | not at the contact |
| βCys93 SG | 7.1 Å² | 11.4 Å | 12.7 Å | **7.1 Å** | 18.3 Å | 0 | Asp94, 3.57 Å | **rejected — see below** |

**βLys95 is the anchor.** It buries the most surface at the contact of any addressable amine
(26.7 Å²), sits 9.3 Å from the face — a trivial linker for a probe — and is the furthest of the
viable amines from the heme iron. Asp94 at 4.94 Å is too distant to be a hard salt bridge, so
reactivity should be workable. βLys66 is the backup: more exposed and carboxylate-free (hence a
known glycation site, so demonstrably reactive), but 8.5 Å from the heme iron.

**βCys93 is rejected, and this is the important design decision.** It is hemoglobin's reactive
thiol, the standard handle for Hb bioconjugation, far more selective than any lysine (αCys104 is
0.0 Å² and βCys112 3.2 Å² exposed, so βCys93 at 7.1 Å² is the only accessible cysteine), and it
would make the chemistry trivial. Use it anyway and the campaign is worthless: **NEM at βCys93
raises O₂ affinity, lowers cooperativity and reduces the Bohr effect.** The anchor would produce the
exact artefact the probe exists to measure. Its 7.1 Å proximity to His92, the proximal heme ligand,
is the structural reason.

I had earlier described βCys93 as a T-state-selective warhead site. That was wrong twice over and is
retracted in TARGET_PROGRAMS.md: the SASA figure was whole-residue rather than SG (5.8–7.7 Å² in T,
0.0 Å² in R on SG alone), and static accessibility is not reactivity — experimentally βCys93 is
*more* reactive in oxy/R hemoglobin, which is why S-nitrosylation forms on oxygenation.

## 5. Modality: two arms

### Arm 1 — macrocyclic peptide with genetic counter-selection

mRNA display (RaPID-type) or phage display against **deoxy-HbS**, which is tractable anaerobically.
Macrocycles are the modality that actually works on shallow, cavity-free protein surfaces, and for a
probe their molecular weight costs nothing.

The selection scheme is where the genetics earns its keep. Rather than using the variants only as
controls, **use them as the selection filter**:

1. Positive selection on deoxy-HbS.
2. Negative selection on **oxy-HbS** → enriches T-state-selective binders.
3. Negative selection on recombinant **β^T87Q** and **β73N (Korle-Bu)** → *a binder whose
   affinity is lost on T87Q or D73N is, by construction, binding the acceptor face.*

Step 3 converts the site-assignment problem — normally the hardest part of a display campaign — into
a selection pressure. Both epitope residues are amply solvent-exposed (Thr87 103.3 Å², Asp73
82.0 Å²), so the counter-selection is chemically meaningful rather than nominal.

### Arm 2 — covalent small-molecule probe anchored at βLys95

Fragment screen on deoxy-HbS → crystallography → elaborate toward βLys95 with an amine-reactive
tether. Lower probability than Arm 1, higher information if it works, because it also answers
whether a *small molecule* could ever engage this face — which is what Program B would need were it
ever revived as a drug program.

### Why covalent, for a probe, is a practical necessity rather than a choice

This is the non-obvious logistics point that shapes the whole campaign.

**Polymerization assays require near-physiological hemoglobin — roughly 3 mM (20+ g/dL).** A
non-covalent probe would therefore need to be present at millimolar concentrations to reach useful
occupancy: milligrams of a display-derived macrocycle per assay, plus a large free-ligand background
that confounds both the solubility measurement and the oxygen-binding curve.

A covalent probe decouples the two steps entirely:

> label at 50–100 µM → purify away all free probe → **concentrate to 3 mM at known, uniform
> occupancy** → assay.

That gives 100%-occupancy material with zero free ligand, which is the cleanest possible input to
both c_sat and the oxygen equilibrium curve. For a tool compound, where irreversibility carries no
safety penalty, there is no reason not to do this.

### Rejected modalities

- **Nanobodies / affibodies / Fabs.** Easy to raise against Hb, but a 13 kDa domain blocks
  polymerization by bulk. The result would not be attributable to occupying the acceptor face, which
  defeats the purpose.
- **βCys93 conjugates.** §4.
- **Bifunctional crosslinkers spanning the fiber contact.** Tempting, but they would report on the
  assembled polymer rather than the free tetramer the drug would bind.

## 6. Experiments, in order of decisiveness

### E1 — occupancy and site, quantified

Intact-protein LC-MS for stoichiometry; tryptic LC-MS/MS for site. For a βLys95-anchored probe the
diagnostic peptide is the missed-cleavage species spanning Lys95. **Pass: ≥90% single-site
occupancy at βLys95, <5% at any other site.** A probe cannot do its job at partial or ambiguous
occupancy.

### E2 — structure

Co-crystal with deoxy-HbS, or cryo-EM. **Non-negotiable.** HbS crystallises well — 2HBS exists —
so this is realistic. If the probe turns out to bind the α-cleft or the heme pocket instead, that
is the single most valuable thing the campaign could discover, and nothing else will reveal it.

### E3 — polymerization, benchmarked against the genetics

- **c_sat** by ultracentrifugation of deoxy-HbS (N₂/dithionite), 4 °C vs 37 °C.
- **Delay time** by turbidity at 700 nm after temperature-jump deoxygenation.
- Benchmarks on the same day, same prep: unmodified HbS, recombinant **β^T87Q**, **β73N**, and an
  **HbF/HbS mixing series** to calibrate the occupancy axis against a known inhibitor.
- Plot against **measured** occupancy from E1.

**Pass: c_sat shifts toward the β^T87Q value in proportion to occupancy.**

### E4 — the decisive experiment: does occupancy cost oxygen affinity?

Full oxygen equilibrium curves (p50, Hill n, Bohr effect) on, in one session:

| sample | role |
| --- | --- |
| unmodified HbS | baseline |
| probe-labelled HbS, ~100% occupancy | the question |
| **matched inactive analog**, same occupancy at the same lysine | **controls for the anchor itself** |
| recombinant β^T87Q | genetic pole: blocked face, normal p50 |
| NEM–βCys93 HbA | chemical pole: what perturbation looks like |
| βK95R + probe | anchor knockout; probe cannot label |

The matched inactive analog is the experiment's backbone. If *it* also shifts p50, the shift comes
from acylating βLys95, not from occupying the face — a completely different conclusion.

### E5 — exclusion versus copolymerization

The measurement both programs depend on and neither has.

Mix fully-labelled HbS with unlabelled HbS at known ratios, deoxygenate, polymerize, pellet the
fiber, and quantify the labelled:unlabelled β-chain ratio in pellet versus supernatant by LC-MS (the
adduct mass separates them). Calibrate against **HbF/HbS** (excluded) and **HbA/HbS** (partially
incorporated) run the same way.

Output: a partition coefficient that converts occupancy into effective polymerizable concentration —
the missing term in the c⁻³⁰ leverage argument.

### E6 — mechanism deconvolution, which is easy to get wrong

**"Inhibits polymerization" is not evidence of steric blockade.** The field's best-characterised
anti-sickling mechanism is R-state stabilisation, and R-state Hb does not polymerize at all — so an
R-stabilising probe reproduces every E3 readout while telling you nothing about the acceptor face.
Voxelotor stabilises R *even when deoxygenated*, so running the assay anaerobically does not control
for it.

Required:

- Assess the quaternary state of the deoxy probe–Hb complex directly (UV-vis/CD signatures, or
  BPG-responsiveness of p50).
- Run a known R-stabiliser (5-HMF, or voxelotor as a research compound) as a mechanistic comparator,
  so you know what the R-stabilisation signature looks like in your hands.
- Require the c_sat effect to exceed what the measured p50 shift alone predicts.

Then separate nucleation from elongation: delay-time versus occupancy reports on nucleation, and
fiber morphology by AFM or cryo-EM reports on elongation. Also test whether the probe dissolves
pre-formed fibers or only prevents their formation.

## 7. Every outcome is informative

| c_sat rises? | p50 shifts? | conclusion |
| --- | --- | --- |
| yes | **no** | **Program B is alive as a drug target** — the heme-proximity concern was overstated. The most consequential possible result |
| yes | yes | the site is intrinsically coupled to allostery. Program B is dead as a drug target; definitive and publishable |
| **no** | no | a ligand cannot block this face even at full occupancy. Kills B, and weakens the "block the contact" thesis generally — including Program A |
| no | yes | the probe is an R-stabiliser that misses the face. Check E2; probably a failed probe rather than a result |

Note that two of the four outcomes bear directly on Program A. That is the actual argument for
running this campaign.

## 8. Why this de-risks Program A regardless of outcome

This is not a second drug program competing with the first. It is the control experiment for it.

- E5 measures the **exclusion coefficient** that Program A's entire occupancy argument assumes.
- E3 calibrates the **occupancy → c_sat transfer function** against genetic ground truth, so when
  Program A produces a weak donor-face binder you will know how to interpret it.
- E4 commissions the oxygen-binding cascade, with both poles in hand, before Program A needs it on a
  site with no controls.
- E6 establishes the R-stabilisation signature in your own hands — the confound most likely to
  produce a false positive in Program A.

Program A's donor face has exactly one positive control: β6 itself. Everything else about that
program is uncalibrated. This campaign is where the calibration comes from.

## 9. Reagents

| reagent | purpose |
| --- | --- |
| HbS (patient or recombinant) | target |
| HbA | comparator |
| **recombinant β^T87Q** | the genetic pole; the campaign's benchmark |
| **recombinant β73N** (Hb Korle-Bu) | second genetic positive; display counter-selection |
| recombinant β85W, β88A | polymerization-inhibiting controls with known directionality |
| **βK95R** | anchor knockout |
| NEM–βCys93 HbA | the chemical perturbation pole |
| HbF | exclusion reference for E5 |
| 5-HMF or voxelotor | R-stabilisation mechanistic comparator |
| **matched inactive probe analog** | the control that makes the probe a probe |

Recombinant human Hb with correct N-terminal processing needs co-expression with methionine
aminopeptidase (Shen/Ho *E. coli* system); this is the critical path, as in SCREEN_DESIGN.md.

## 10. Probe criteria

Adapted from the usual chemical-probe standards (SGC / Chemical Probes Portal), because the standard
potency criterion does not transfer:

| criterion | standard | here |
| --- | --- | --- |
| potency | <100 nM | **not applicable** — a covalent probe pre-labelled to ≥90% occupancy makes affinity moot |
| selectivity | >30× over related targets | ≥20:1 site selectivity within hemoglobin, by LC-MS/MS |
| matched negative control | required | required, same anchor and chemistry |
| structural confirmation | desirable | **required** (E2) |
| cell activity | required | optional; purified-protein conclusions are the deliverable |

The deliverable is a **defined site at known occupancy**, not potency.

## 11. Risks

- **Selection finds the α-cleft instead.** Hemoglobin's one semi-pocket is a magnet. Mitigated by
  the T87Q/D73N counter-selection in §5 and by E2.
- **The probe is an R-stabiliser.** Explicitly handled by E6; the most likely false positive.
- **Anchor acylation perturbs function by itself.** Handled by the matched inactive analog and βK95R.
- **βLys95 may be insufficiently reactive** (Asp94 at 4.94 Å). Fall back to βLys66, accepting its
  8.5 Å proximity to the heme iron and controlling for it with the inactive analog.
- **Patient HbS heterogeneity.** Use recombinant for anything quantitative.
- **Millimolar protein requirement** for polymerization assays constrains material budgets even with
  the covalent strategy, because every condition needs its own labelled, purified, concentrated prep.

## 12. Caveats

- The β^T87Q oxygen-affinity benchmark is mouse data from a patent (§3). Reproduce in-house on human
  recombinant protein before relying on it.
- The NEM–βCys93 effect direction is reported to reverse in some hemoglobin backgrounds (e.g. Hb
  Cowtown, β146His→Leu), so run the control in the same background as the probe.
- All distances and exposures come from crystal structures of the free tetramer, with the usual
  caveats about mobile side-chain conformers; βLys95 and βLys66 are long flexible side chains.
- The acceptor depression has no closed cavity in either quaternary state (TARGET_PROGRAMS.md), so
  there is a real possibility that nothing binds it with useful occupancy. That is outcome 3 in §7
  and it is worth knowing.
