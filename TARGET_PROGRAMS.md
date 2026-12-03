# The two target programs, in depth

[SCIENCE_REVIEW.md](SCIENCE_REVIEW.md) §6 split the idea into two coherent programs. This document
digs into each one, and it changes the recommendation.

- **Program A — donor face.** Block the β-globin A-helix surface around Val6: the side that
  *donates* Val6 into a neighbouring tetramer.
- **Program B — acceptor depression.** Block βAla70/βPhe85/βLeu88 (plus Asp73, Thr84, Thr87): the
  side that *receives* it.

Everything quantitative here is computed by `analyze_target_sites.py` across a matched structure set,
so quaternary state and the β6 mutation can be separated:

| PDB | protein | state | β6 | res. | role |
| --- | --- | --- | --- | --- | --- |
| 2HBS | deoxy HbS | T | Val | 1.7 Å | the lateral contact is formed in this lattice |
| 5E6E | CO-HbS | **R** | Val | 1.76 Å | same protein, no contact — the negative control |
| 2DN2 | deoxy HbA | T | Glu | 1.25 Å | isolates the β6 Val→Glu difference at fixed state |
| 2DN1 | oxy HbA | R | Glu | 1.25 Å | matched R-state partner to 2DN2 |

```bash
python3 analyze_target_sites.py
```

**Negative control, checked:** in R-state CO-HbS (5E6E) neither β6 Val makes any inter-chain
contact within 5.0 Å, and the same is true of β6 Glu in oxy HbA (2DN1). The contact measured in
2HBS is specific to the deoxy T-state sickle lattice, which is what makes it a target at all.

---

## 0. The finding that reframes both programs

**Neither site is a pocket. And that matters less than it sounds.**

Measured with one method across all four structures (enclosure = fraction of rays from a
water-accessible point that strike protein within 12 Å):

| site | mean enclosure | deep fraction | connected cavity |
| --- | --- | --- | --- |
| **Program A** — donor face (T and R, HbS and HbA) | **0.24–0.25** | 0.00 | ~0 Å³ |
| **Program B** — acceptor depression (T) | **0.42** | 0.01 | 0.7 Å³ |
| Program B — acceptor depression (R) | 0.43–0.46 | 0.02–0.03 | 1.0–2.1 Å³ |
| *reference:* α-cleft, the site voxelotor drugs (T) | 0.41–0.45 | 0.03–0.06 | ~0 Å³ |
| *reference:* α-cleft (R, CO-HbS) | 0.56 | 0.18 | 1.4 Å³ |
| *reference:* β heme pocket, heme removed | **0.57** | 0.30 | **162 Å³** |

Two calibrations fall out of this, and they point in opposite directions:

1. **Hemoglobin has essentially no druggable surface cavities.** The only real pocket in the
   molecule is the heme pocket, and it is occupied. The site that produced an approved drug — the
   α-cleft that voxelotor's aldehyde reaches into — scores 0.41–0.45 in the T state and has no
   measurable closed cavity either. So "there's no pocket" is not disqualifying in this system; it
   is the normal condition.
2. **Against that benchmark, Program B's site is as ligandable as the one that worked
   (0.42 vs 0.41–0.45), and Program A's is markedly worse (0.24).** The donor face is the flattest
   thing measured here — flatter than any site in hemoglobin that has ever been drugged.

### Why weak binding is nonetheless enough

The stoichiometry argument in SCIENCE_REVIEW.md §5 cuts in a direction worth stating explicitly.
To block 20% of a 5 mM target you need ~1 mM of *bound* ligand. Free ligand follows from
θ = [L]/([L]+K_d) = 0.2, i.e. [L]_free = K_d/4:

| K_d | free ligand needed | total in red-cell water | at MW 300 → dose |
| --- | --- | --- | --- |
| 100 µM | 25 µM | 1.03 mM | ~0.6 g |
| 1 mM | 250 µM | 1.25 mM | ~0.75 g |
| 10 mM | 2.5 mM | 3.5 mM | ~2.1 g |

**Anything below about 1 mM K_d is sufficient; the dose is set by MW, not by affinity.** Voxelotor
(MW 337) was dosed at 1500 mg/day for exactly this reason.

That inverts the usual medicinal-chemistry objective. This is a **fragment problem**: maximise
ligand efficiency and minimise molecular weight, and do *not* spend MW buying potency you don't
need. A 250–350 Da fragment with 100 µM–1 mM affinity is a credible endpoint for either program. A
2 kDa macrocycle with 10 nM affinity is a worse drug.

The one caveat: a weak, fast-off binder has a residence time of microseconds, so it cannot
*kinetically* shield a contact — it only shifts the equilibrium fraction of polymerization-competent
tetramers. That is the quantity that enters the solubility and nucleation calculation, so the
thermodynamic argument holds. But it is also why every hemoglobin modifier that has ever reached a
patient is **reversible-covalent**: the adduct survives the polymer's thermodynamic pull. Both
programs should assume a reversible-covalent endgame.

---

## Program A — the donor face

### What you would be blocking

The donor epitope is a face of the β-globin A-helix, and it is **not confined to the A-helix**. From
the ΔSASA ranking (SCIENCE_REVIEW.md §4), the donor side of the contact is:

```
A-helix:   Thr4 (23.8 A^2)  Pro5 (74.3)  Val6 (95.3)  Glu7 (5.0)  Ser9 (61.4)
           Ala10 (14.8)  Thr12 (8.0)  Ala13 (39.0)  Lys17 (24.2)
H-helix:   Glu121 (7.5)  Pro125 (34.4)  Val126 (16.3)
alpha:     His50 (66.6)  Ser49 (19.3)  Leu34 (18.1)
```

The H-helix C-terminal segment packs against the A-helix and contributes ~58 Å². That is a detail
none of the `start_here` documents noticed, and it matters — see the covalent handle below.

**Ser9 is the third-largest contributor** (61.4 Å², going from 62.5 Å² to 1.1 Å² — essentially fully
buried), because it packs directly against the *acceptor* chain's heme propionate: Ser9 CB sits
3.23 Å from heme O1A. The acceptor chain's heme buries 49.3 Å² at this contact and is part of the
receptacle wall.

### Geometry: what one scaffold can span

Minimum distance from the **Val6 side chain** (CB/CG1/CG2) to each addressable atom, in both
β chains of 2HBS (T-state HbS):

| atom | β B | β H | verdict |
| --- | --- | --- | --- |
| Thr4 OG1 | 4.6 Å | 4.0 Å | same scaffold |
| Ser9 OG | 6.0 Å | 5.1 Å | same scaffold |
| Pro5 CG | 6.0 Å | 6.1 Å | same scaffold |
| Ala10 CB | 6.3 Å | 5.3 Å | same scaffold |
| **Lys132 NZ** | **8.4 Å** | **9.4 Å** | short linker |
| Ala13 CB | 10.6 Å | 10.0 Å | needs a linker |
| Thr12 OG1 | 10.8 Å | 10.2 Å | needs a linker |
| His2 NE2 | 14.3 Å | 10.1 Å | mobile; unreliable |
| Val1 α-amine | 13.2 Å | 16.1 Å | out of reach |
| Lys17 NZ | 15.2 Å | 13.5 Å | out of reach |

So a compact ligand reaches **Val6 + Thr4 + Pro5 + Ser9 + Ala10**, every one of them within 6.3 Å.
Those five residues bury **270 Å² of the ~496 Å² per side — 54% of the donor-side footprint** — and
they include the largest contributor (Val6, 95 Å²), the second (Pro5, 74 Å²), the third (Ser9,
61 Å²) and the only polar specificity determinant (Thr4). That is a genuinely good sub-epitope: you
do not need the whole interface, and the part you can reach is the part that matters.

It also kills two ideas outright. **A tri-anchor clamp spanning to Lys17 is not possible** (13.5–15.2 Å),
and **a voxelotor-style tether to the β-chain Val1 α-amine cannot reach the donor face either**
(13.2–16.1 Å). Anyone designing against the TPVEKS stretch on paper will propose both; the geometry says no.

### The covalent handle

Neither site has a cavity, so potency on a flat surface realistically needs a tether. Nucleophiles
within 12 Å of the donor face (2HBS, β chain B):

| distance | residue | type |
| --- | --- | --- |
| 0.0 Å | Thr4 OG1, Ser9 OG | in the site; H-bond partners, poor nucleophiles |
| **5.2 Å** | **Lys132** | **Lys ε-amine** |
| 6.1 Å | Thr12 | Thr hydroxyl |
| 7.3 Å | Thr123, Tyr130 | hydroxyl / phenol |
| 8.0 Å | Lys8 | Lys ε-amine |
| 10.4 Å | Lys17 | Lys ε-amine |
| 10.6 Å | His2, Val1 N-terminus | imidazole / α-amine |

**βLys132 sits 5.2 Å from the nearest donor-face atom and 8.4 Å from Val6 itself** (4.7–5.2 Å from
the face across chains and structures). It is on the H-helix segment that forms part of the epitope.
That is the anchor this program should be built around: a small recognition element over
Thr4/Pro5/Val6/Ser9/Ala10, with a short reversible-covalent arm to Lys132. The 8.4 Å reach is two or
three bonds of linker — compatible with staying under 400 Da.

Note also that **Lys8 is 8.0 Å away in space** even though it buries nothing at the contact. So
`start_here/2.md`'s instinct about Lys8 was not worthless — it is a usable *tether point*, just not a
contact residue. The correction in SCIENCE_REVIEW.md §3.4 stands (don't design the epitope around
it) with that refinement.

Caveat: βHis2 ranges from 3.8 Å (chain H) to 10.6 Å (chain B) across chains and structures. The
β N-terminal residues 1–2 are mobile, so His2 is a reachable but unreliable anchor.

### Selectivity — this is Program A's real asset

**The hot spot is the mutation.** Residue 6 is Val in HbS and Glu in HbA, and the difference is
large: side-chain SASA 108–111 Å² (Val) versus 130–154 Å² (Glu), hydrophobic versus charged. A
hydrophobic recognition element complementary to Val6 will not bind Glu6.

That makes Program A the only route here that gets **intrinsic molecular selectivity for the mutant
protein for free**. No approved or investigational anti-sickling agent has this. Voxelotor,
mitapivat, etavopivat, hydroxyurea and HbF inducers all act on normal hemoglobin or normal red-cell
biology; their therapeutic index comes from dose, not from molecular discrimination. A donor-face
ligand would be first-in-class in that specific sense, and it is the strongest scientific argument
this project has.

What it does **not** get is conformational selectivity. Residue 6 SASA is 107.9 Å² in T-state HbS and
110.8 Å² in R-state HbS — unchanged. `start_here/1.md`'s plan to buy specificity from T-state
selectivity does not work at this site. It doesn't need to: the ligand's job is to block
polymerization, and binding the R state too is harmless as long as oxygen transport is untouched.

### Safety — functionally quiet real estate

| from the donor face to… | distance |
| --- | --- |
| heme iron (same chain) | **30.7 Å** |
| 2,3-BPG effector site | **21.1 Å** |

The donor face is remote from every part of hemoglobin's allosteric machinery. A ligand there is
*mechanistically unable* to left-shift the oxygen dissociation curve the way voxelotor did, because
it touches neither the heme, nor the BPG site, nor the α-chain N-terminus. Given that O₂-affinity
liability is what withdrew Oxbryta and is the dominant risk in this target class, this is a serious
advantage and should be stated in any pitch.

### The campaign

Not a docking campaign — there is nothing to dock into. A tethering campaign:

1. Express recombinant HbS (or use purified patient HbS) and a βVal6→Glu control.
2. **Covalent fragment screen** against βLys132: screen a library of weak amine-reactive fragments
   (salicylaldehydes, 2-formylphenoxyacetic acids, activated ketones) by intact-protein MS for
   adduct formation, counter-screened on HbA. You are selecting for fragments whose recognition
   element reads Val6, using the Lys132 adduct as the readout.
3. Map adduct sites by tryptic digest LC-MS/MS; require β Lys132 over the other 43 lysines and over
   the α N-termini.
4. Elaborate hits toward Thr4's hydroxyl (an H-bond *acceptor* — that is the interaction Asp73 makes)
   and the Ser9/Ala10 shelf. Keep MW under ~400.
5. Readout: deoxy-HbS solubility (c_sat) and delay time, HbS versus HbA.

**Kill criteria.** No fragment reaching >10% βLys132 occupancy at ≤1 mM after 4 h; or no measurable
HbS-over-HbA preference once adduct-matched; or c_sat unchanged at 20% occupancy.

### Honest risk

The site is the flattest in hemoglobin (enclosure 0.24, no cavity). Covalent tethering is the only
plausible way to get occupancy there, and tethered-fragment campaigns on featureless surfaces fail
more often than they succeed. This is the higher-risk, higher-differentiation program.

---

## Program B — the acceptor depression

### What you would be blocking

The acceptor side of the same contact: βAla70, βPhe85, βLeu88 forming the hydrophobic receptacle,
with βAsp73 accepting Thr4's hydrogen bond and βThr87 contributing the largest buried area.

```
Thr87 (65.1 A^2)  Asp79 (58.6)  Asp73 (58.5)  heme (49.3)   Asn80 (42.6)
Thr84 (29.8)      Lys95 (26.7)  Leu88 (22.9)  Gly69 (19.0)  His77 (19.0)
Leu91 (18.7)      Gly83 (18.2)  Ala70 (16.7)  Glu90 (16.6)  Lys66 (15.7)
Phe85 (4.8)
```

### Ligandability — the best available in this system

Enclosure 0.42 in the T state, versus 0.41–0.45 for the α-cleft that voxelotor drugs. **This site is
as ligandable as the only site in hemoglobin that has ever yielded an approved drug.** It is a
shallow hydrophobic depression rather than a cavity (connected volume 0.7 Å³), but so is the
α-cleft.

How shallow: in the free tetramer **Ala70 has 16.7 Å² of accessible surface and Phe85 has 4.8 Å²**,
and on polymerization both go to **0.0**. They are nearly buried before the contact even forms — the
residues that give this site its name contribute the least surface to it. The receptacle is built as
much from Asp73, Thr84, Thr87 and the heme edge as from the hydrophobic triad.

Worth correcting something in SCIENCE_REVIEW.md §4: I described the acceptor pocket as "cryptic",
implying it opens. It does not. There is no closed cavity in the free tetramer in *either*
quaternary state, in HbS or HbA. The "pocket" is formed by the two tetramers *together* — βPhe85 is
already buried (SASA 1.8–4.8 Å²) and stays buried. So this is not an ensemble-docking problem
either; it is a shallow-surface problem, like the α-cleft.

### Validation — this is Program B's real asset

Three independent human-genetic lines of evidence say this face controls the contact:

- **βThr87 → Gln** is how HbF resists polymerization (γ87 Gln) and is the engineered substitution in
  **lovo-cel/Lyfgenia** (β^T87Q), an FDA-approved therapy. Thr87 is the largest acceptor-side
  contributor (65 Å² buried, 103 Å² exposed in the free tetramer).
- **βAsp73 → Asn** is **Hb Korle-Bu**, a natural variant that inhibits polymerization. Asp73 buries
  58 Å² and accepts the Thr4 hydrogen bond.
- **β85 and β88 substitutions** change polymerization in the predicted directions (β85 Trp/Ala/Thr
  inhibit, β88 Ala raises the gelation concentration).

Nothing comparable exists for the donor face beyond β6 itself. If you want a target that is already
de-risked biologically, this is it.

### Covalent handles — plentiful

| distance | residue | type |
| --- | --- | --- |
| 6.0 Å | Thr84 | Thr hydroxyl |
| 6.5 Å | Ser89 | Ser hydroxyl |
| **6.7 Å** | **Thr87** | **Thr hydroxyl — the validated position** |
| 8.3 Å | Ser72 | Ser hydroxyl |
| 8.6 Å | Lys82 | Lys ε-amine |
| 9.2 Å | Lys66 | Lys ε-amine |
| 9.3 Å | Lys95 | Lys ε-amine |
| 11.4 Å | Cys93 | Cys thiol |

Lys66 and Lys95 are both genuine interface residues (16 and 27 Å² buried) *and* addressable amines —
a better combination than anything on the donor side.

> **Retraction.** An earlier revision of this section claimed βCys93 is "state-dependent in the right
> direction" and would give a ~5× T-selective thiol warhead. **Withdraw that.** Two problems. First,
> the number was whole-residue SASA; on the SG atom alone it is 5.8–7.7 Å² (T) versus **0.0 Å²** (R).
> Second and more important, static crystallographic accessibility is not reactivity, and the
> experimental literature runs the other way — βCys93 is *more* reactive in oxy/R hemoglobin, which
> is why S-nitrosylation forms on oxygenation. Inferring warhead selectivity from a SASA ratio was
> unsound.
>
> βCys93 is disqualified here for an independent and stronger reason: **modifying it perturbs
> allostery.** N-ethylmaleimide at βCys93 raises O₂ affinity, lowers cooperativity and reduces the
> Bohr effect. It is hemoglobin's most convenient conjugation handle and the worst possible one for
> this target, because it breaks the very property any acceptor-side ligand has to preserve. See
> [PROBE_CAMPAIGN.md](PROBE_CAMPAIGN.md) §4.

### Safety — the problem

| from the acceptor depression to… | distance |
| --- | --- |
| heme iron (same chain) | **8.2 Å** |
| **His92 (F8), the proximal heme ligand** | **4.0 Å** |
| His143, 2,3-BPG contact | 5.1 Å |
| Lys82, 2,3-BPG contact | 6.6 Å |
| Tyr145, T-state C-terminal salt bridge | 8.4 Å |
| His63 (E7), distal heme histidine | 8.6 Å |
| 2,3-BPG site centroid | 15.7 Å |

And the heme is not merely nearby — **it is part of the site.** The acceptor chain's own heme buries
49.3 Å² when the contact forms, with the donor chain's Ser9 CB 3.23 Å from a heme propionate oxygen.
The heme edge forms one wall of the receptacle. A ligand that occupies this depression is, almost by
construction, a heme-edge binder.

This site is **inside hemoglobin's allosteric machinery.** It is 4 Å from the histidine that
coordinates the heme iron, 5–7 Å from the 2,3-BPG effector contacts, and 8 Å from the C-terminal
salt bridge that stabilises the T state. βPhe85 and βLeu88 are F-helix / EF-corner residues: they
*are* the heme pocket wall.

A ligand that binds here and does not perturb oxygen affinity would be a pleasant surprise. The
liability that withdrew voxelotor is, structurally, the default outcome at this site. That is the
single most important thing this analysis says about Program B, and it is not something the
genetics tells you — β^T87Q works precisely *because* it is a genetic substitution in a folded
chain, not a ligand wedged against the F helix.

### Selectivity — none at the sequence level

Every acceptor-site residue is identical in HbA, HbF and HbS. There is **zero** sequence-level
discrimination available. In a homozygous SS patient that is largely moot (little HbA is present),
but it means the ligand binds all hemoglobin in every red cell of every genotype, including carriers
and transfused patients — while sitting next to the heme. Combined with the safety geometry above,
this is the program's core weakness.

Conformational selectivity is modest but real and in the favourable direction: Ala70 SASA 16.7 Å²
(T) → 8.3 Å² (R), Phe85 4.8 → 1.8 Å². The site is roughly twice as open in the T state. Not enough
to design around, but enough to measure.

### The campaign

1. Fragment screen (SPR or ligand-observed NMR) against deoxy-HbS, with oxy-HbS as the competition
   counter-screen; the ~2× T-preference means you can select for it.
2. Because the site is shallow, go straight to **reversible-covalent fragments targeting βLys66 or
   βLys95**, with intact-protein MS adduct readout.
3. **O₂ equilibrium curves on every hit, from the first screening triage, not at lead optimisation.**
   This is the program's gating assay, not a late counter-screen. Any compound that shifts p50 or
   the Hill coefficient is dead.
4. Phenotype anchor: ask whether chemical occupancy of the acceptor face reproduces the β^T87Q effect
   on c_sat. This is also the program's best use as a *tool* — the genetics predicts the answer, so
   it is a real test of the chemistry rather than of the hypothesis.

**Kill criteria.** Any p50 shift >3 mmHg or Hill-coefficient change >0.2 at the occupancy that
affects c_sat. Given the 4.0 Å proximity to His92, expect to hit this.

---

## Head to head

| | **A — donor face** | **B — acceptor depression** |
| --- | --- | --- |
| ligandability (enclosure) | 0.24 — flattest in Hb | **0.42 — equals the voxelotor site** |
| closed cavity | none | none |
| buried area available to a compact ligand | **270 of ~496 Å² (54%)** | ~190 of ~496 Å² (38%) |
| covalent handle | Lys132, 5.2 Å from the face / 8.4 Å from Val6 | **Lys66 / Lys95 / Thr87 at 6.7–9.3 Å** |
| HbS vs HbA selectivity | **intrinsic — the hot spot is the mutation** | none; residues identical |
| T vs R selectivity | none (SASA 108 vs 111 Å²) | modest, ~2× more open in T |
| human genetic validation | β6 itself | **β^T87Q (approved), Korle-Bu, γ87Q, β85, β88** |
| distance to heme iron | **30.7 Å** | 8.2 Å |
| distance to proximal heme His92 | far | **4.0 Å** |
| O₂-affinity risk (the voxelotor liability) | **structurally insulated** | high — default outcome |
| dominant risk | can anything bind a 0.24-enclosure surface? | can anything bind here without breaking O₂ transport? |

## Recommendation

**Run Program A as the lead, and Program B as a tool-compound effort rather than a drug program.**

The reasoning is not that A is the easier chemistry — it plainly is not. It is that the two programs
fail for different reasons, and A's failure mode is recoverable while B's is not:

- If Program A's surface turns out to be unliganded, you learn that from a covalent fragment screen
  in a few months and you have lost a screen.
- If Program B produces a potent binder that shifts p50, you have rebuilt voxelotor's liability into
  a molecule with no selectivity for the mutant protein — and you will likely only find out late,
  because the genetics will keep telling you the target is validated. Being 4.0 Å from the proximal
  heme ligand is a structural fact that no amount of medicinal chemistry removes.

Program A's two assets — **intrinsic HbS selectivity** and **30 Å of insulation from the oxygen
machinery** — are exactly the two things every existing anti-sickling small molecule lacks. That is
the differentiated position, and it is worth paying the ligandability risk for.

Use Program B for what its genetics makes it good at: a chemical probe to test whether occupying the
acceptor face reproduces β^T87Q, which also validates the assay cascade that Program A will need.
That campaign is designed in **[PROBE_CAMPAIGN.md](PROBE_CAMPAIGN.md)** — and the case for running it
is stronger than it looks here, because two of its four possible outcomes bear directly on Program A,
and it is the only place the occupancy→phenotype transfer function can be calibrated against genetic
ground truth.

## The uncomfortable conclusion

Both programs are **stoichiometric**: they require ~1 mM of drug inside red cells, i.e. roughly a
gram a day, forever. Look at what has actually worked in sickle cell disease and the pattern is hard
to miss — the successes are **sub-stoichiometric or catalytic**:

- hydroxyurea and HbF inducers act transcriptionally;
- mitapivat and etavopivat act on an enzyme (PKR) present at micromolar, not millimolar;
- exa-cel and lovo-cel change the gene once.

The one stoichiometric mechanism that reached the market — voxelotor — needed 1.5 g/day and was
withdrawn. That is not a coincidence: a stoichiometric mechanism against a 5 mM target forces a
high dose, a high dose narrows the therapeutic window, and hemoglobin is a protein where narrow
windows kill people.

This does not make Program A wrong. It does mean the project should state the stoichiometric
burden up front as its central liability, and that if the covalent fragment screen on βLys132 comes
back empty, the correct next move is not a bigger molecule — it is a different mechanism.

**Partial update.** The "stoichiometric, ~1 g/day" framing above holds for a *reversible* binder. An
*irreversible* adduct accumulates over the red cell's lifetime, so you need only supply the turnover
loss rate, which cuts the dose by ~7–8× in sickle cell disease (and ~250× at healthy red-cell
survival — but the disease shortens red-cell life to 10–20 days, which is most of the advantage
gone). HbA1c is both the existence proof and the cautionary tale. See
[SCREEN_DESIGN.md](SCREEN_DESIGN.md) §1 for the arithmetic and the safety trade-offs, which are
serious. It softens this conclusion; it does not overturn it.

## Caveats

- The lateral contact geometry comes from crystal packing in 2HBS. It reproduces the literature
  contact and the Thr4–Asp73 hydrogen bond, but crystal packing is a model for the fiber. Repeat
  against a fiber reconstruction before committing.
- Enclosure and cavity volumes are from this repo's own stdlib implementation
  (`shared/structure.py`), validated against the heme pocket as a positive control (0.57, 162 Å³)
  and a flat surface as a negative. Absolute values are method-dependent; the *comparisons* within
  the table are like-for-like and are what the argument rests on.
- SASA excludes waters. Heme is included except where noted.
- Both programs assume a blocked tetramer is excluded from the polymer. If a ligand-bound tetramer
  copolymerizes the way HbA partially does, occupancy buys proportionally less than the HbF
  benchmark suggests. Worth testing early with a copolymerization assay.
