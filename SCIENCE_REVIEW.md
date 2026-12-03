# Science review

A critical pass over `README.md`, `start_here/1-3.md` and the prediction scripts, with the
structural claims checked against the actual deoxy-HbS crystal structure (PDB **2HBS**).

Everything in [§4](#4-what-the-structure-actually-says) was computed in this repo from 2HBS by
`predict_patch_from_structure.py` — the numbers are reproducible, not quoted from memory.

---

## 1. Verdict

The **premise is sound**: β6 Val is a genuine hot spot of the HbS lateral contact, it buries ~86% of
its surface on polymerization, and the contact is small enough (~470 Å² per side) to be in range for
a well-designed ligand. The high-order concentration dependence of polymerization means you do *not*
need stoichiometric blockade to matter ([§5](#5-the-number-that-makes-or-breaks-this)).

The **execution has three problems that invalidate the current conclusions**:

1. The candidate patch **KSAVTALWG** is an artifact of a scoring function that has no physical
   meaning. It is not supported by structure.
2. `predict_nearby_aminos.py` **inserts four residues** instead of masking existing ones, so every
   sequence in `artifacts/nearby_aminos.txt` is a 151-residue insertion mutant, not β-globin.
3. The three chosen anchor residues are partly the wrong ones. **Lys8 is not at the polymer contact
   at all.** Thr4 *is*, and for a specific, documented reason the docs don't mention.

Each is fixable, and the fixes point at a better target set than the one currently written down.

---

## 2. What is right

- **β6 as the hot spot.** Correct, and quantitatively so: Val6 contributes ~95 Å² of the ~496 Å²
  buried per side — about a fifth of the entire contact from one residue.
- **Conformational selectivity as the route to specificity** (`start_here/1.md` §1-2). Correct and
  important. The donor-acceptor contact exists in deoxy (T-state) HbS and not in liganded HbS, so a
  T-state-selective ligand is intrinsically disease-state-selective.
- **Anticipating that the acceptor site is not simply open** (`start_here/1.md` §2: "cryptic or
  transient allosteric pockets only open in the sickling state"). Half right: the site is indeed not
  an open cavity (§4). But the follow-on analysis in [TARGET_PROGRAMS.md](TARGET_PROGRAMS.md) shows it
  is not *cryptic* either — there is no closed cavity in the free tetramer in either quaternary
  state, so it will not open under MD. It is a permanently shallow depression, which is a different
  (and more tractable) problem than a cryptic pocket.
- **Thr4 as an anchor point** (`start_here/2.md`). Right residue, better reason than the one given:
  Thr4's hydroxyl makes a 3.1 Å hydrogen bond to Asp73 of the acceptor tetramer that augments the
  hydrophobic contact. It is not just a weak tertiary handle; it is a load-bearing interaction.
- **Compartmental specificity via the red cell** (`start_here/1.md` §4). Sound, and there is
  precedent — but see the correction in §3.6, because the premise it's built on is stated backwards
  in the README.
- **Red-cell-restricted off-target reasoning** (avoiding myoglobin/neuroglobin). Correct concern.

---

## 3. What is wrong

### 3.1 `KSAVTALWG` is an artifact, not a prediction

`predict_allosteric_patch.py` defines its residue score as:

```python
residue_scores = logits.mean(axis=1).numpy()
```

This is the mean of the **unnormalized masked-LM logits across the 30-token vocabulary** at each
position. It is not a probability, a conservation measure, a functional score, or a druggability
score. Its value is dominated by the per-position logit offset, and nothing about it tracks
allostery. Two further problems compound it:

- **Nothing is masked.** The full sequence is fed in, so the MLM head is just reconstructing visible
  tokens. There is no prediction happening.
- **A sliding window over the sequence is not a patch.** A surface patch is a *spatial*
  neighbourhood. Residues 8-16 are contiguous in sequence, which tells you nothing about whether
  they form a contiguous, solvent-exposed surface.

And the result doesn't survive a structural check. KSAVTALWG is β8-β16, the middle of the A-helix.
Of those nine residues, only Ser9, Ala10, Ala13 and Lys17 (just outside the window) touch the
polymer contact at all, and Trp15 — the residue the doc singles out as a bulky aromatic that could
"cap or distort the polymerization interface" — is **not at the interface**, and with only 23 Å² of
solvent-accessible surface (~9% of a Trp's maximum) it is substantially buried inside the subunit.
The window also *excludes* Thr4, Pro5 and Val6, which are the three largest donor-side contributors.

**Fix:** delete the score. `predict_patch_from_structure.py` (added in this review) replaces it with
a buried-surface-area calculation on the real contact. If you want a sequence-model signal as well,
use per-position **pseudo-log-likelihood** (mask one position at a time, read off log P of the true
residue) and/or the **entropy** of the predicted distribution — those at least mean "how constrained
is this position". Prefer ESM-2 or ESM-1v over ProtBERT for anything variant-effect-flavoured;
ProtBERT's MLM is weak at it.

### 3.2 `predict_nearby_aminos.py` inserts residues instead of masking them

```python
new_seq = (
    seq[:target_index]
    + ["[MASK]"] * num_left_masks
    + [seq[target_index]]
    + ["[MASK]"] * num_right_masks
    + seq[target_index + 1:]
)
```

With `target_index=6`, `num_left_masks=num_right_masks=2`, the 147-residue input becomes
`M V H L T P [M] [M] V [M] [M] E K S …` — **151 tokens**. The two real flanking residues on each
side (Thr4/Pro5 and Glu7/Lys8) are still there; four new positions have been spliced in around
Val6.

That is why `artifacts/nearby_aminos.txt` reads `...T P A D V D A E K S...`: those `A D`/`D A`
tokens are insertions, and every "sequence" in that file is 151 residues long. They are not
β-globin variants and the scores attached to them describe a protein that does not exist.

To mask the flanking residues the slice has to consume them:

```python
new_seq = (
    seq[:target_index - num_left_masks]
    + ["[MASK]"] * num_left_masks
    + [seq[target_index]]
    + ["[MASK]"] * num_right_masks
    + seq[target_index + 1 + num_right_masks:]
)
```

Fixed in this pass, with a length assertion so it can't regress silently.

### 3.3 The scoring function conditions on the token it is scoring

```python
filled_ids[0, pos] = combo[idx]          # fill every mask
outputs = model(input_ids=filled_ids)    # then score
log_probs += torch.log_softmax(logits[pos], ...)[token_id].item()
```

Once a position is filled, the model *sees* that token when predicting it, and a BERT MLM head
overwhelmingly copies a visible token. That is exactly what the saved scores show: -0.1685 over four
positions is ~0.96 probability per position. You are measuring copy confidence, which is near-1 for
every candidate, so the ranking is noise.

The standard fix is **pseudo-log-likelihood**: for each position, re-mask *that* position while
leaving the others filled, and sum log P of the intended token. Costs `n_positions` forward passes
per candidate instead of one. Fixed in this pass.

### 3.4 Lys8 is not at the polymer contact

`start_here/2.md` builds the whole patch around Lys8 as the "primary anchor" and Glu7 as the
secondary. From 2HBS:

| residue | Å² buried on polymerization |
| --- | --- |
| Val6 | 95.3 |
| Pro5 | 67.0 |
| Ser9 | 44.1 |
| Ala13 | 39.0 |
| Thr4 | 23.8 |
| **Lys17** | **24.2** |
| Glu7 | 5.0 |
| **Lys8** | **0 — not at the interface** |

So of the three proposed anchors, one (Thr4) is load-bearing, one (Glu7) is a bystander, and one
(Lys8) is on the wrong face of the helix. A tri-anchor clamp on T4/E7/K8 would not cover the
contact; it would sit beside it.

**The anchor set the structure suggests instead:** Thr4 (H-bond donor to Asp73), Pro5 and Val6
(the hydrophobic core of the donor face), Ser9 and Ala10, and **Lys17** if you want a lysine
ε-amine for covalent chemistry — it is a real interface residue, unlike Lys8. The two
N-terminal α-amines (Val1α, Val1β) remain the most chemically privileged nucleophiles in
hemoglobin and are the ones every covalent anti-sickling agent has actually used.

### 3.5 The conjugation chemistry cannot work in blood

`start_here/2.md` §2-3 proposes NHS esters, isocyanates, EDC/NHS carbodiimide coupling and boronic
acids. None of these is viable in vivo:

- **NHS esters and isocyanates** hydrolyze in minutes at pH 7.4 and are indiscriminate. Hemoglobin
  has 44 lysines per tetramer; plasma albumin is at ~600 µM with ~59 lysines and sits between the
  drug and the red cell. An NHS ester will label albumin and dozens of Hb sites before it ever
  reaches Lys17. These are bioconjugation reagents, not drug warheads.
- **EDC/NHS coupling to Glu7** is not a thing you can do in a patient. EDC activates carboxylates
  for attack by *any* amine and hydrolyzes on a timescale of seconds to minutes; it is a
  crosslinking reagent that would scramble plasma proteins. This should be deleted outright.
- **Boronic acid for Thr4** is the wrong recognition chemistry. Boronates need a 1,2- or 1,3-diol
  (catechols, sugars) to form a stable cyclic ester. Thr's single secondary alcohol will not give
  you a useful boronate at physiological pH.

**What does work**, and what the precedent looks like: site selectivity comes from a non-covalent
recognition scaffold, with a *weak, reversible* electrophile attached. The anti-sickling field
converged on **aromatic aldehydes forming reversible Schiff bases** with Hb's N-terminal α-amines —
voxelotor, 5-HMF, tucaresol, GBT021601, the 2-formylphenoxyacetic acid series. "Ligand first,
warhead second": bind, then react slowly and reversibly. If you want a lysine-directed warhead,
salicylaldehyde-type reversible covalent chemistry is the realistic option, not NHS.

### 3.6 The README's structural claim is backwards

> "In the native hemoglobin tetramer, β6 is buried within the protein's surface during the T-state
> and exposed during polymer formation."

It is the other way round. From 2HBS, Val6's side chain in the *free* T-state tetramer has ~111 Å²
of solvent-accessible surface — it is one of the more exposed residues on the molecule — and
**loses 95 Å² (86%) on polymerization** as it inserts into the partner's pocket. β6 is exposed in
the monomer and buried in the fiber.

This matters because the sentence is doing load-bearing work in the argument: the reason β6 is a
plausible target is precisely that it is *available* in the free tetramer. The corrected statement
strengthens the proposal rather than weakening it.

The README's other claim —

> "modifying circulating hemoglobin inside RBCs is not feasible therapeutically — the RBC membrane
> and intracellular environment are largely inaccessible"

— is also wrong, and it's the claim that most undersells the project. Red cells are freely permeable
to lipophilic small molecules, and covalent modification of intraerythrocytic Hb is *clinically
established*: voxelotor was an approved drug that did exactly this. The real obstacle is not access,
it is stoichiometry — see §5.

### 3.7 "Allosteric" is being used for an orthosteric site

The docs call the β6 surface patch an "allosteric patch" and the ligand an "allosteric inhibitor".
The β6 donor face *is* the polymerization interface, so a ligand that covers it is a direct
(orthosteric) steric blocker of the contact. Allosteric would mean binding somewhere distal and
shifting the T↔R equilibrium — which is voxelotor's mechanism, and a genuinely different strategy
with different requirements. Worth separating, because:

- a **steric blocker** must occupy the contact face on a large fraction of tetramers;
- an **allosteric R-state stabilizer** works by moving an equilibrium and gets leverage from the
  oxygen affinity curve.

`start_here/1.md` describes the second and `start_here/2-3.md` design the first. Pick one per
document.

### 3.8 Factual updates

- **Voxelotor was withdrawn worldwide in September 2024.** Pfizer pulled all lots on 25 September
  2024 after postmarketing data showed more vaso-occlusive crises and more deaths than placebo, and
  terminated all voxelotor trials and expanded-access programs. It remains the best *mechanistic*
  precedent for covalent intraerythrocytic Hb modification, but it should be cited as a cautionary
  precedent, not an endorsement — the target class has a demonstrated safety liability (left-shifting
  the O₂ dissociation curve raises hemoglobin while possibly impairing tissue oxygen delivery).
  `start_here/1.md` §5 already lists "O₂ dissociation curves" as a validation step; after Oxbryta
  that is the *primary* safety endpoint, not a box to tick.
- **Voxelotor's mechanism**, stated precisely: reversible Schiff base to the N-terminal α-chain Val1
  α-amine, stabilizing the R state. The README's "indirectly achieves" a hydrophilic block at β6 is
  the wrong framing — it never touches β6.
- **Approved curative therapies** are exa-cel/Casgevy (BCL11A erythroid enhancer disruption → HbF
  induction) and lovo-cel/Lyfgenia (lentiviral anti-sickling β^T87Q), both FDA-approved December
  2023. The README's "revert Val6→Glu6" framing describes neither.
- **Mitapivat** (PKR activator; lowers 2,3-DPG, raising O₂ affinity) is the live small-molecule
  competitor: accelerated-approval sNDA submitted May 2026, FDA decision extended to 1 February
  2027. Etavopivat is in phase 2/3 (HIBISCUS). Any new program needs a story about why it beats
  these.
- **Terminology.** The protein is β-**globin** (HBB); **globulins** are a different class of serum
  proteins (immunoglobulins, α/β/γ globulins). The repo name and the `predict_allosteric_patch.py`
  comment ("globulin-b sequence") use the wrong word. Also: that comment still says "TPVECS stretch
  present" — stale from before the Cys→Lys correction in 7617f15.
- **Numbering.** The sequence in the scripts includes the initiator Met, so 0-based index 6 happens
  to equal β6 in mature numbering (+1 for Met, −1 for 0-based). It's correct by coincidence and will
  break the moment anyone drops the Met. The fixed code asserts `seq[target_index] == "V"`.

---

## 4. What the structure actually says

Computed from PDB 2HBS (deoxyhemoglobin S, 1.7 Å). The asymmetric unit holds two tetramers
(chains A/C = α, B/D = β; E/G = α, F/H = β) and contains **exactly one** β6 donor-acceptor lateral
contact: chain **H** donates its Val6 into a pocket on chain **B**.

**The contact, measured:**

| contact | distance |
| --- | --- |
| H Val6 CG1/CG2 → B Asp73 | 3.10 Å |
| H Val6 → B Thr84 | 3.62 Å |
| H Val6 → B Ala70 | 3.83 Å |
| H Val6 → B Phe85 | 3.95 Å |
| H Val6 → B Leu88 | 4.18 Å |
| **H Thr4 OG1 → B Asp73 OD2** | **3.11 Å (hydrogen bond)** |

This reproduces the literature pocket (βAla70/βPhe85/βLeu88) and the Thr4-Asp73 hydrogen bond, from
the coordinates.

**Buried surface area per residue** (SASA in the isolated tetramer minus SASA in the contact pair;
heme included, waters excluded):

| donor side (chain H / G) | Å² | acceptor side (chain B) | Å² |
| --- | --- | --- | --- |
| **Val6** | **95.3** | **Thr87** | **65.1** |
| Pro5 | 74.3 | Asp79 | 58.6 |
| α His50 | 66.6 | **Asp73** | **58.5** |
| Ser9 | 61.4 | *heme (cofactor)* | *49.3* |
| Ala13 | 39.0 | Asn80 | 42.6 |
| Pro125 | 34.4 | Thr84 | 29.8 |
| Lys17 | 24.2 | Lys95 | 26.7 |
| Thr4 | 23.8 | Leu88 | 22.9 |
| α Ser49 | 19.3 | Gly69 | 19.0 |
| α Leu34 | 18.1 | His77 | 19.0 |
| Val126 | 16.3 | Leu91 | 18.7 |
| Ala10 | 14.8 | Gly83 | 18.2 |
| Thr12 | 8.0 | Ala70 | 16.7 |
| Glu121 | 7.5 | Glu90 | 16.6 |
| Glu7 | 5.0 | Lys66 | 15.7 |
| | | Phe85 | 4.8 |

Total buried: **991 Å², i.e. ~496 Å² per side.**

Two things in that table deserve calling out.

**Ser9 is the third-largest donor-side contributor** (61.4 Å², going from 62.5 Å² to 1.1 Å² — all
but completely buried), not a minor flanking residue. It is also an addressable hydroxyl sitting
right in the hot-spot neighbourhood.

**The acceptor chain's heme is part of the interface.** It buries 49.3 Å², and the contacts are
direct: the donor chain's Ser9 CB sits 3.23 Å from a heme propionate oxygen (O1A), with Pro5 and
Thr12 also within 4.0–4.4 Å of heme atoms. The donor Val6 side chain is 5.9 Å from the nearest heme
atom and 10.2 Å from the acceptor's heme iron. So the "hydrophobic acceptor pocket" is partly walled
by the heme edge itself. This matters a great deal for which face you try to drug — see
[TARGET_PROGRAMS.md](TARGET_PROGRAMS.md).

*(An earlier revision of this table excluded heme from the SASA context and reported 937 Å² / 468 Å²
per side, with Ser9 at 44.1 Å², Leu88 at 32.6 Å² and Ala70 at 23.9 Å². Including heme is the correct
treatment — it is really there, and β70/β85/β88 line the heme pocket — so the numbers above
supersede those. `predict_patch_from_structure.py` produces them.)*

Four conclusions the docs should absorb:

1. **It's a small interface.** ~496 Å² per side is modest for a protein-protein contact — which is
   why polymerization is so concentration-dependent, and also why it is *not* hopeless for a ligand.
   A footprint of that size is reachable by a drug-like small molecule or a small macrocycle. This is
   a much better argument for the project than anything currently in the README.
2. **Val6 is the hot spot, and Pro5/Ser9/Ala13 are its neighbourhood — not Glu7/Lys8.** The donor
   epitope is a face of the A-helix: Thr4, Pro5, Val6, Ser9, Ala10, Ala13, Lys17. Design against
   that set.
3. **The acceptor pocket is not an open cavity.** Phe85 has only ~4.8 Å² of solvent-accessible surface
   in the free tetramer — it is already buried. "Target the Phe85/Leu88 hydrophobic pocket" is not a
   docking campaign against an existing cavity; the cavity has to open. (Caveat: hemes and waters are
   excluded from this calculation, and β85/β88 border the heme pocket, so the true free SASA is if
   anything *lower* than reported. The conclusion is robust.) If you want that pocket, you need
   ensemble docking or MD to generate the open state, exactly as `start_here/1.md` §2 guessed.
4. **The best-validated handles are on the acceptor side, and they're genetically proven.** Thr87
   buries the most acceptor-side area (65 Å²) and is the position HbF substitutes (γ87 Gln) and
   lovo-cel engineers (β^T87Q) — a clinically approved anti-sickling modification. Asp73 buries 58 Å²
   and is the position of Hb Korle-Bu (β73 Asp→Asn), a natural polymerization inhibitor. Two
   independent, human-validated lines of evidence say these residues control the contact. Any
   computational pipeline here should be required to rediscover Thr87 and Asp73 as positives before
   its novel predictions are believed.

Also worth noting: **three of the four β6 valines in the asymmetric unit make no donor contact at
all.** Only one β per tetramer engages, which is the known asymmetry of the fiber's double strand.

*Caveat on method:* crystal packing is a model for the fiber, not the fiber. 2HBS's lateral contact
is the one historically identified with the fiber contact and reproduces the literature, but any
serious design pass should be repeated against the fiber reconstruction, and against a liganded HbS
structure as the negative control (the contact is absent in CO-HbS).

---

## 5. The number that makes or breaks this

The docs never do the stoichiometry, and it is the whole ballgame.

- Hemoglobin inside a red cell is at ~330 g/L ≈ **5 mM tetramer** — one of the most concentrated
  proteins in human biology.
- Total circulating Hb in an adult is ~750 g ≈ **11.6 mmol of tetramer**.

A steric blocker must occupy a meaningful fraction of that. At 500 Da and 20% occupancy, that is
~1.2 g of drug — which is why **voxelotor was dosed at 1500 mg/day**. The arithmetic is
*tolerable* for a small molecule and **fatal for a macrocycle or peptide**: the same 20% occupancy
with a 2 kDa macrocyclic "patch" is ~4.6 g/day, orally, every day. This is the single strongest
argument against the macrocycle/peptidomimetic framing in `start_here/2-3.md` and in favour of a
compact, drug-like scaffold.

The offsetting good news, also missing from the docs, is the **concentration dependence**. The
polymerization delay time scales as roughly the 30th power of deoxy-HbS concentration (Ferrone's
double-nucleation model; nucleation rates go as ~the 50th power). So occupancy buys
disproportionate kinetic protection:

| fraction of tetramers neutralized | delay-time multiplier (c^-30) |
| --- | --- |
| 10% | ~23× |
| 20% | ~800× |
| 30% | ~44,000× |

With the empirical anchor that **~20-30% HbF per cell is clinically protective**, the target is
clear: **~20% occupancy, not 100%**. That is achievable, it's roughly what voxelotor's dose bought,
and it means affinity requirements are moderate — but it has one condition. The caveat is that a
neutralized tetramer must be genuinely *excluded* from the polymer, the way HbF is, rather than
copolymerizing (HbA partially copolymerizes and is correspondingly less protective per molecule). So
the design objective is not "bind β6 tightly" but **"make the tetramer polymer-incompatible"**.

---

## 6. A better plan

**Reframe the target.** Drop "allosteric patch over TPVEKS". Two coherent programs:

- **(A) Donor-face blocker.** Bind the A-helix face — Thr4/Pro5/Val6/Ser9/Ala10/Ala13 — with a
  compact scaffold; hydrophobic contact on Val6, H-bond acceptor for Thr4's hydroxyl, optional
  reversible-covalent reach to Lys17 or the Val1β α-amine. Convex, featureless surfaces are hard,
  but this one has a real hydrophobic anchor and a ~496 Å² footprint.
- **(B) Acceptor-depression blocker.** Target the shallow Ala70/Phe85/Leu88 surface, benchmarked
  against the Thr87 and Asp73 positions that HbF, β^T87Q and Hb Korle-Bu have already validated.
  Far stronger prior validation — but it sits 4.0 Å from the proximal heme histidine, which is a
  serious safety liability. See [TARGET_PROGRAMS.md](TARGET_PROGRAMS.md).

(B) is where the human genetics is. (A) is where the hot spot is. **Both are worked through in
[TARGET_PROGRAMS.md](TARGET_PROGRAMS.md), which recommends (A) as the lead** — not because it is
easier, but because (B)'s proximity to the heme reproduces the liability that withdrew voxelotor.

**Build the pipeline on structures, not sequence models.**

1. Fetch 2HBS (deoxy HbS), 2HHB (deoxy HbA), and a liganded HbS/COHbS structure. Compute the
   contact and its ΔSASA — `predict_patch_from_structure.py` does this.
2. Confirm the negative control: the contact is absent in the liganded structure. If your pipeline
   doesn't show that, it's broken.
3. Quantify ligandability geometrically (enclosure, cavity volume — `analyze_target_sites.py` does
   this, calibrated against the heme pocket and the α-cleft site voxelotor drugs) rather than
   inferring druggability from language-model logits.
4. Validate against known positives before trusting anything novel: γ87 Gln / β^T87Q, β73 Asn (Hb
   Korle-Bu), β85 Trp/Ala/Thr (polymerization-inhibiting), β88 Ala (raises gelation concentration),
   β6 Ala (too weak to polymerize), β6 Ile (polymerizes). That's a real benchmark set with known
   directionality — use it as a scoring test.
5. Only then dock or design. Score candidates on **differential** binding: T-state HbS vs R-state
   HbS vs HbA, and penalize anything that binds the R state.
6. Model the consequence physically with the Ferrone double-nucleation model — delay time as a
   function of occupancy — rather than asserting that binding helps.

**Keep the sequence model, but for the one thing it's good at.** A masked LM over β-globin can tell
you which positions are substitution-tolerant, which is useful for picking where to put a
modification without destabilizing the fold. Use pseudo-log-likelihood and entropy, use ESM-2
rather than ProtBERT, and sanity-check it by confirming it scores β6 Val as the deleterious variant
it is relative to β6 Glu.

**Drop `predict_ligand.py`'s combinatorial peptide enumeration.** Enumerating every 2-3mer starting
from a predicted residue is not ligand design: there is no scoring, no structural constraint, and
short peptides won't cross the red-cell membrane or survive plasma. If you want fragment-based
design, dock an actual fragment library against the site from step 1.

**Assay plan** (sharpening `start_here/1.md` §5, which is already on the right lines):

- Primary: deoxy-HbS polymerization — solubility (c_sat) by ultracentrifugation, and delay time by
  turbidity/light scattering. These are the only assays that read out the mechanism directly.
- Required safety counter-screen: full O₂ equilibrium curves (p50, Hill coefficient). Post-Oxbryta,
  a compound that raises hemoglobin by left-shifting the curve is a liability until proven otherwise.
- Selectivity: HbA vs HbS polymerization/binding; and a plasma-protein-binding counter-screen, which
  the current docs omit and which will kill any reactive electrophile.
- Cellular: sickling under controlled deoxygenation, point-of-sickling, red-cell deformability
  (ektacytometry/oxygenscan).

---

## 7. Code defects

| file | defect |
| --- | --- |
| `predict_nearby_aminos.py` | inserts 4 residues instead of masking existing ones (§3.2) — **invalidates `artifacts/nearby_aminos.txt`** |
| `predict_nearby_aminos.py` | scores a token the model can see; measures copy confidence, not likelihood (§3.3) |
| `predict_allosteric_patch.py` | `logits.mean(axis=1)` is not a functional score (§3.1); nothing masked; sequence-window "patch" |
| `predict_allosteric_patch.py` | stale comment: "TPVECS stretch present" — the stretch is TPVEKS |
| `predict_ligand.py` | `main()` calls `load_scored_sequences()`, which is never imported → `NameError` |
| `predict_ligand.py` | `display_ligands` prints the first 5 of an unordered `itertools.product` — arbitrary, not ranked |
| `shared/savers.py` | writes to `artifacts/` without creating it → `FileNotFoundError` on a fresh clone |
| `predict_allosteric_patch.py` | `plt.show()` with no guard; fails/warns in the headless Docker image |
| `Dockerfile` | `CMD` runs `predict_nearby_aminos.py`, which hits the `artifacts/` failure above |

Fixed in this pass: the masking bug, the scoring function, the `NameError`, the `artifacts/`
directory, the `plt.show()` guard, the stale comment. `artifacts/nearby_aminos.txt` is stale output
from the buggy code and should be regenerated or deleted.

---

## Sources

- [FDA: voluntary withdrawal of Oxbryta](https://www.fda.gov/drugs/drug-alerts-and-statements/fda-alerting-patients-and-health-care-professionals-about-voluntary-withdrawal-oxbryta-market-due)
- [Pfizer: voluntary withdrawal of all lots of Oxbryta](https://www.pfizer.com/news/press-release/press-release-detail/pfizer-voluntarily-withdraws-all-lots-sickle-cell-disease)
- [Donor/acceptor lateral contact: βVal6 with βAla70/βPhe85/βLeu88, and the βThr4-βAsp73 hydrogen bond](https://pmc.ncbi.nlm.nih.gov/articles/PMC4859812)
- [β85 and β88 substitution effects on polymerization](https://pubmed.ncbi.nlm.nih.gov/1363932/)
- [γ-globin Gln87 and the anti-sickling β^T87Q substitution](https://pmc.ncbi.nlm.nih.gov/articles/PMC7210457)
- [Ferrone double-nucleation model and the concentration dependence of delay time](https://pmc.ncbi.nlm.nih.gov/articles/PMC3297795)
- [Mitapivat sNDA and FDA review timeline](https://www.hcplive.com/view/mitapivat-pdufa-date-for-sickle-cell-disease-extended-to-february-2027)
- PDB [2HBS](https://www.rcsb.org/structure/2HBS) — deoxyhemoglobin S
