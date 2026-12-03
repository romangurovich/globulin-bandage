# Hydrophilic Ligand Attachment at β6 of Hemoglobin β-Chain: Feasibility and Challenges

### ▶ [Read the illustrated explainer](https://romangurovich.github.io/globulin-bandage/)

The whole argument in seven figures, written for a non-specialist: what the sickle contact looks
like when you measure it, why blocking a fifth of it is enough, which of the two faces to go after,
and the predicted shape of the molecule that would do it. Every number on the page is computed by
the scripts in this repository.

> **See [SCIENCE_REVIEW.md](SCIENCE_REVIEW.md) first.** Several claims below were checked against
> the deoxy-HbS crystal structure (PDB 2HBS) and corrected inline. The headline corrections: β6 is
> *exposed* in the free tetramer and buried on polymerization (not the reverse); covalent
> modification of hemoglobin inside red cells is clinically established, and the real constraint is
> stoichiometry, not access; and voxelotor was withdrawn worldwide in September 2024.

In principle, attaching a hydrophilic ligand at **β6 of the hemoglobin β-chain** (where the sickle mutation occurs: Glu6→Val) is a theoretically sound strategy to disrupt HbS polymerization. However, in practice, this is profoundly challenging. Let's break it down by structural, biochemical, and delivery constraints.

## 1. Structural Considerations

### Polymerization Mechanism
- The β6 valine of HbS introduces a hydrophobic patch that fits into a complementary hydrophobic pocket on another HbS molecule—this interaction is critical for nucleation and elongation of HbS polymers.
- Measured in 2HBS, that pocket is lined by **βAla70, βPhe85 and βLeu88** of the partner tetramer (3.8–4.2 Å from βVal6), and the contact is reinforced by a **3.1 Å hydrogen bond from βThr4's hydroxyl to βAsp73** of the partner. The whole lateral contact buries only ~991 Å² (~496 Å² per side), and the acceptor chain's own heme is part of that interface (49 Å² buried).
- Replacing or blocking this site with a hydrophilic group could sterically and electrostatically hinder polymer growth.

### Feasibility
- **Corrected:** in the free T-state tetramer β6 Val is one of the *more exposed* residues on the molecule (~111 Å² side-chain SASA), and it **loses ~95 Å² — 86% of its surface — on polymerization**. β6 is exposed in the monomer and buried in the fiber, not the other way round. This is good news for the proposal: the target face is available in the species you want to intercept.
- Note that only **one of the four β6 valines** in the 2HBS asymmetric unit makes a donor contact — the fiber's double-strand asymmetry means half the β6 valines per tetramer are unengaged.
- Any ligand attachment would need to:
  - Specifically target β6 (or the nearby pocket),
  - Not interfere with hemoglobin's normal function (oxygen binding, tetramer stability),
  - Avoid being displaced or degraded in vivo.

## 2. Biochemical and Genetic Constraints

### Covalent Modification
- Post-translationally modifying β6 is difficult. The valine has no reactive side chain (unlike lysine or cysteine), so site-selective chemistry is hard.
- **Corrected:** modifying circulating hemoglobin inside RBCs *is* feasible — red cells are freely permeable to lipophilic small molecules, and covalent modification of intraerythrocytic Hb was a marketed mechanism (voxelotor, via a reversible Schiff base to the N-terminal α-chain Val1 amine). The binding handle is not β6's side chain but the α-amines and the ~44 lysines.
- The real constraint is **stoichiometry**, not access. Hb is at ~5 mM inside a red cell and ~11.6 mmol of tetramer in a whole adult; 20% occupancy with a 500 Da ligand is ~1.2 g of drug, which is why voxelotor was dosed at 1500 mg/day. That is tolerable for a small molecule and prohibitive for a macrocycle or peptide (~4.6 g/day at 2 kDa).
- The offsetting fact: polymerization delay time scales as roughly the **30th power** of deoxy-HbS concentration, so neutralizing 20% of tetramers buys a ~800× longer delay time. ~20–30% HbF per cell is clinically protective, which sets the realistic occupancy target. See [SCIENCE_REVIEW.md §5](SCIENCE_REVIEW.md#5-the-number-that-makes-or-breaks-this).

### Gene Editing
- A more viable strategy would be genetic engineering of the β-globin gene (**HBB**) to:
  - Revert Val6→Glu6 (as in CRISPR correction approaches),
  - Or replace β6 with a hydrophilic amino acid (e.g., Glu, Lys, or even a modified amino acid).
- But this would require ex vivo gene therapy, not a small-molecule approach.
- **What was actually approved (December 2023)** attacks neither β6 nor the pocket directly:
  - **exa-cel / Casgevy** — disrupts the *BCL11A* erythroid enhancer to de-repress HbF.
  - **lovo-cel / Lyfgenia** — lentiviral delivery of anti-sickling **β^T87Q**, i.e. the γ-globin Gln87 substitution transplanted into β-globin. Thr87 is the single largest acceptor-side contributor to the lateral contact (65 Å² buried), so this is a human-validated proof that *the acceptor face is the druggable side of this contact*.
  - Hb Korle-Bu (β73 Asp→Asn) is the natural counterpart — Asp73 buries 58 Å² and is the residue that accepts βThr4's hydrogen bond.

## 3. Drug Design Implications
- If your question assumes designing a small molecule that could bind at the β6 site and mimic a hydrophilic blocker, then this is *mechanistically distinct* from voxelotor. Voxelotor never touches β6: it forms a reversible Schiff base with the N-terminal α-chain Val1 α-amine and stabilizes the **R state**, which does not polymerize. A β6-site blocker is an orthosteric blocker of the contact; voxelotor is an allosteric equilibrium shifter. Different occupancy requirements, different safety profiles — keep them separate.
- **Voxelotor was withdrawn from all markets on 25 September 2024** after postmarketing data showed more vaso-occlusive crises and more deaths than placebo. It remains the best mechanistic precedent for covalent intraerythrocytic Hb modification, but it is a *cautionary* precedent: left-shifting the O₂ dissociation curve raises hemoglobin while potentially impairing tissue oxygen delivery. Full O₂ equilibrium curves are now a primary safety endpoint for anything in this class, not a box to tick.
- The live small-molecule competitor is **mitapivat** (PKR activator; lowers 2,3-DPG, raising O₂ affinity) — accelerated-approval sNDA filed May 2026, FDA decision extended to 1 February 2027. **Etavopivat** is in phase 2/3. A new program needs a story about why it beats these.
- A more direct analog might be:
  - Orthosteric blockers that bind the β6 donor face or the shallow hydrophobic acceptor depression and disrupt the β6–pocket interaction. Note that βPhe85 has only ~4.8 Å² of solvent-accessible surface in the free tetramer and βAla70 only 16.7 Å² — the acceptor site is **not an open cavity in either quaternary state**, so it is a shallow-surface problem rather than a cryptic-pocket one. Measured ligandability, and which of the two faces to go after, are in [TARGET_PROGRAMS.md](TARGET_PROGRAMS.md).
- These would need high specificity, membrane permeability, and non-toxic pharmacokinetics—a very high bar.

## 4. In Silico or In Vitro Explorations
To assess this idea further, one could:

- Start from structure. `predict_patch_from_structure.py` locates the donor/acceptor lateral contact in 2HBS and ranks every interface residue by the surface area it buries on polymerization. Validate any pipeline by requiring it to recover βVal6, βThr87, βAsp73 and βLeu88 as positives before believing a novel prediction.
- Use molecular dynamics simulations of HbS polymerization with β6 mutations or adducts.
- Engineer recombinant hemoglobin variants with modified β6 residues and assay for polymerization kinetics, O₂ binding, and stability.
- Screen or design small molecules that bind the hydrophobic polymerization interface (e.g., using fragment-based drug design).

## Conclusion
Yes, a hydrophilic substitution at β6 could plausibly disrupt polymerization, and the structure is
more encouraging than the original draft of this document suggested:

- β6 Val is the hot spot of the lateral contact — it alone accounts for ~20% of the buried surface on the donor side — and it is fully exposed in the free tetramer.
- The contact is small (~496 Å² per side), and a compact ligand can reach the five donor-side residues that account for **54% of it** (Val6, Pro5, Ser9, Thr4, Ala10) — no antibody-scale interface required.
- Partial occupancy is sufficient: the ~30th-power concentration dependence means ~20% neutralization buys a ~800× longer delay time, and ~20–30% HbF is the clinical benchmark for that.

The real constraints are different from the ones originally listed here:

- Direct chemical modification of hemoglobin in vivo **is** practical — voxelotor did it. The binding problem is the gram-scale stoichiometry imposed by 5 mM intracellular Hb, which favours small drug-like scaffolds over macrocycles and peptides.
- The acceptor pocket (βAla70/βPhe85/βLeu88) is **cryptic**, not open, so it needs ensemble/MD treatment rather than naive docking.
- The acceptor face is the side with human genetic validation (β^T87Q in lovo-cel, HbF's γGln87, Hb Korle-Bu's β73Asn); the donor face is the side with the hot spot. Both are legitimate; pick one per program.
- Post-Oxbryta, O₂ affinity is a primary safety endpoint, not a secondary assay.

Details, measurements and the corrected target residue set: **[SCIENCE_REVIEW.md](SCIENCE_REVIEW.md)**.
A deep dive on each of the two candidate sites — ligandability against internal reference sites,
what one scaffold can span, covalent handles, oxygen-affinity risk, and a recommendation:
**[TARGET_PROGRAMS.md](TARGET_PROGRAMS.md)**.

## Repo map

| file | what it is |
| --- | --- |
| [explainer.html](explainer.html) | source of the illustrated explainer — **[read it here](https://romangurovich.github.io/globulin-bandage/)** |
| `build_page.py` → `docs/index.html` | wraps the explainer in a standalone HTML document; this is what GitHub Pages serves |
| [SCIENCE_REVIEW.md](SCIENCE_REVIEW.md) | critical review of this repo's claims, checked against PDB 2HBS |
| [TARGET_PROGRAMS.md](TARGET_PROGRAMS.md) | the two target programs worked through, with a recommendation |
| [SCREEN_DESIGN.md](SCREEN_DESIGN.md) | the βLys132 covalent fragment screen, assay cascade and decision gates |
| [PROBE_CAMPAIGN.md](PROBE_CAMPAIGN.md) | the acceptor-side chemical probe: what it is for, and why it de-risks Program A |
| `predict_patch_from_structure.py` | finds the lateral contact in 2HBS and ranks interface residues by buried area |
| `analyze_target_sites.py` | compares both candidate sites across matched T/R, HbS/HbA structures |
| `analyze_anchor.py` | characterises the covalent anchors on both faces of the contact |
| `predict_pharmacophore.py` | turns the donor face into a geometric spec: feature distances and the footprint a ligand must cover |
| `shared/structure.py` | stdlib-only PDB / assembly / SASA / pocket-probing toolkit |
| `predict_nearby_aminos.py` | masked-LM prediction of residues flanking β6 (bugs fixed; see review §3.2–3.3) |
| `predict_allosteric_patch.py` | **superseded** — the score has no physical meaning (review §3.1) |
| `predict_ligand.py` | **superseded** — combinatorial peptide enumeration, not design |
| `start_here/` | the original brainstorm, with correction banners added |