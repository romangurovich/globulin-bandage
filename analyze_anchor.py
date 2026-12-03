"""Characterise the candidate covalent anchors on both faces of the HbS lateral contact.

Sections 1-5 cover the beta6 DONOR face and back SCREEN_DESIGN.md (Program A).
Section 6 covers the ACCEPTOR depression and backs PROBE_CAMPAIGN.md (Program B).

For the donor face, four questions:

  1. Is beta Lys132 equally exposed in T and R?  (decides whether the primary screen
     needs anaerobic handling -- it does not)
  2. Is the Lys132-Glu7 salt bridge conserved?  (it is: 8/8 beta chains, 4 structures)
     A Lys-Glu ion pair stabilises the protonated ammonium, raising its pKa and
     shrinking the nucleophilic free-base fraction.
  3. How bad is the competing-nucleophile problem?  (48 primary amines; Lys132 ranks 27th)
  4. Does the structure reproduce the in vivo glycation pattern?  Ito et al. found
     alpha-K16, alpha-K56, beta-K8, beta-K82 and beta-K144 glycated and beta-K132 NOT,
     and proposed that a nearby Asp/Glu suppresses glycation. Test that rule here.

Then prints the diagnostic tryptic peptides and their monoisotopic masses, which are the
actual readout of the screen.

Stdlib only. Reuses the structures cached by analyze_target_sites.py.
"""

from __future__ import annotations

import sys

from shared.structure import (HEME_AND_LIGANDS, assembly, chain_types, dist, fetch_pdb,
                              sasa, sel)

STRUCTURES = [
    ("2HBS deoxy HbS  T", "2HBS", "ABCD"),
    ("5E6E CO-HbS     R", "5E6E", "ABIJ"),
    ("2DN2 deoxy HbA  T", "2DN2", "ABCD"),
    ("2DN1 oxy HbA    R", "2DN1", "ABIJ"),
]

# Lysines Ito et al. report as glycated / not glycated in human hemoglobin.
GLYCATION = {("beta", 8): "glycated", ("beta", 66): "glycated", ("beta", 82): "glycated",
             ("beta", 144): "glycated", ("beta", 132): "NOT glycated",
             ("alpha", 16): "glycated", ("alpha", 56): "glycated",
             ("alpha", 7): "NOT glycated", ("alpha", 40): "NOT glycated"}

CARBOXYLATE = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}

BETA = ("VHLTPVEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAH"
        "LDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH")

RESIDUE_MASS = dict(G=57.02146, A=71.03711, S=87.03203, P=97.05276, V=99.06841,
                    T=101.04768, C=103.00919, L=113.08406, I=113.08406, N=114.04293,
                    D=115.02694, Q=128.05858, K=128.09496, E=129.04259, M=131.04049,
                    H=137.05891, F=147.06841, R=156.10111, Y=163.06333, W=186.07931)
H2O, PROTON = 18.010565, 1.007276


def load(pdb_id, tetramer):
    atoms = assembly(fetch_pdb(pdb_id))
    atoms = [a for a in atoms if (not a.het) or a.resname in HEME_AND_LIGANDS]
    return [a for a in atoms if a.chain in tetramer]


def peptide_mass(seq):
    return sum(RESIDUE_MASS[c] for c in seq) + H2O


def tryptic(seq):
    """Peptides from cleavage after K/R, not before P."""
    cuts = [0] + [i + 1 for i, c in enumerate(seq)
                  if c in "KR" and (i + 1 == len(seq) or seq[i + 1] != "P")] + [len(seq)]
    cuts = sorted(set(cuts))
    return [(cuts[i] + 1, cuts[i + 1], seq[cuts[i]:cuts[i + 1]])
            for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


def q1_state_dependence(loaded):
    print("=" * 92)
    print("1. beta Lys132 exposure, T vs R -- does the screen need a glovebox?")
    print("=" * 92)
    print(f"   {'structure':<22}{'chain':<8}{'Lys132 SASA':>13}{'NZ only':>10}")
    for label, _, _ in STRUCTURES:
        atoms, ctypes = loaded[label]
        for ch in sorted(c for c, t in ctypes.items() if t == "beta"):
            whole = sel(atoms, chain=ch, resseq=132, het=False)
            nz = sel(atoms, chain=ch, resseq=132, name="NZ", het=False)
            if not whole:
                continue
            v_all = next(iter(sasa(whole, atoms).values()))
            v_nz = next(iter(sasa(nz, atoms).values())) if nz else float("nan")
            print(f"   {label:<22}{ch:<8}{v_all:>13.1f}{v_nz:>10.1f}")
    print("\n   NZ exposure is 21-29 A^2 in every structure and both states, so the primary")
    print("   screen can run aerobically on oxy- or CO-Hb. Only the polymerization assays")
    print("   need anaerobic handling.")


def q2_salt_bridge(loaded):
    print("\n" + "=" * 92)
    print("2. Is the Lys132-Glu7 salt bridge conserved?")
    print("=" * 92)
    for label, _, _ in STRUCTURES:
        atoms, ctypes = loaded[label]
        for ch in sorted(c for c, t in ctypes.items() if t == "beta"):
            nz = sel(atoms, chain=ch, resseq=132, name="NZ", het=False)
            e7 = sel(atoms, chain=ch, resseq=7, name=("OE1", "OE2"), het=False)
            if not (nz and e7):
                print(f"   {label} chain {ch}: not modelled")
                continue
            d = min(dist((nz[0].x, nz[0].y, nz[0].z), a) for a in e7)
            flag = "  SALT BRIDGE" if d < 4.0 else ""
            print(f"   {label} chain {ch}: Lys132 NZ -- Glu7 carboxylate = {d:.2f} A{flag}")
    print("\n   Conserved in every beta chain of every structure. Glu7 is not a conjugation")
    print("   target (it buries only 5.0 A^2 at the contact) -- it is the latch that holds")
    print("   the anchor against the A-helix, and it is why Lys132 is a poor nucleophile.")


def q3_competing_amines(loaded):
    print("\n" + "=" * 92)
    print("3. The competing-nucleophile problem")
    print("=" * 92)
    atoms, ctypes = loaded[STRUCTURES[0][0]]
    amines = [a for a in atoms if not a.het and
              ((a.resname == "LYS" and a.name == "NZ") or (a.resseq == 1 and a.name == "N"))]
    n_lys = sum(1 for a in amines if a.resname == "LYS")
    print(f"   {len(amines)} primary amines in the tetramer: {n_lys} Lys epsilon-amines "
          f"+ {len(amines) - n_lys} N-terminal alpha-amines")
    print("   (alpha-amines have pKa ~7.8 vs ~10.5 for Lys, so they are the default sink --")
    print("    this is the chemistry voxelotor exploits.)")

    rows = sorted(((next(iter(sasa([a], atoms).values())), a) for a in amines), reverse=True)
    print(f"\n   {'rank':<6}{'amine':<14}{'chain':<14}{'SASA':>8}  note")
    for i, (v, a) in enumerate(rows, 1):
        is_anchor = a.resname == "LYS" and a.resseq in (132, 8) and ctypes.get(a.chain) == "beta"
        if i > 12 and not is_anchor:
            continue
        note = ""
        if a.resseq == 1 and a.name == "N":
            note = "alpha-amine"
        if is_anchor:
            note = f"<== CANDIDATE ANCHOR (beta Lys{a.resseq})"
        print(f"   {i:<6}{a.resname + str(a.resseq):<14}"
              f"{a.chain + ' (' + ctypes.get(a.chain, '?') + ')':<14}{v:>8.1f}  {note}")
    k132 = [i for i, (v, a) in enumerate(rows, 1)
            if a.resname == "LYS" and a.resseq == 132 and ctypes.get(a.chain) == "beta"]
    print(f"\n   beta Lys132 ranks {min(k132)} of {len(rows)} by amine exposure. Selectivity has to")
    print("   come from the recognition element, not from intrinsic reactivity -- which is")
    print("   exactly the premise of a targeted covalent ligand.")


def q4_glycation_rule(loaded):
    print("\n" + "=" * 92)
    print("4. Does the structure reproduce the in vivo glycation pattern?")
    print("=" * 92)
    print("   Ito et al.: a nearby Asp/Glu suppresses glycation. Test on the mapped lysines.\n")
    atoms, ctypes = loaded[STRUCTURES[0][0]]
    print(f"   {'lysine':<16}{'chain':<8}{'nearest carboxylate within 6 A':<32}"
          f"{'in vivo':<16}{'rule?'}")
    agree = disagree = 0
    for (ctype, rs), status in sorted(GLYCATION.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        for ch in sorted(c for c, t in ctypes.items() if t == ctype):
            nz = sel(atoms, chain=ch, resseq=rs, name="NZ", het=False)
            if not nz:
                continue
            nz = nz[0]
            acids = sorted(
                (dist((nz.x, nz.y, nz.z), a), f"{a.resname}{a.resseq}")
                for a in atoms
                if (a.resname, a.name) in CARBOXYLATE
                and dist((nz.x, nz.y, nz.z), a) <= 6.0)
            desc = f"{acids[0][1]} at {acids[0][0]:.2f} A" if acids else "none"
            # rule: carboxylate nearby => not glycated
            predicted = "NOT glycated" if acids else "glycated"
            ok = predicted == status
            agree += ok
            disagree += not ok
            print(f"   {ctype + ' Lys' + str(rs):<16}{ch:<8}{desc:<32}{status:<16}"
                  f"{'consistent' if ok else 'CONTRADICTS'}")
            break  # one representative chain per residue

    print(f"\n   The rule is WEAK: {agree} of {agree + disagree} mapped lysines are consistent.")
    print("   beta Lys144 is salt-bridged to Glu90 at 3.06 A and is glycated anyway, and")
    print("   alpha Lys40 has no carboxylate yet is not glycated. So carboxylate proximity")
    print("   does not reliably predict reactivity, and this analysis should not be used to")
    print("   argue it does.")
    print("\n   What survives is narrower and still useful: for beta Lys132 specifically, two")
    print("   independent observations point the same way -- it is reported NOT glycated, and")
    print("   it carries a conserved 3.2 A salt bridge plus only middling exposure. Expect a")
    print("   poor nucleophile. Note also that glycation is a slow reaction with glucose at")
    print("   5 mM and no binding affinity; it is suggestive about intrinsic reactivity, not")
    print("   about what a designed ligand with a recognition element can achieve.")


def q5_readout():
    print("\n" + "=" * 92)
    print("5. Diagnostic tryptic peptides -- the actual screen readout")
    print("=" * 92)
    print("   A modified lysine blocks trypsin, so each anchor reports as a missed-cleavage")
    print("   peptide. For Lys8 that peptide also contains residue 6, so one ion reports both")
    print("   the adduct and the genotype.\n")

    hbs = BETA
    hba = BETA[:5] + "E" + BETA[6:]          # beta6 Val -> Glu
    assert hbs[5] == "V" and hba[5] == "E"

    peptides = [
        ("b1-8    HbS, K8 unmodified", hbs[0:8]),
        ("b1-8    HbA, K8 unmodified", hba[0:8]),
        ("b1-17   HbS, K8 MODIFIED", hbs[0:17]),
        ("b1-17   HbA, K8 MODIFIED", hba[0:17]),
        ("b121-132 K132 unmodified", hbs[120:132]),
        ("b121-144 K132 MODIFIED", hbs[120:144]),
    ]
    print(f"   {'peptide':<28}{'sequence':<26}{'[M]':>11}{'[M+2H]2+':>11}")
    for label, seq in peptides:
        m = peptide_mass(seq)
        print(f"   {label:<28}{seq:<26}{m:>11.3f}{(m + 2 * PROTON) / 2:>11.3f}")

    offset = RESIDUE_MASS["E"] - RESIDUE_MASS["V"]
    print(f"\n   HbS/HbA offset (Val6 vs Glu6): {offset:.4f} Da "
          f"= {offset / 2:.4f} m/z on the 2+ ion.")
    print("   So an equimolar HbA+HbS mixture reacted in ONE tube gives both genotypes as")
    print("   the same peptide 29.974 Da apart: each is the other's internal standard, and")
    print("   any adduct ratio != 1 is pure recognition-driven selectivity.")

    # sanity: confirm Lys144 is the next cleavage site after 132
    peps = tryptic(hbs)
    around = [(a, b, p) for a, b, p in peps if a <= 132 <= b or (a <= 146 and b >= 133)]
    print("\n   Tryptic context (note beta Lys144 is itself a glycation site; if both K132")
    print("   and K144 are modified the peptide becomes beta121-146 -- monitor both):")
    for a, b, p in around:
        print(f"      beta{a}-{b}: {p}")


SIDE_CHAIN = ("CB", "CG", "CG1", "CG2", "CD", "CD1", "CD2", "CE", "CE1", "CE2", "CZ",
              "OG", "OG1", "OH", "OE1", "OE2", "OD1", "OD2", "NZ", "NE2", "ND1", "SG")

# Buried surface area at the lateral contact, from predict_patch_from_structure.py
# (artifacts/interface_patch.tsv). Zero means "not an interface residue".
BURIED_AT_CONTACT = {95: 26.7, 66: 15.7, 87: 65.1, 84: 29.8, 82: 0.0,
                     144: 0.0, 65: 0.0, 93: 0.0}

ACCEPTOR_HANDLES = [("Lys95 NZ", 95, "NZ"), ("Lys66 NZ", 66, "NZ"),
                    ("Thr87 OG1", 87, "OG1"), ("Thr84 OG1", 84, "OG1"),
                    ("Lys82 NZ", 82, "NZ"), ("Lys144 NZ", 144, "NZ"),
                    ("Lys65 NZ", 65, "NZ"), ("Cys93 SG", 93, "SG")]

VERDICT = {
    95: "PRIMARY -- most buried amine, furthest viable from heme",
    66: "backup -- reactive (no carboxylate) but 8.5 A from heme Fe",
    87: "ideal site (validated by beta-T87Q) but a poor nucleophile",
    84: "poor nucleophile, low exposure",
    82: "REJECTED -- it IS the 2,3-BPG site",
    144: "REJECTED -- T-state salt-bridge network",
    65: "not an interface residue",
    93: "REJECTED -- NEM here perturbs O2 affinity (see below)",
}


def q6_acceptor_anchors(loaded):
    """Candidate anchors for the Program B chemical probe."""
    import math

    print("\n" + "=" * 92)
    print("6. ACCEPTOR-SIDE probe anchors (Program B) -- PROBE_CAMPAIGN.md section 4")
    print("=" * 92)
    atoms, ctypes = loaded[STRUCTURES[0][0]]
    ch = "B"

    face = sel(atoms, chain=ch, resseq=(70, 85, 88), name=SIDE_CHAIN, het=False)
    fe = sel(atoms, chain=ch, name="FE", het=True)
    his92 = sel(atoms, chain=ch, resseq=92, name=SIDE_CHAIN, het=False)
    bpg = []
    for c, t in ctypes.items():
        if t != "beta":
            continue
        bpg += sel(atoms, chain=c, resseq=1, name="N", het=False)
        bpg += sel(atoms, chain=c, resseq=82, name="NZ", het=False)
        bpg += sel(atoms, chain=c, resseq=143, name=("ND1", "NE2"), het=False)
    if not (face and fe and his92 and bpg):
        print("   reference atoms missing; skipping")
        return
    bpg_centre = (sum(a.x for a in bpg) / len(bpg), sum(a.y for a in bpg) / len(bpg),
                  sum(a.z for a in bpg) / len(bpg))

    print(f"   {'handle':<11}{'SASA':>7}{'>face':>7}{'>HemFe':>8}{'>His92':>8}{'>BPG':>7}"
          f"{'buried':>8}  {'carboxylate':<16}verdict")
    for name, rs, an in ACCEPTOR_HANDLES:
        hit = sel(atoms, chain=ch, resseq=rs, name=an, het=False)
        if not hit:
            print(f"   {name:<11} not modelled")
            continue
        h = hit[0]
        p = (h.x, h.y, h.z)
        v = next(iter(sasa([h], atoms).values()))
        acids = sorted((dist(p, a), f"{a.resname}{a.resseq}") for a in atoms
                       if (a.resname, a.name) in CARBOXYLATE and dist(p, a) <= 6.0)
        carb = f"{acids[0][1]} {acids[0][0]:.1f}A" if acids else "none"
        print(f"   {name:<11}{v:>7.1f}{min(dist(p, a) for a in face):>7.1f}"
              f"{dist(p, fe[0]):>8.1f}{min(dist(p, a) for a in his92):>8.1f}"
              f"{math.dist(p, bpg_centre):>7.1f}{BURIED_AT_CONTACT.get(rs, 0.0):>8.1f}"
              f"  {carb:<16}{VERDICT.get(rs, '')}")

    # why Cys93 is rejected, and the retraction
    print("\n   beta Cys93, in detail -- the convenient handle that would ruin the experiment:")
    print(f"   {'structure':<20}{'chain':<7}{'SG SASA':>9}{'His146-Asp94':>14}")
    for label, _, _ in STRUCTURES:
        at, ct = loaded[label]
        for c in sorted(k for k, t in ct.items() if t == "beta"):
            sg = sel(at, chain=c, resseq=93, name="SG", het=False)
            h146 = sel(at, chain=c, resseq=146, name=("ND1", "NE2"), het=False)
            d94 = sel(at, chain=c, resseq=94, name=("OD1", "OD2"), het=False)
            if not sg:
                continue
            v = next(iter(sasa(sg, at).values()))
            sb = (f"{min(dist((x.x, x.y, x.z), y) for x in h146 for y in d94):.2f} A"
                  if (h146 and d94) else "--")
            print(f"   {label:<20}{c:<7}{v:>9.1f}{sb:>14}")
    print("\n   The T-state His146-Asp94 salt bridge is formed (2.6-3.5 A) and broken in R")
    print("   (>10 A), as expected. But do NOT read warhead selectivity off the SASA column:")
    print("   static accessibility is not reactivity, and experimentally beta Cys93 is MORE")
    print("   reactive in oxy/R Hb (hence S-nitrosylation on oxygenation). An earlier")
    print("   revision of TARGET_PROGRAMS.md claimed a ~5x T-selective thiol from these")
    print("   numbers; that is retracted.")
    print("\n   Cys93 is rejected for a stronger, independent reason: NEM at beta Cys93 raises")
    print("   O2 affinity, lowers cooperativity and reduces the Bohr effect. It is 7.1 A from")
    print("   His92, the proximal heme ligand. Using it would manufacture the exact artefact")
    print("   the probe exists to measure.")

    print("\n   Counter-selection epitope (display selection in PROBE_CAMPAIGN.md section 5)")
    print("   needs the validated positions solvent-exposed enough to select against:")
    for rs in (87, 73):
        s = sel(atoms, chain=ch, resseq=rs, het=False)
        if s:
            print(f"      beta{s[0].resname}{rs}: SASA "
                  f"{next(iter(sasa(s, atoms).values())):.1f} A^2")


def main():
    loaded = {}
    for label, pdb_id, tetramer in STRUCTURES:
        atoms = load(pdb_id, tetramer)
        loaded[label] = (atoms, chain_types(atoms))

    q1_state_dependence(loaded)
    q2_salt_bridge(loaded)
    q3_competing_amines(loaded)
    q4_glycation_rule(loaded)
    q5_readout()
    q6_acceptor_anchors(loaded)

    print("\n" + "=" * 92)
    print("Donor face (Program A)    -> SCREEN_DESIGN.md")
    print("Acceptor face (Program B) -> PROBE_CAMPAIGN.md")
    print("=" * 92)


if __name__ == "__main__":
    sys.exit(main())
