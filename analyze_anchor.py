"""Characterise the candidate covalent anchors on the beta6 donor face.

Backs the design in SCREEN_DESIGN.md. Answers four questions:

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

    print("\n" + "=" * 92)
    print("See SCREEN_DESIGN.md for the screen these numbers imply.")
    print("=" * 92)


if __name__ == "__main__":
    sys.exit(main())
