"""Compare the two candidate target sites for blocking HbS polymerization.

  PROGRAM A -- the donor face: the beta-globin A-helix surface around Val6 (Thr4, Pro5, Val6,
               Ser9, Ala10, Ala13), the side that *donates* Val6 into a neighbouring tetramer.
  PROGRAM B -- the acceptor depression: beta Ala70 / Phe85 / Leu88 (plus Asp73, Thr84, Thr87),
               the side that *receives* it.

Run across a matched structure set so quaternary state and the beta6 mutation are separable:

  2HBS  deoxy HbS   T-state   beta6 = Val   (the lateral contact is formed in this lattice)
  5E6E  CO-HbS      R-state   beta6 = Val   (same protein, no contact -- negative control)
  2DN2  deoxy HbA   T-state   beta6 = Glu   (1.25 A)
  2DN1  oxy HbA     R-state   beta6 = Glu   (1.25 A)

Reports, for each site and structure:
  1. ligandability  -- enclosure and cavity volume, against two internal reference sites
                       (the heme pocket, and the alpha-cleft site voxelotor actually drugs)
  2. geometry       -- pairwise distances between addressable atoms, i.e. what one scaffold
                       can realistically span
  3. covalent handles -- every nucleophile within reach, since neither site has a cavity
  4. functional risk  -- distance to the heme iron and the 2,3-BPG effector site

Stdlib only. First run downloads four PDB entries into artifacts/.
"""

from __future__ import annotations

import math
import os
import sys

from shared.structure import (HEME_AND_LIGANDS, assembly, centroid, chain_types, dist,
                              fetch_pdb, grid, pocket_profile, sasa, sel)

# --------------------------------------------------------------------------- setup

STRUCTURES = [
    # label,                       pdb,   chains of one tetramer, beta chain to analyse
    ("2HBS deoxy HbS  T  beta6=Val", "2HBS", "ABCD", "B"),
    ("5E6E CO-HbS     R  beta6=Val", "5E6E", "ABIJ", "B"),
    ("2DN2 deoxy HbA  T  beta6=Glu", "2DN2", "ABCD", "B"),
    ("2DN1 oxy HbA    R  beta6=Glu", "2DN1", "ABIJ", "B"),
]

DONOR_FACE = (4, 6, 9, 10)          # Thr4, Val6/Glu6, Ser9, Ala10
ACCEPTOR = (70, 85, 88)             # Ala70, Phe85, Leu88
HEME_POCKET = (42, 63, 67, 92, 106)  # Phe42, His63(E7), Val67, His92(F8), Leu106

SIDE_CHAIN = ("CB", "CG", "CG1", "CG2", "CD", "CD1", "CD2", "CE", "CE1", "CE2", "CZ",
              "OG", "OG1", "OH", "OE1", "OE2", "OD1", "OD2", "NZ", "NE2", "ND1", "SG")

# Nucleophiles a reversible-covalent warhead could plausibly address.
NUCLEOPHILES = {
    ("LYS", "NZ"): "Lys e-amine",
    ("CYS", "SG"): "Cys thiol",
    ("HIS", "NE2"): "His imidazole",
    ("TYR", "OH"): "Tyr phenol",
    ("SER", "OG"): "Ser hydroxyl",
    ("THR", "OG1"): "Thr hydroxyl",
}

# Addressable atoms on the donor face, for the span calculation.
DONOR_ATOMS = [("V1 N-term", 1, "N"), ("H2 NE2", 2, "NE2"), ("T4 OG1", 4, "OG1"),
               ("res6 tip", 6, ("CG1", "OE1")), ("S9 OG", 9, "OG"), ("A10 CB", 10, "CB"),
               ("A13 CB", 13, "CB"), ("K17 NZ", 17, "NZ"), ("K132 NZ", 132, "NZ")]

BPG_SITE = [(1, "N"), (82, "NZ"), (143, ("ND1", "NE2"))]  # 2,3-BPG contacts on beta chains


def load(pdb_id, tetramer):
    path = fetch_pdb(pdb_id)
    atoms = assembly(path)
    atoms = [a for a in atoms if (not a.het) or a.resname in HEME_AND_LIGANDS]
    return [a for a in atoms if a.chain in tetramer]


def fmt(p):
    if p is None:
        return "fully buried, no accessible points"
    return (f"mean_enc={p['mean_enclosure']:.2f}  max_enc={p['max_enclosure']:.2f}  "
            f"deep_frac={p['deep_fraction']:.2f}  cavity={p['cavity_volume']:>6.1f} A^3")


# --------------------------------------------------------------------- 1. ligandability

def ligandability(loaded):
    print("=" * 100)
    print("1. LIGANDABILITY -- is either site actually a pocket?")
    print("=" * 100)
    print("   enclosure = fraction of rays from a water-accessible point that hit protein")
    print("   within 12 A. Calibrate against the two reference sites at the bottom.\n")

    for site_name, resseqs in (("PROGRAM A  donor face      ", DONOR_FACE),
                               ("PROGRAM B  acceptor depr.  ", ACCEPTOR)):
        for label, _, tetramer, bch in STRUCTURES:
            atoms, _ = loaded[label]
            site = sel(atoms, chain=bch, resseq=resseqs, name=SIDE_CHAIN, het=False)
            if not site:
                continue
            print(f"   {site_name} {label:<30} {fmt(pocket_profile(site, atoms))}")
        print()

    print("   -- reference sites, same method --")
    label, _, tetramer, bch = STRUCTURES[0]
    atoms, ctypes = loaded[label]
    heme_site = sel(atoms, chain=bch, resseq=HEME_POCKET, name=SIDE_CHAIN, het=False)
    no_heme = [a for a in atoms if not a.het]
    print(f"   REFERENCE  heme pocket (heme removed), 2HBS beta {bch}        "
          f"{fmt(pocket_profile(heme_site, no_heme))}")

    for label, _, tetramer, bch in STRUCTURES:
        atoms, ctypes = loaded[label]
        alphas = sorted(c for c, t in ctypes.items() if t == "alpha")
        cleft = []
        for c in alphas:
            cleft += sel(atoms, chain=c, resseq=1, name=("N", "CA", "CB", "CG1", "CG2"),
                         het=False)
        if not cleft:
            print(f"   REFERENCE  alpha-cleft (voxelotor site)  {label:<30} "
                  f"alpha Val1 not modelled")
            continue
        print(f"   REFERENCE  alpha-cleft (voxelotor site)  {label:<30} "
              f"{fmt(pocket_profile(cleft, atoms))}")


# ------------------------------------------------------------------------ 2. geometry

def geometry(loaded):
    print("\n" + "=" * 100)
    print("2. GEOMETRY -- what can one scaffold span?")
    print("=" * 100)
    for label, _, tetramer, bch in STRUCTURES:
        atoms, _ = loaded[label]
        pts = {}
        for name, rs, an in DONOR_ATOMS:
            hit = sel(atoms, chain=bch, resseq=rs, name=an, het=False)
            if hit:
                pts[name] = hit[0]
        if "res6 tip" not in pts:
            continue
        print(f"\n   -- {label} (beta {bch}): distance from the res6 side-chain tip")
        anchor = pts["res6 tip"]
        for name, a in sorted(pts.items(),
                              key=lambda kv: dist((anchor.x, anchor.y, anchor.z), kv[1])):
            d = dist((anchor.x, anchor.y, anchor.z), a)
            verdict = ("same scaffold" if d <= 8 else
                       "needs a linker" if d <= 13 else "out of reach")
            print(f"      {name:<12}{d:>6.1f} A   {verdict}")


# ------------------------------------------------------------- 3. covalent handles

def covalent_handles(loaded):
    print("\n" + "=" * 100)
    print("3. COVALENT HANDLES -- nucleophiles within 12 A (neither site has a cavity,")
    print("   so potency on a flat surface realistically needs a tether)")
    print("=" * 100)
    label, _, tetramer, bch = STRUCTURES[0]
    atoms, ctypes = loaded[label]

    for site_name, resseqs in (("PROGRAM A  donor face", DONOR_FACE),
                               ("PROGRAM B  acceptor depression", ACCEPTOR)):
        site = sel(atoms, chain=bch, resseq=resseqs, name=SIDE_CHAIN, het=False)
        rows, seen = [], set()
        for a in atoms:
            if a.het:
                continue
            tag = NUCLEOPHILES.get((a.resname, a.name))
            if a.resseq == 1 and a.name == "N":
                tag = "N-terminal a-amine"
            if not tag:
                continue
            d = min(dist((s.x, s.y, s.z), a) for s in site)
            if d <= 12.0 and (a.chain, a.resseq) not in seen:
                seen.add((a.chain, a.resseq))
                rows.append((d, a, tag))
        rows.sort()
        print(f"\n   {site_name} ({label}, beta {bch})")
        for d, a, tag in rows:
            ct = ctypes.get(a.chain, "?")
            print(f"      {d:>5.1f} A  {a.resname + str(a.resseq):<10}"
                  f"{a.chain + ' (' + ct + ')':<12}{tag}")


# -------------------------------------------------------------- 4. functional risk

def functional_risk(loaded):
    print("\n" + "=" * 100)
    print("4. FUNCTIONAL RISK -- proximity to the oxygen-transport machinery")
    print("=" * 100)
    print("   Perturbing O2 affinity is the liability that withdrew voxelotor, so distance")
    print("   from the heme and the 2,3-BPG effector site is a safety argument.\n")
    for label, _, tetramer, bch in STRUCTURES:
        atoms, ctypes = loaded[label]
        fe = sel(atoms, chain=bch, name="FE", het=True)
        donor = sel(atoms, chain=bch, resseq=6, name=SIDE_CHAIN, het=False)
        acceptor = sel(atoms, chain=bch, resseq=ACCEPTOR, name=SIDE_CHAIN, het=False)
        bpg = []
        for c, t in ctypes.items():
            if t != "beta":
                continue
            for rs, an in BPG_SITE:
                bpg += sel(atoms, chain=c, resseq=rs, name=an, het=False)
        if not (fe and donor and acceptor and bpg):
            print(f"   {label}: missing reference atoms")
            continue
        cb, cd, ca = centroid(bpg), centroid(donor), centroid(acceptor)
        print(f"   {label}")
        print(f"      donor face (res6)      -> heme Fe {dist(cd, fe[0]):>5.1f} A"
              f"   -> 2,3-BPG site {math.dist(cd, cb):>5.1f} A")
        print(f"      acceptor depression    -> heme Fe {dist(ca, fe[0]):>5.1f} A"
              f"   -> 2,3-BPG site {math.dist(ca, cb):>5.1f} A")

    # the allosteric residues that sit against the acceptor depression
    label, _, tetramer, bch = STRUCTURES[0]
    atoms, _ = loaded[label]
    acceptor = sel(atoms, chain=bch, resseq=ACCEPTOR, name=SIDE_CHAIN, het=False)
    print(f"\n   Allosterically critical residues near the acceptor depression ({label}):")
    critical = {92: "His92 (F8) -- the proximal heme ligand",
                63: "His63 (E7) -- the distal heme histidine",
                143: "His143 -- 2,3-BPG contact",
                82: "Lys82 -- 2,3-BPG contact",
                145: "Tyr145 -- T-state C-terminal salt bridge",
                146: "His146 -- T-state C-terminal salt bridge"}
    for rs, note in sorted(critical.items()):
        hit = sel(atoms, chain=bch, resseq=rs, name=SIDE_CHAIN, het=False)
        if not hit:
            continue
        d = min(dist((s.x, s.y, s.z), a) for s in acceptor for a in hit)
        print(f"      {d:>5.1f} A  {note}")


# ---------------------------------------------------------------- 5. state-dependence

def state_dependence(loaded):
    print("\n" + "=" * 100)
    print("5. CONFORMATIONAL SELECTIVITY -- how much does each site change between T and R?")
    print("=" * 100)
    print("   start_here/1.md plans to buy specificity from T-state selectivity. Test it.\n")
    print(f"   {'structure':<32}{'res6 SASA':>11}{'Phe85':>8}{'Leu88':>8}{'Ala70':>8}"
          f"{'Cys93':>8}")
    for label, _, tetramer, bch in STRUCTURES:
        atoms, _ = loaded[label]
        sub = sel(atoms, chain=bch, resseq=(6, 85, 88, 70, 93), het=False)
        s = sasa(sub, atoms)
        by_res = {k[1]: v for k, v in s.items()}
        print(f"   {label:<32}{by_res.get(6, 0):>11.1f}{by_res.get(85, 0):>8.1f}"
              f"{by_res.get(88, 0):>8.1f}{by_res.get(70, 0):>8.1f}"
              f"{by_res.get(93, 0):>8.1f}")
    print("\n   Note on Cys93: these are whole-residue values. On the SG atom alone it is")
    print("   5.8-7.7 A^2 (T) vs 0.0 A^2 (R). Do NOT read warhead selectivity off this --")
    print("   static accessibility is not reactivity, and experimentally beta Cys93 is MORE")
    print("   reactive in oxy/R Hb (hence S-nitrosylation on oxygenation). It is also")
    print("   disqualified as an anchor: NEM at beta Cys93 raises O2 affinity and lowers")
    print("   cooperativity. See PROBE_CAMPAIGN.md section 4.")


def main():
    print(__doc__)
    loaded = {}
    for label, pdb_id, tetramer, bch in STRUCTURES:
        atoms = load(pdb_id, tetramer)
        ctypes = chain_types(atoms)
        loaded[label] = (atoms, ctypes)
        betas = sorted(c for c, t in ctypes.items() if t == "beta")
        print(f"  {label}: {len(atoms)} atoms, beta chains {betas}")
    print()

    ligandability(loaded)
    geometry(loaded)
    covalent_handles(loaded)
    functional_risk(loaded)
    state_dependence(loaded)

    print("\n" + "=" * 100)
    print("See TARGET_PROGRAMS.md for what these numbers mean for each program.")
    print("=" * 100)


if __name__ == "__main__":
    sys.exit(main())
