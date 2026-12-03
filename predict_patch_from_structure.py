"""Find the druggable patch on the HbS polymerization contact from structure, not from sequence.

Replaces the sliding-window-over-ProtBERT-logits approach in predict_allosteric_patch.py
(see SCIENCE_REVIEW.md section 3.1 for why that score had no physical meaning).

What this does:

  1. Downloads the deoxyhemoglobin S crystal structure (PDB 2HBS). Its asymmetric unit
     contains two tetramers packed so that one beta6 Val inserts into the hydrophobic
     acceptor depression of a neighbouring tetramer -- the lateral contact that nucleates
     the sickle fiber.
  2. Locates that donor/acceptor contact by geometry.
  3. Ranks every interface residue by the solvent-accessible surface area it *loses* on
     polymerization (Shrake-Rupley, probe 1.4 A). Buried area is a defensible proxy for
     "how much does this residue contribute to the contact", which is the question the
     patch search was actually trying to ask.
  4. Checks itself against the positions that human genetics has already validated.

For the follow-on analysis of what to do with each face of this contact -- ligandability,
covalent handles, oxygen-affinity risk -- see analyze_target_sites.py and TARGET_PROGRAMS.md.

Stdlib only; matplotlib is optional and only used for the plot.

Caveats, stated because they matter:
  - Crystal packing is a *model* for the fiber, not the fiber. 2HBS's lateral contact is the
    one historically identified with the fiber contact, but a serious design pass should
    repeat this against a fiber reconstruction.
  - Waters are excluded; heme is included. beta85/beta88 border the heme pocket.
  - Run it against a liganded HbS structure (5E6E, R-state CO-HbS) as a negative control:
    the contact should vanish.
"""

from __future__ import annotations

import collections
import math
import os
import sys

from shared.structure import (HEME_AND_LIGANDS, assembly, centroid, chain_types, dist,
                              fetch_pdb, grid, near, sasa, sel)

PDB_ID = "2HBS"
OUT_TABLE = os.path.join("artifacts", "interface_patch.tsv")
OUT_PLOT = os.path.join("artifacts", "interface_patch.png")

CONTACT_CUTOFF = 5.0  # A, heavy-atom distance defining "at the interface"

# Chain roles in the 2HBS asymmetric unit: two tetramers, alpha2beta2 each.
TETRAMER_1 = "ABCD"  # A, C = alpha; B, D = beta
TETRAMER_2 = "EFGH"  # E, G = alpha; F, H = beta

VAL6_SIDE_CHAIN = ("CB", "CG1", "CG2")


def find_donor_contact(atoms, beta_chains=("B", "D", "F", "H")):
    """Which beta chain donates its Val6 side chain into another chain's depression?"""
    found = []
    for ch in beta_chains:
        donor = sel(atoms, chain=ch, resseq=6, name=VAL6_SIDE_CHAIN, het=False)
        if not donor:
            continue
        if donor[0].resname != "VAL":
            print(f"  note: chain {ch} residue 6 is {donor[0].resname}, not VAL "
                  f"(is this really HbS?)")
        partners = collections.defaultdict(lambda: math.inf)
        for d in donor:
            for a in atoms:
                if a.chain == ch:
                    continue
                r = dist((d.x, d.y, d.z), a)
                if r <= CONTACT_CUTOFF:
                    k = (a.chain, a.resseq, a.resname)
                    partners[k] = min(partners[k], r)
        if partners:
            found.append((ch, dict(partners)))
    return found


def interface_residues(side_a, side_b):
    g, cell = grid(side_b)
    iface = set()
    for a in side_a:
        for b in near((a.x, a.y, a.z), g, cell, CONTACT_CUTOFF):
            if dist((a.x, a.y, a.z), b) <= CONTACT_CUTOFF:
                iface.add((a.chain, a.resseq, a.resname))
                iface.add((b.chain, b.resseq, b.resname))
    return iface


def main():
    path = fetch_pdb(PDB_ID)
    atoms = [a for a in assembly(path)
             if (not a.het) or a.resname in HEME_AND_LIGANDS]
    ctypes = chain_types(atoms)
    print(f"{PDB_ID}: {len(atoms)} heavy atoms, chains "
          f"{''.join(sorted({a.chain for a in atoms}))}")

    # --- 1. locate the beta6 donor/acceptor lateral contact
    print(f"\n=== beta6 Val donor contacts (<= {CONTACT_CUTOFF:.1f} A to another chain) ===")
    contacts = find_donor_contact(atoms)
    if not contacts:
        print("  none found -- this structure does not contain the lateral contact.")
        print("  (expected for liganded/R-state HbS: that is the negative control.)")
        return
    for ch, partners in contacts:
        ranked = sorted(partners.items(), key=lambda kv: kv[1])
        print(f"  chain {ch} Val6 -> " + ", ".join(
            f"{c}/{rn}{rs} {d:.2f}A" for (c, rs, rn), d in ranked[:8]))

    donor_chain = contacts[0][0]
    acceptor_chain = min(contacts[0][1].items(), key=lambda kv: kv[1])[0][0]
    donor_tet = TETRAMER_1 if donor_chain in TETRAMER_1 else TETRAMER_2
    acceptor_tet = TETRAMER_1 if acceptor_chain in TETRAMER_1 else TETRAMER_2
    print(f"\n  donor tetramer {donor_tet} (beta chain {donor_chain}) -> "
          f"acceptor tetramer {acceptor_tet} (beta chain {acceptor_chain})")

    n_total = len(sel(atoms, chains="BDFH", resseq=6, name="CB", het=False))
    print(f"  {len(contacts)} of {n_total} beta6 valines in the asymmetric unit are donors "
          f"(the fiber's double-strand asymmetry)")

    # --- 2. the Thr4 -> Asp73 hydrogen bond that augments the hydrophobic contact
    print("\n=== beta Thr4 OG1 ... beta Asp73 carboxylate (<= 4.0 A) ===")
    t4 = sel(atoms, chains="BDFH", resseq=4, name="OG1", het=False)
    d73 = sel(atoms, chains="BDFH", resseq=73, name=("OD1", "OD2"), het=False)
    hbonds = [(t, d, dist((t.x, t.y, t.z), d)) for t in t4 for d in d73
              if t.chain != d.chain and dist((t.x, t.y, t.z), d) <= 4.0]
    if hbonds:
        for t, d, r in sorted(hbonds, key=lambda x: x[2]):
            print(f"  {t.chain}/THR4 OG1 -- {d.chain}/ASP73 {d.name}: {r:.2f} A")
    else:
        print("  none within 4.0 A")

    # --- 3. rank interface residues by buried surface area
    donor_atoms = [a for a in atoms if a.chain in donor_tet]
    acceptor_atoms = [a for a in atoms if a.chain in acceptor_tet]
    pair = donor_atoms + acceptor_atoms

    iface = interface_residues(donor_atoms, acceptor_atoms)
    subset = [a for a in pair if (a.chain, a.resseq, a.resname) in iface]
    print(f"\nComputing SASA for {len(iface)} interface residues "
          f"({len(subset)} atoms) ...")

    free = {}
    free.update(sasa([a for a in subset if a.chain in donor_tet], donor_atoms))
    free.update(sasa([a for a in subset if a.chain in acceptor_tet], acceptor_atoms))
    bound = sasa(subset, pair)

    rows = sorted(((free[k] - bound[k], free[k], bound[k], k) for k in free), reverse=True)
    total = sum(r[0] for r in rows)

    print("\n=== interface residues ranked by buried surface area ===")
    print(f"{'residue':<14}{'SASA_free':>10}{'SASA_bound':>11}{'buried':>8}  side")
    for d, f, b, k in rows:
        side = "DONOR" if k[0] in donor_tet else "ACCEPTOR"
        print(f"{k[0] + '/' + k[2] + str(k[1]):<14}{f:>10.1f}{b:>11.1f}{d:>8.1f}  "
              f"{side} {ctypes.get(k[0], '?')}")
    print(f"\ntotal buried surface area: {total:.0f} A^2 ({total / 2:.0f} A^2 per side)")
    print("  -- a small protein-protein interface; this is why polymerization is so")
    print("     steeply concentration-dependent, and why a compact ligand is plausible.")

    os.makedirs("artifacts", exist_ok=True)
    with open(OUT_TABLE, "w") as fh:
        fh.write("chain\tresseq\tresname\tchain_type\tside\tsasa_free\tsasa_bound\tburied\n")
        for d, f, b, k in rows:
            side = "donor" if k[0] in donor_tet else "acceptor"
            fh.write(f"{k[0]}\t{k[1]}\t{k[2]}\t{ctypes.get(k[0], '?')}\t{side}"
                     f"\t{f:.2f}\t{b:.2f}\t{d:.2f}\n")
    print(f"\nwrote {OUT_TABLE}")

    # --- 4. known-positive check: does the ranking recover the validated residues?
    print("\n=== sanity check against human-validated anti-sickling positions ===")
    known = {
        (acceptor_chain, 87): "Thr87 -- HbF has Gln87; lovo-cel engineers beta-T87Q",
        (acceptor_chain, 73): "Asp73 -- Hb Korle-Bu (Asp73Asn) inhibits polymerization",
        (acceptor_chain, 85): "Phe85 -- Trp/Ala/Thr substitutions inhibit polymerization",
        (acceptor_chain, 88): "Leu88 -- Leu88Ala raises the gelation concentration",
        (donor_chain, 6): "Val6 -- the sickle mutation itself",
    }
    by_res = {(k[0], k[1]): d for d, f, b, k in rows}
    order = {(k[0], k[1]): i + 1 for i, (d, f, b, k) in enumerate(rows)}
    for key, note in known.items():
        if key in by_res:
            print(f"  rank {order[key]:>2}  {by_res[key]:>6.1f} A^2 buried   {note}")
        else:
            print(f"  NOT AT INTERFACE                     {note}")
    print("  A pipeline that cannot recover these should not be trusted on novel predictions.")

    # --- 5. optional plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed; skipping plot)")
        return

    beta_rows = [(d, k) for d, f, b, k in rows if ctypes.get(k[0]) == "beta"]
    beta_rows.sort(key=lambda r: (r[1][0], r[1][1]))
    labels = [f"{k[0]}/{k[2].title()}{k[1]}" for _, k in beta_rows]
    vals = [d for d, _ in beta_rows]
    colors = ["#c0392b" if k[0] in donor_tet else "#2471a3" for _, k in beta_rows]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_ylabel("buried surface area on\npolymerization ($\\AA^2$)")
    ax.set_title(f"{PDB_ID}: beta-chain residues at the HbS lateral contact "
                 f"(red = donor, blue = acceptor)")
    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=200)
    print(f"wrote {OUT_PLOT}")


if __name__ == "__main__":
    sys.exit(main())
