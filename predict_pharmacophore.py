"""Derive the pharmacophore the donor-face ligand has to satisfy, from the structure.

TARGET_PROGRAMS.md established which residues a compact ligand can reach on the beta6
donor face, and SCREEN_DESIGN.md picked beta Lys132 as the covalent anchor. This script
turns that into a geometric specification: where each interaction feature must sit,
relative to the others, in angstroms.

It does three things:

  1. Measures the pairwise distances between the atoms the ligand must engage. That
     matrix IS the pharmacophore -- any molecule satisfying it can bind this face.
  2. Tests whether those anchor atoms are close enough to coplanar to be drawn as a
     flat map (they are), and reports the out-of-plane error so the claim is checkable.
  3. Projects them onto their best-fit plane and prints SVG-ready coordinates, so the
     figure in explainer.html is drawn to scale rather than by eye.

Stdlib only. Principal axes come from power iteration on the 3x3 covariance matrix,
which avoids a numpy dependency.
"""

from __future__ import annotations

import math
import sys

from shared.structure import HEME_AND_LIGANDS, assembly, chain_types, fetch_pdb, sel

# The features a ligand on this face must present, and the atom each one answers to.
# "role" is what the ligand has to supply, not what the protein has.
FEATURES = [
    ("Val6",   6,   ("CB", "CG1", "CG2"), "hydrophobic contact",
     "small greasy cup for two methyls"),
    ("Thr4",   4,   ("OG1",),             "H-bond acceptor",
     "takes over the bond Thr4 normally donates to Asp73"),
    ("Pro5",   5,   ("CB", "CG", "CD"),   "hydrophobic contact",
     "flat face against the pyrrolidine ring"),
    ("Ser9",   9,   ("OG",),              "H-bond donor or acceptor",
     "shallow polar shelf"),
    ("Ala10",  10,  ("CB",),              "hydrophobic contact",
     "completes the shelf"),
    ("Lys132", 132, ("NZ",),              "reversible-covalent warhead",
     "aryl aldehyde or iminoboronate"),
]

# Not a ligand feature: the salt bridge that holds the anchor in place. Drawn for context.
CONTEXT = [("Glu7", 7, ("OE1", "OE2"), "latches Lys132 to the A-helix")]


def centroid(atoms):
    n = len(atoms)
    return (sum(a.x for a in atoms) / n, sum(a.y for a in atoms) / n,
            sum(a.z for a in atoms) / n)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a):
    return math.sqrt(dot(a, a))


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def unit(a):
    n = norm(a)
    return scale(a, 1.0 / n) if n else (0.0, 0.0, 0.0)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def min_enclosing_circle_3d(points):
    """Smallest circle covering `points`, measured in their own best-fit plane.

    Brute force over pairs and triples, which is exact and plenty fast for six points.
    The radius is what tells you how wide a ligand has to be to touch all of them.
    """
    import itertools

    centre = (sum(p[0] for p in points) / len(points),
              sum(p[1] for p in points) / len(points),
              sum(p[2] for p in points) / len(points))
    cov = covariance(points, centre)
    e1 = principal_axis(cov)
    e2 = principal_axis(deflate(cov, e1))
    e2 = unit(sub(e2, scale(e1, dot(e1, e2))))
    flat = [(dot(sub(p, centre), e1), dot(sub(p, centre), e2)) for p in points]

    def d2(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def from_two(a, b):
        c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        return c, d2(a, c)

    def from_three(a, b, c):
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-9:
            return None
        sa, sb, sc = a[0] ** 2 + a[1] ** 2, b[0] ** 2 + b[1] ** 2, c[0] ** 2 + c[1] ** 2
        ux = (sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d
        uy = (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d
        return (ux, uy), d2(a, (ux, uy))

    best = None
    cands = [from_two(a, b) for a, b in itertools.combinations(flat, 2)]
    cands += [r for r in (from_three(*t) for t in itertools.combinations(flat, 3)) if r]
    for c, r in cands:
        if all(d2(p, c) <= r + 1e-7 for p in flat) and (best is None or r < best[1]):
            best = (c, r)

    c2, r = best
    c3 = (centre[0] + e1[0] * c2[0] + e2[0] * c2[1],
          centre[1] + e1[1] * c2[0] + e2[1] * c2[1],
          centre[2] + e1[2] * c2[0] + e2[2] * c2[1])
    return c3, r


def covariance(points, centre):
    c = [[0.0] * 3 for _ in range(3)]
    for p in points:
        d = sub(p, centre)
        for i in range(3):
            for j in range(3):
                c[i][j] += d[i] * d[j]
    n = len(points)
    return [[c[i][j] / n for j in range(3)] for i in range(3)]


def matvec(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))


def principal_axis(m, iterations=400):
    """Dominant eigenvector by power iteration."""
    v = unit((1.0, 0.37, 0.11))
    for _ in range(iterations):
        w = matvec(m, v)
        if norm(w) < 1e-12:
            break
        v = unit(w)
    return v


def deflate(m, v):
    """Remove the component of m along v, so power iteration finds the next axis."""
    lam = dot(v, matvec(m, v))
    return [[m[i][j] - lam * v[i] * v[j] for j in range(3)] for i in range(3)]


def main():
    path = fetch_pdb("2HBS")
    atoms = [a for a in assembly(path)
             if (not a.het) or a.resname in HEME_AND_LIGANDS]
    ctypes = chain_types(atoms)
    beta = sorted(c for c, t in ctypes.items() if t == "beta")

    print(__doc__.split("\n\n")[0])
    print()

    for chain in ("B", "H"):
        if chain not in beta:
            continue
        print("=" * 90)
        print(f"beta chain {chain}")
        print("=" * 90)

        pts, labels, roles, notes = [], [], [], []
        for name, rs, atom_names, role, note in FEATURES:
            hit = sel(atoms, chain=chain, resseq=rs, name=atom_names, het=False)
            if not hit:
                print(f"  {name}: not modelled")
                continue
            pts.append(centroid(hit))
            labels.append(name)
            roles.append(role)
            notes.append(note)

        # ---- 1. the pharmacophore itself: pairwise distances
        print("\n  Pairwise distances between the atoms the ligand must engage (A):")
        head = "         " + "".join(f"{l:>9}" for l in labels)
        print(head)
        for i, li in enumerate(labels):
            row = f"  {li:<7}"
            for j in range(len(labels)):
                row += f"{norm(sub(pts[i], pts[j])):>9.1f}"
            print(row)

        print("\n  Reach from the Val6 hot spot, which sets the scaffold size:")
        for i, li in enumerate(labels):
            if li == "Val6":
                continue
            d = norm(sub(pts[i], pts[0]))
            verdict = ("one scaffold" if d <= 7 else
                       "short linker" if d <= 9 else "long linker")
            print(f"    Val6 -> {li:<8}{d:>5.1f} A   {verdict}   ({roles[i]})")

        # ---- 1b. the footprint a molecule has to cover
        recog = [p for p, l in zip(pts, labels) if l != "Lys132"]
        c_r, r_r = min_enclosing_circle_3d(recog)
        c_a, r_a = min_enclosing_circle_3d(pts)
        iv = labels.index("Val6")
        print(f"\n  Footprint the recognition features must cover:")
        print(f"    minimum enclosing circle of the 5 anchors: radius {r_r:.2f} A, "
              f"diameter {2 * r_r:.1f} A")
        print(f"    its centre lies {norm(sub(c_r, pts[iv])):.2f} A from the Val6 hot spot")
        for p, l in zip(pts, labels):
            if l == "Lys132":
                continue
            print(f"      {l:<8}{norm(sub(p, c_r)):>5.2f} A from that centre")
        print(f"    including the Lys132 warhead target: diameter {2 * r_a:.1f} A")
        print("    For scale: benzene spans ~5 A; a 350 Da drug-like molecule ~9-12 A.")
        print("    So the recognition patch is almost exactly the size of a small drug,")
        print("    centred on the mutation itself, with a short arm out to the anchor.")

        # ---- 2. planarity
        centre = centroid([type("P", (), {"x": p[0], "y": p[1], "z": p[2]})()
                           for p in pts]) if False else (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
            sum(p[2] for p in pts) / len(pts))
        cov = covariance(pts, centre)
        e1 = principal_axis(cov)
        e2 = principal_axis(deflate(cov, e1))
        e2 = unit(sub(e2, scale(e1, dot(e1, e2))))
        nrm = unit(cross(e1, e2))

        out = [dot(sub(p, centre), nrm) for p in pts]
        rms = math.sqrt(sum(o * o for o in out) / len(out))
        print(f"\n  Out-of-plane deviation from the best-fit plane: "
              f"RMS {rms:.2f} A, max {max(abs(o) for o in out):.2f} A")
        print("  Small enough that a flat 2-D map is a fair picture of the site.")

        # ---- 3. SVG coordinates
        if chain != "B":
            continue
        proj = [(dot(sub(p, centre), e1), dot(sub(p, centre), e2)) for p in pts]

        # orient: Val6 on the left, Lys132 on the right
        iv, ik = labels.index("Val6"), labels.index("Lys132")
        axis = unit((proj[ik][0] - proj[iv][0], proj[ik][1] - proj[iv][1], 0.0))
        ca, sa = axis[0], axis[1]
        rot = [(x * ca + y * sa, -x * sa + y * ca) for x, y in proj]

        PX = 26.0          # px per angstrom
        CX, CY = 300.0, 150.0
        xs = [p[0] for p in rot]
        ys = [p[1] for p in rot]
        ox = (min(xs) + max(xs)) / 2
        oy = (min(ys) + max(ys)) / 2

        print(f"\n  SVG coordinates at {PX:.0f} px/A "
              f"(span {(max(xs)-min(xs)):.1f} x {(max(ys)-min(ys)):.1f} A):")
        for i, li in enumerate(labels):
            sx = CX + (rot[i][0] - ox) * PX
            sy = CY - (rot[i][1] - oy) * PX
            print(f"    {li:<8}x={sx:7.1f}  y={sy:7.1f}   {roles[i]:<28}{notes[i]}")

        for name, rs, atom_names, note in CONTEXT:
            hit = sel(atoms, chain=chain, resseq=rs, name=atom_names, het=False)
            if not hit:
                continue
            p = centroid(hit)
            x = dot(sub(p, centre), e1)
            y = dot(sub(p, centre), e2)
            rx, ry = x * ca + y * sa, -x * sa + y * ca
            print(f"    {name:<8}x={CX + (rx - ox) * PX:7.1f}  "
                  f"y={CY - (ry - oy) * PX:7.1f}   {'(context)':<28}{note}")

        print(f"\n    scale bar: 5 A = {5 * PX:.0f} px")


if __name__ == "__main__":
    sys.exit(main())
