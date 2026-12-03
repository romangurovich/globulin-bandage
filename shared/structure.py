"""Stdlib-only structural toolkit: PDB parsing, biological assemblies, SASA, pocket probing.

No numpy, no Biopython -- deliberately, so the structural analyses in this repo run anywhere.
Everything here is geometry on heavy atoms.

Conventions:
  - alpha-globin chains are 141 residues, beta-globin chains are 146; `chain_types` uses that.
  - HETATM is kept by default but waters are always dropped. Heme matters for the EF-corner
    analyses, so keep it unless you have a reason not to.
"""

from __future__ import annotations

import collections
import math
import os
import urllib.request

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "FE": 1.80, "P": 1.80}
PROBE = 1.4
RCSB = "https://files.rcsb.org/download/{}.pdb"

# Heme and the ligands bound to its distal face. Crystallisation additives (PO4, MBN, ...)
# are not part of the protein and are excluded by callers that care.
HEME_AND_LIGANDS = {"HEM", "OXY", "CMO"}

Atom = collections.namedtuple("Atom", "chain resseq resname name x y z element het")


# ------------------------------------------------------------------------ IO

def fetch_pdb(pdb_id, cache_dir="artifacts"):
    """Download a PDB entry once and cache it. Returns the local path."""
    pdb_id = pdb_id.upper()
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{pdb_id.lower()}.pdb")
    if not os.path.exists(path):
        url = RCSB.format(pdb_id)
        print(f"  downloading {url}")
        # fixed https URL to RCSB, not user input
        with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as fh:
            fh.write(r.read())
    return path


def parse(path, keep_het=True):
    """Heavy atoms from ATOM (and optionally HETATM) records; altloc A or blank; no waters."""
    out = []
    with open(path) as fh:
        for line in fh:
            rec = line[:6]
            is_atom = rec.startswith("ATOM")
            is_het = rec.startswith("HETATM")
            if not (is_atom or (keep_het and is_het)):
                continue
            if line[16] not in (" ", "A"):
                continue
            element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if element == "H":
                continue
            resname = line[17:20].strip()
            if resname == "HOH":
                continue
            out.append(Atom(
                line[21], int(line[22:26]), resname, line[12:16].strip(),
                float(line[30:38]), float(line[38:46]), float(line[46:54]),
                element, is_het,
            ))
    if not out:
        raise ValueError(f"no atoms parsed from {path}")
    return out


def _biomt(path):
    """REMARK 350 BIOMT matrices for biomolecule 1 only."""
    chains, mats, seen_apply = None, {}, False
    with open(path) as fh:
        for line in fh:
            if not line.startswith("REMARK 350"):
                continue
            text = line[11:].strip()
            if text.startswith("APPLY THE FOLLOWING TO CHAINS:"):
                if seen_apply:
                    break  # a second APPLY block belongs to another biomolecule
                seen_apply = True
                chains = [c.strip() for c in text.split(":", 1)[1].split(",") if c.strip()]
            elif text.startswith("BIOMT") and seen_apply:
                parts = text.split()
                row, idx = int(parts[0][-1]), int(parts[1])
                mats.setdefault(idx, {})[row] = [float(x) for x in parts[2:6]]
    ops = [[m[1], m[2], m[3]] for idx, m in sorted(mats.items()) if len(m) == 3]
    return chains, ops


def assembly(path, keep_het=True):
    """Build biological assembly 1, relabelling symmetry copies with fresh chain ids.

    Entries whose asymmetric unit already is the biological unit come back unchanged.
    """
    atoms = parse(path, keep_het=keep_het)
    chains, ops = _biomt(path)
    if len(ops) <= 1:
        return atoms

    apply_to = set(chains or {a.chain for a in atoms})
    spare = iter("IJKLMNOPQRSTUVWXYZ0123456789")
    out = []
    for i, op in enumerate(ops):
        remap = {}
        for a in atoms:
            if a.chain not in apply_to:
                if i == 0:
                    out.append(a)
                continue
            x = op[0][0] * a.x + op[0][1] * a.y + op[0][2] * a.z + op[0][3]
            y = op[1][0] * a.x + op[1][1] * a.y + op[1][2] * a.z + op[1][3]
            z = op[2][0] * a.x + op[2][1] * a.y + op[2][2] * a.z + op[2][3]
            if i == 0:
                chain = a.chain
            else:
                if a.chain not in remap:
                    remap[a.chain] = next(spare)
                chain = remap[a.chain]
            out.append(a._replace(chain=chain, x=x, y=y, z=z))
    return out


def chain_types(atoms):
    """{chain: 'alpha'|'beta'} by residue count (alpha-globin 141, beta-globin 146)."""
    longest = collections.defaultdict(int)
    for a in atoms:
        if not a.het:
            longest[a.chain] = max(longest[a.chain], a.resseq)
    return {c: ("beta" if n >= 142 else "alpha") for c, n in longest.items()}


def sel(atoms, chain=None, resseq=None, name=None, het=None, chains=None):
    """Small declarative atom selector."""
    def listify(v):
        return v if isinstance(v, (list, tuple, set, frozenset)) else [v]
    out = atoms
    if chain is not None:
        out = [a for a in out if a.chain == chain]
    if chains is not None:
        out = [a for a in out if a.chain in chains]
    if resseq is not None:
        want = set(listify(resseq))
        out = [a for a in out if a.resseq in want]
    if name is not None:
        want = set(listify(name))
        out = [a for a in out if a.name in want]
    if het is not None:
        out = [a for a in out if a.het == het]
    return out


# ------------------------------------------------------------------ geometry

def centroid(atoms):
    n = len(atoms)
    return (sum(a.x for a in atoms) / n, sum(a.y for a in atoms) / n,
            sum(a.z for a in atoms) / n)


def grid(atoms, cell=8.0):
    g = collections.defaultdict(list)
    for a in atoms:
        g[(int(a.x // cell), int(a.y // cell), int(a.z // cell))].append(a)
    return g, cell


def near(point, g, cell, radius):
    span = int(radius // cell) + 1
    gx, gy, gz = int(point[0] // cell), int(point[1] // cell), int(point[2] // cell)
    for dx in range(-span, span + 1):
        for dy in range(-span, span + 1):
            for dz in range(-span, span + 1):
                yield from g.get((gx + dx, gy + dy, gz + dz), ())


def dist(point, atom):
    return math.sqrt((point[0] - atom.x) ** 2 + (point[1] - atom.y) ** 2
                     + (point[2] - atom.z) ** 2)


def _fibonacci_sphere(n):
    inc = math.pi * (3.0 - math.sqrt(5.0))
    off = 2.0 / n
    pts = []
    for k in range(n):
        y = k * off - 1 + off / 2
        r = math.sqrt(max(0.0, 1 - y * y))
        phi = k * inc
        pts.append((math.cos(phi) * r, y, math.sin(phi) * r))
    return pts


SPHERE_200 = _fibonacci_sphere(200)
SPHERE_100 = _fibonacci_sphere(100)


def sasa(subset, context, n_points=200):
    """Shrake-Rupley solvent-accessible surface area (A^2), summed per residue."""
    points = SPHERE_200 if n_points == 200 else _fibonacci_sphere(n_points)
    g, cell = grid(context)
    out = collections.defaultdict(float)
    for a in subset:
        ra = VDW.get(a.element, 1.70) + PROBE
        occluders = []
        for b in near((a.x, a.y, a.z), g, cell, ra + 3.2):
            if b is a:
                continue
            rb = VDW.get(b.element, 1.70) + PROBE
            if dist((a.x, a.y, a.z), b) < ra + rb:
                occluders.append((b.x, b.y, b.z, rb * rb))
        exposed = 0
        for px, py, pz in points:
            qx, qy, qz = a.x + ra * px, a.y + ra * py, a.z + ra * pz
            for bx, by, bz, rb2 in occluders:
                if (qx - bx) ** 2 + (qy - by) ** 2 + (qz - bz) ** 2 < rb2:
                    break
            else:
                exposed += 1
        out[(a.chain, a.resseq, a.resname)] += (
            4 * math.pi * ra * ra * exposed / len(points))
    return out


def enclosure(point, atoms, g, cell, max_dist=12.0):
    """Fraction of 100 rays from `point` that strike protein within `max_dist`.

    A concavity/buriedness proxy that does not depend on finding a closed cavity.
    Calibration on hemoglobin (this repo): flat convex surface ~0.25, the alpha-cleft site
    that voxelotor drugs ~0.45-0.56, the heme pocket with heme removed ~0.58.
    """
    candidates = [b for b in near(point, g, cell, max_dist + 2)
                  if dist(point, b) <= max_dist + 2]
    hits = 0
    for dx, dy, dz in SPHERE_100:
        for b in candidates:
            vx, vy, vz = b.x - point[0], b.y - point[1], b.z - point[2]
            t = vx * dx + vy * dy + vz * dz
            if t <= 0 or t > max_dist:
                continue
            r = VDW.get(b.element, 1.70)
            if (vx - t * dx) ** 2 + (vy - t * dy) ** 2 + (vz - t * dz) ** 2 <= r * r:
                hits += 1
                break
    return hits / 100.0


def probe_points(site_atoms, all_atoms, reach=7.0, spacing=0.7):
    """Grid points that fit a water molecule and lie within `reach` of the site."""
    g, cell = grid(all_atoms)
    c = centroid(site_atoms)
    n = int((reach + 4) / spacing)
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-n, n + 1):
                p = (c[0] + i * spacing, c[1] + j * spacing, c[2] + k * spacing)
                if min(dist(p, a) for a in site_atoms) > reach:
                    continue
                for b in near(p, g, cell, 4.2):
                    if dist(p, b) < VDW.get(b.element, 1.70) + PROBE:
                        break
                else:
                    pts.append(p)
    return pts, g, cell


def pocket_profile(site_atoms, all_atoms, reach=7.0, spacing=0.7, deep=0.70):
    """Quantify how pocket-like the neighbourhood of `site_atoms` is.

    Returns max/mean enclosure over water-accessible points near the site, the fraction
    that are 'deep', and the volume of the connected deep cluster nearest the site.
    """
    pts, g, cell = probe_points(site_atoms, all_atoms, reach=reach, spacing=spacing)
    if not pts:
        return None
    encs = [enclosure(p, all_atoms, g, cell) for p in pts]
    deep_pts = [p for p, e in zip(pts, encs) if e >= deep]

    volume = 0.0
    if deep_pts:
        c = centroid(site_atoms)
        key = lambda p: (round(p[0] / spacing), round(p[1] / spacing), round(p[2] / spacing))
        index = {key(p): p for p in deep_pts}
        seed = key(min(deep_pts, key=lambda p: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
                                               + (p[2] - c[2]) ** 2))
        seen, stack = {seed}, [seed]
        while stack:
            cc = stack.pop()
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nb = (cc[0] + d[0], cc[1] + d[1], cc[2] + d[2])
                if nb in index and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        volume = len(seen) * spacing ** 3

    return {
        "n_points": len(pts),
        "max_enclosure": max(encs),
        "mean_enclosure": sum(encs) / len(encs),
        "deep_fraction": len(deep_pts) / len(pts),
        "cavity_volume": volume,
    }
