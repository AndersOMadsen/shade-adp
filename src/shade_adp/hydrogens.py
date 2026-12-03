"""
H-atom classification and local frames (as in the original SHADE server).

For each H atom: the bound atom (nearest non-H atom, any symmetry image), the atoms bonded
to it (covalent radii), the H type, and the plane-defining atom of the local frame
(bond direction, out-of-plane, in-plane).
"""

import builtins
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .molecules import bond_cutoff, element, is_h, parse_symop, unique_ops


@dataclass
class HEnvironment:
    h: str                      # internal name of the H atom
    bound: str                  # internal name of the bound atom
    bound_frac: np.ndarray      # fractional position of the bound atom (image actually bonded)
    bound_op: int               # index into ops of the image (0 = identity)
    neighbours: List[str]       # names of atoms bonded to the bound atom (incl. H itself)
    htype: str                  # e.g. 'CH1a'
    plane_label: str            # plane-defining atom, or '(pseudo)'
    plane_frac: np.ndarray
    note: str = ''              # set when a fallback frame was needed


class Images:
    """All atoms under all symmetry operators (identity first), before lattice translation."""

    def __init__(self, names, frac, O, symop_strings):
        self.ops = unique_ops([parse_symop(s) for s in symop_strings])
        self.M = O
        self.names = list(names)
        frac = np.asarray(frac, float)
        self.items = []                                   # (name, frac, op index)
        for k, (R, t) in enumerate(self.ops):
            for nm, f in zip(self.names, frac):
                self.items.append((nm, R @ f + t, k))
        self.frac = {nm: f for nm, f in zip(self.names, frac)}
        self.order = {nm: i for i, nm in enumerate(self.names)}

    def near(self, target, cutoff_of):
        """Images within cutoff_of(name) Å of fractional point target:
        (name, frac, distance, is_identity, op).  Coinciding positions reported once."""
        found = []
        shifts = [np.array((i, j, k)) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
        for (nm, f, op) in self.items:
            base = f + np.round(target - f)
            cut = cutoff_of(nm)
            for s in shifts:
                g = base + s
                d = float(np.linalg.norm(self.M @ (g - target)))
                if d < cut and not builtins.any(np.linalg.norm(self.M @ (g - h)) < 0.05
                                                for (_, h, _, _, _) in found):
                    ident = op == 0 and not s.any() and np.allclose(base, f)
                    found.append((nm, g, d, ident, op))
        return found


def _environment(H, images: Images):
    Hf = images.frac[H]
    cand = [c for c in images.near(Hf, lambda nm: 3.0) if not is_h(c[0])]
    if not cand:
        return None
    best = builtins.min(cand, key=lambda c: (round(c[2], 4), not c[3]))
    bound, bfrac, bop = best[0], best[1], best[4]
    bel = element(bound)
    near = [c for c in images.near(bfrac, lambda nm: bond_cutoff(bel, element(nm))) if c[2] > 1e-3]
    near.sort(key=lambda c: (images.order[c[0]], not c[3], c[2]))
    neighbours = [(c[0], c[1]) for c in near]
    if not builtins.any(nm == H and np.allclose(f, Hf, atol=1e-3) for (nm, f) in neighbours):
        neighbours.insert(0, (H, Hf))
    return bound, bfrac, bop, neighbours


def _perpendicular_point(Hfrac, bfrac, M):
    b = M @ (Hfrac - bfrac)
    axis = np.eye(3)[int(np.argmin(np.abs(b)))]
    p = np.cross(b, axis)
    p = p / np.linalg.norm(p)
    return np.linalg.solve(M, M @ Hfrac + p)


def h_environment(H, images: Images) -> Optional[HEnvironment]:
    """Classify H and choose its plane-defining atom (SHADE2 rules):
    numH=1 -> first other neighbour; numH=2 -> the other H; numH=3 -> the heavy neighbour.
    Fallbacks (note != ''): XH3 without heavy neighbour -> tetrahedral pseudo-atom;
    XH4 -> another H; lone X-H -> arbitrary perpendicular frame."""
    env = _environment(H, images)
    if env is None:
        return None
    bound, bfrac, bop, neighbours = env
    numH = builtins.sum(1 for (nm, _) in neighbours if is_h(nm))
    bel = element(bound)
    arom = 'a' if (bel == 'C' and len(neighbours) - 1 == 2) else ''
    htype = '%sH%s%s' % (bel, numH, arom)

    Hfrac = images.frac[H]
    cands = [(nm, f) for (nm, f) in neighbours if not (nm == H and np.allclose(f, Hfrac, atol=1e-4))]
    pd, note = None, ''
    if numH == 1 and cands:
        pd = cands[0]
    elif numH == 2:
        for c in cands:
            if is_h(c[0]):
                pd = c
    elif numH == 3:
        for c in cands:
            if not is_h(c[0]):
                pd = c
        if pd is None:
            hsum = builtins.sum((f - bfrac for (nm, f) in neighbours if is_h(nm)), np.zeros(3))
            pd = ('(pseudo)', bfrac - hsum)
            note = 'no heavy neighbour of the bound atom: tetrahedral pseudo-atom'
    if pd is None:
        others = [c for c in cands if is_h(c[0])]
        if others:
            pd = others[-1]
            note = '%i H atoms on the bound atom: plane defined by another H' % numH
        else:
            pd = ('(pseudo)', _perpendicular_point(Hfrac, bfrac, images.M))
            note = 'bound atom has no other neighbours: arbitrary perpendicular frame'
    return HEnvironment(h=H, bound=bound, bound_frac=np.asarray(bfrac, float), bound_op=bop,
                        neighbours=[nm for (nm, _) in neighbours], htype=htype,
                        plane_label=pd[0], plane_frac=np.asarray(pd[1], float), note=note)


def local_frame(Hfrac, env: HEnvironment, M) -> np.ndarray:
    """Rows: unit vectors along the bond, out of the plane, in the plane."""
    a0, a1, a2 = M @ Hfrac, M @ env.bound_frac, M @ env.plane_frac
    v1 = a0 - a1
    v2 = a0 - a2
    v3 = np.cross(v1, v2)
    v4 = np.cross(v1, v3)
    return np.array([v1 / np.linalg.norm(v1), v3 / np.linalg.norm(v3), v4 / np.linalg.norm(v4)])
