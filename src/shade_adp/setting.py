"""
Space-group settings: identify the space group of a CIF from its symmetry operators and
find the transformation to the reference setting of sgtable.STANDARD.

A setting change is a new basis (a', b', c') = (a, b, c) P and an origin shift p (old
fractional coordinates); coordinates and operators transform as

    x' = P^-1 (x - p),     W' = P^-1 W P,     w' = P^-1 (w + (W - I) p).

P = B P', with B a reduced primitive basis of the CIF lattice (the identity if the CIF cell
is primitive) and P' an integer matrix with entries -1, 0, 1 whose determinant is the number
of lattice points in the reference cell (1 P, 2 A/B/C/I, 3 R on hexagonal axes, 4 F); the
cell metric prunes the candidates before the operators are compared.  Triclinic cells are
kept as they are (only the origin may move).  Every result is checked by regenerating the
crystal.
"""

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .errors import ShadeError

DEN = 24            # translations are kept as integers in units of 1/24


# ---------------------------------------------------------------- exact operators

def op_from_string(s: str):
    """'-x+1/2,y,-z' -> ((R as 9 ints), (t as 3 ints in 1/24, mod 24))."""
    R = [[0] * 3 for _ in range(3)]
    t = [Fraction(0)] * 3
    comps = s.replace(' ', '').replace("'", '').replace('"', '').lower().split(',')
    if len(comps) != 3:
        raise ShadeError('Cannot read the symmetry operator %r.' % s)
    for i, comp in enumerate(comps):
        if comp and comp[0] not in '+-':
            comp = '+' + comp
        k = 0
        while k < len(comp):
            sign = -1 if comp[k] == '-' else 1
            k += 1
            j = k
            while j < len(comp) and comp[j] not in '+-':
                j += 1
            term = comp[k:j]
            k = j
            if term in ('x', 'y', 'z'):
                R[i]['xyz'.index(term)] += sign
            elif term.endswith(('x', 'y', 'z')) and term[:-1].replace('.', '').isdigit():
                R[i]['xyz'.index(term[-1])] += sign * int(float(term[:-1]))
            else:
                try:
                    t[i] += sign * Fraction(term).limit_denominator(DEN)
                except (ValueError, ZeroDivisionError):
                    raise ShadeError('Cannot read the symmetry operator %r.' % s)
    tt = []
    for v in t:
        f = v * DEN
        if f.denominator != 1:
            raise ShadeError('Symmetry operator %r: translation not a multiple of 1/%d.' % (s, DEN))
        tt.append(int(f) % DEN)
    return tuple(x for row in R for x in row), tuple(tt)


def op_to_string(op) -> str:
    R, t = op
    out = []
    for i in range(3):
        s = ''
        for j, v in enumerate('xyz'):
            c = R[3 * i + j]
            if c:
                s += ('-' if c < 0 else '+') + ('' if abs(c) == 1 else str(abs(c))) + v
        if t[i]:
            f = Fraction(t[i], DEN)
            s += '+%s' % f
        out.append(s.lstrip('+'))
    return ','.join(out)


def _mul(a, b):
    Ra, ta = np.array(a[0]).reshape(3, 3), np.array(a[1])
    Rb, tb = np.array(b[0]).reshape(3, 3), np.array(b[1])
    return tuple(int(x) for x in (Ra @ Rb).ravel()), tuple(int(x) % DEN for x in Ra @ tb + ta)


def closure(gens) -> set:
    ident = ((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0))
    group = {ident}
    frontier = [ident]
    gens = list(gens)
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                p = _mul(g, h)
                if p not in group:
                    group.add(p)
                    new.append(p)
        frontier = new
        if len(group) > 192 * 8:
            raise ShadeError('The symmetry operators do not form a space group.')
    return group


def standard_ops(number: int) -> set:
    from .sgtable import STANDARD
    return closure(op_from_string(g) for g in STANDARD[number][1])


# ---------------------------------------------------------------- crystal systems

def crystal_system(number: int) -> str:
    for hi, name in ((2, 'triclinic'), (15, 'monoclinic'), (74, 'orthorhombic'), (142, 'tetragonal'),
                     (194, 'hexagonal'), (230, 'cubic')):
        if number <= hi:
            return name
    raise ValueError(number)


def cell_parameters(G) -> Tuple[float, ...]:
    a, b, c = (math.sqrt(G[i, i]) for i in range(3))
    ang = lambda i, j, li, lj: math.degrees(math.acos(max(-1.0, min(1.0, G[i, j] / (li * lj)))))
    return a, b, c, ang(1, 2, b, c), ang(0, 2, a, c), ang(0, 1, a, b)


def _metric_ok(G, system, tol=0.01):
    a2, b2, c2 = G[0, 0], G[1, 1], G[2, 2]
    la, lb, lc = math.sqrt(a2), math.sqrt(b2), math.sqrt(c2)
    cos = lambda i, j, li, lj: G[i, j] / (li * lj)
    ca, cb, cg = cos(1, 2, lb, lc), cos(0, 2, la, lc), cos(0, 1, la, lb)
    if system == 'triclinic':
        return True
    if system == 'monoclinic':
        return abs(ca) < tol and abs(cg) < tol
    if abs(ca) > tol or abs(cb) > tol:
        return False
    if system == 'hexagonal':
        return abs(la - lb) < tol * la and abs(cg + 0.5) < tol
    if abs(cg) > tol:
        return False
    if system == 'orthorhombic':
        return True
    if system == 'tetragonal':
        return abs(la - lb) < tol * la
    return abs(la - lb) < tol * la and abs(la - lc) < tol * la


_P_CACHE = {}


def _candidate_P(det):
    if det not in _P_CACHE:
        out = []
        for e in itertools.product((-1, 0, 1), repeat=9):
            P = np.array(e, float).reshape(3, 3)
            if round(np.linalg.det(P)) == det:
                out.append(P)
        _P_CACHE[det] = np.array(out)
    return _P_CACHE[det]


# ---------------------------------------------------------------- transformation search

@dataclass
class Setting:
    number: int
    symbol: str                 # Hermann-Mauguin symbol of the reference setting
    P: np.ndarray               # new basis vectors as columns, in the old basis
    p: np.ndarray               # origin shift, old fractional coordinates
    cell: Tuple[float, ...]     # cell in the reference setting
    identity: bool              # True if the CIF is already in the reference setting

    def transform(self, frac):
        """Old fractional coordinates -> reference setting."""
        return (np.linalg.inv(self.P) @ (np.asarray(frac, float) - self.p).T).T


def _ops_arrays(ops):
    Rs = np.array([np.array(R, float).reshape(3, 3) for R, _ in ops])
    ts = np.array([np.array(t, float) / DEN for _, t in ops])
    return Rs, ts


def _rot_key(R):
    return tuple(int(round(x)) for x in R.ravel())


def find_setting(symops: Sequence[str], cell: Sequence[float], number_hint: Optional[int] = None) -> Setting:
    """The space group and the transformation of the CIF setting to the reference setting."""
    from .adp import orthogonalisation
    from .sgtable import STANDARD
    if not symops:
        raise ShadeError('The CIF has no symmetry operators (_space_group_symop_operation_xyz).')
    cif_group = closure(op_from_string(s) for s in symops)
    cif_rots = {R for R, _ in cif_group}
    O, _ = orthogonalisation(cell)
    G = O.T @ O
    numbers = [number_hint] if number_hint else []
    numbers += [n for n in range(1, 231) if n != number_hint]
    Rs, ts = _ops_arrays(sorted(cif_group))
    B = _primitive_basis(cif_group, G)
    for n in numbers:
        std = standard_ops(n)
        std_rots = {R for R, _ in std}
        if len(std_rots) != len(cif_rots):
            continue
        res = _match_group(n, STANDARD[n][0], Rs, ts, std, std_rots, G, B)
        if res is not None:
            return res
    raise ShadeError('The space group of the CIF could not be identified from its %d symmetry '
                     'operators.' % len(cif_group))


def _lattice_basis(gens, G):
    """Reduced basis (columns) of the lattice generated by the vectors gens (old fractional
    coordinates): the shortest independent vectors among small integer combinations."""
    vecs = {}
    for coef in itertools.product((-1, 0, 1), repeat=len(gens)):
        v = sum(c * g for c, g in zip(coef, gens))
        if np.abs(v).sum() > 1e-9:
            vecs[tuple(np.round(v, 6))] = v
    vs = sorted(vecs.values(), key=lambda v: (round(float(v @ G @ v), 6), tuple(-v)))
    basis = []
    for v in vs:                            # successive minima: shortest independent vectors
        if np.linalg.matrix_rank(np.array(basis + [v]), tol=1e-6) == len(basis) + 1:
            basis.append(v)
            if len(basis) == 3:
                break
    Bm = np.array(basis).T
    if np.linalg.det(Bm) < 0:
        Bm[:, 0] = -Bm[:, 0]
    return Bm


def _primitive_basis(group, G):
    """Basis of the CIF lattice (columns, old coordinates): the identity for a primitive
    CIF cell, else a reduced primitive basis including the centring translations."""
    ident = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    cent = [np.array(t, float) / DEN for R, t in group if R == ident and any(t)]
    if not cent:
        return np.eye(3)
    Bm = _lattice_basis([np.eye(3)[i] for i in range(3)] + cent, G)
    if abs(np.linalg.det(Bm) - 1.0 / (len(cent) + 1)) > 1e-6:
        raise ShadeError('The centring translations of the CIF do not form a lattice.')
    return Bm


def _match_group(n, symbol, Rs, ts, std, std_rots, G, B):
    system = crystal_system(n)
    ident = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    mult = sum(1 for R, _ in std if R == ident)        # lattice points per reference cell
    mult_cif = round(1.0 / np.linalg.det(B))           # lattice points per CIF cell
    if system == 'triclinic':
        Ps = np.array([B])                             # keep the (primitive) CIF cell
    else:
        fam = []
        if mult % mult_cif == 0:                       # integer combinations of the CIF axes
            fam.append(_candidate_P(mult // mult_cif))
        if mult_cif > 1:                               # from a primitive basis of the CIF lattice
            fam.append(np.einsum('ij,kjl->kil', B, _candidate_P(mult)))
        Ps = np.concatenate(fam)
    best = None
    Gs = np.einsum('kji,jl,klm->kim', Ps, G, Ps)       # P^T G P
    for P, Gn in zip(Ps, Gs):
        if not _metric_ok(Gn, system):
            continue
        Pinv = np.linalg.inv(P)
        Wn = np.einsum('ij,kjl,lm->kim', Pinv, Rs, P)
        if not np.allclose(Wn, np.round(Wn), atol=1e-6):
            continue
        if {_rot_key(W) for W in Wn} != std_rots:
            continue
        p = _origin_shift(P, Pinv, Rs, ts, Wn, std)
        if p is None:
            continue
        cellp = cell_parameters(Gn)
        score = _score(P, p, cellp, system)
        if best is None or score < best[0]:
            best = (score, P, p, cellp)
    if best is None:
        return None
    _, P, p, cellp = best
    identity = np.allclose(P, np.eye(3)) and np.allclose(p, 0)
    return Setting(number=n, symbol=symbol, P=P, p=p, cell=cellp, identity=identity)


def _score(P, p, cellp, system):
    a, b, c, al, be, ga = cellp
    s = a + b + c
    if system == 'monoclinic':
        s += 0.01 * abs(be - 105.0)         # conventional: beta >= 90, not far from it
        if be < 90 - 1e-6:
            s += 1000
    return (round(s, 3), float(np.abs(p).sum()), float(np.abs(P - np.eye(3)).sum()))


_GRID = np.array(list(itertools.product(range(DEN), repeat=3)), float) / DEN    # (N, 3)


def _code(rot_index, t_int):
    t = np.mod(t_int, DEN).astype(np.int64)
    return rot_index * DEN ** 3 + t[..., 0] * DEN * DEN + t[..., 1] * DEN + t[..., 2]


def _origin_shift(P, Pinv, Rs, ts, Wn, std):
    """Origin shift p (old coordinates, grid of 1/24) that makes the transformed CIF group
    equal to the reference group, or None."""
    rot_index = {}
    for R, _ in std:
        rot_index.setdefault(R, len(rot_index))
    std_codes = np.array([_code(rot_index[R], np.array(t)) for R, t in std], np.int64)
    I = np.eye(3)
    alive = np.ones(len(_GRID), bool)
    wp_all = []
    for k in range(len(Rs)):
        # w' = P^-1 (w + (W - I) p) for every candidate p
        wp = (Pinv @ (ts[k][:, None] + (Rs[k] - I) @ _GRID.T)).T * DEN
        wp_int = np.round(wp)
        ok = np.all(np.abs(wp - wp_int) < 1e-6, axis=1)
        codes = _code(rot_index[_rot_key(Wn[k])], wp_int.astype(np.int64))
        alive &= ok & np.isin(codes, std_codes)
        wp_all.append(wp_int)
        if not alive.any():
            return None
    # the old lattice translations in the new basis (centring for det(P) > 1)
    lat = [tuple(int(round(x)) % DEN for x in Pinv[:, i] * DEN) for i in range(3)]
    if not all(abs(Pinv[:, i] * DEN - np.round(Pinv[:, i] * DEN)).max() < 1e-6 for i in range(3)):
        return None
    ident = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    order = sorted(np.nonzero(alive)[0], key=lambda j: np.abs(_GRID[j] - np.round(_GRID[j])).sum())
    for j in order:
        gens = [(_rot_key(Wn[k]), tuple(int(x) % DEN for x in wp_all[k][j])) for k in range(len(Rs))]
        gens += [(ident, t) for t in lat]
        if closure(gens) == std:
            g = _GRID[j]
            return g - np.round(g)          # in (-0.5, 0.5]
    return None


def full_cell(frac, ops_frac):
    """All images of the atoms under the operators, mod 1 (rows), with atom index."""
    pts, idx = [], []
    for i, f in enumerate(np.asarray(frac, float)):
        for R, t in ops_frac:
            pts.append((R @ f + t) % 1.0)
            idx.append(i)
    return np.array(pts), np.array(idx)


def check_setting(setting: Setting, symops: Sequence[str], frac, O_old, tol=1e-3):
    """Regenerate the crystal from the reference setting and compare with the CIF's crystal
    (Cartesian distances, modulo the lattice generated by both cells): raises ShadeError if
    they differ."""
    old_ops = [(np.array(R, float).reshape(3, 3), np.array(t, float) / DEN)
               for R, t in closure(op_from_string(s) for s in symops)]
    new_ops = [(np.array(R, float).reshape(3, 3), np.array(t, float) / DEN)
               for R, t in standard_ops(setting.number)]
    a, _ = full_cell(frac, old_ops)
    b, _ = full_cell(setting.transform(frac), new_ops)
    b_old = (setting.P @ b.T).T + setting.p           # back to old fractional coordinates
    G = O_old.T @ O_old
    U = _lattice_basis([np.eye(3)[i] for i in range(3)] + [setting.P[:, i] for i in range(3)], G)
    Uinv = np.linalg.inv(U)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)

    def missing(xs, ys):
        for x in xs:
            d = (Uinv @ (ys - x).T).T              # in the union-lattice basis
            d -= np.round(d)
            dd = (d[:, None, :] + shifts[None, :, :]) @ U.T @ O_old.T
            if np.min(np.linalg.norm(dd, axis=2)) > tol:
                return True
        return False

    if missing(b_old, a) or missing(a, b_old):
        raise ShadeError('Internal check failed: the structure in the setting of space group '
                         '%d does not reproduce the CIF crystal.' % setting.number)
