"""
Rigid-body (TLS) analysis of anisotropic displacement parameters, with optional
attached rigid groups.

Model (Schomaker & Trueblood 1968, Acta Cryst. B24, 63).  A rigid body performing
small translations t and librations λ moves an atom at r (relative to the origin)
by u = t + λ × r = t − [r]× λ, so

    U = T + A L Aᵀ − A S − Sᵀ Aᵀ ,     A = [r]×  (A v = r × v),

with T = <t tᵀ>, L = <λ λᵀ>, S = <λ tᵀ>.  The trace of S cannot be determined
from U and is set to zero (S33 = −S11 − S22): 20 parameters.

Attached rigid group (Dunitz, Schomaker & Trueblood 1988, J. Phys. Chem. 92, 856;
Schomaker & Trueblood 1998, Acta Cryst. B54, 507): a group librating with mean-square
amplitude φ² about an axis with unit vector a through point p adds

    ΔU = φ² v vᵀ ,     v = a × (r − p)

for each of its atoms.  Correlations between the group torsion and the overall
libration are not modelled.  One extra parameter per group.

Fit.  Weighted linear least squares on the observed U of the selected atoms, in the
CIF frame (where the standard uncertainties apply).

Weights: unit weights (SHADE's default), or w = σ̄/σ (σ̄: mean s.u. of the fit;
components with σ = 0, fixed by site symmetry or missing, get σ̄).  The deviations of
real molecules from the rigid-body model are usually much larger than the s.u. of the
U (GoF ≫ 1), and statistical 1/σ² weights let a few precise atoms dominate.  Against
neutron H-atom ADPs (benchmark of 206 X-ray/neutron pairs, 1932 H) unit weights and
w = σ̄/σ performed equally well overall and better than 1/σ²; unit weights were best
for methyl H.  The GoF is computed from the s.u. whenever they are given.

Damping.  Small or highly symmetric molecules (e.g. a planar ion on an inversion
centre) determine some parameter combinations poorly; their least-squares values can
be huge and the U extrapolated to the H positions absurd.  The solution is therefore
damped (Tikhonov regularisation with scaled parameter columns; singular values s are
filtered by s²/(s² + (DAMP·s_max)²)).  With DAMP = 0.01 well-determined fits are
unchanged (filter factor > 0.99 for s > 0.1 s_max) and the benchmark gives the fewest
non-positive-definite H ADPs.

    R   = [ Σ w ΔU² / Σ w U_obs² ]^½        GoF = [ Σ (ΔU/σ)² / (n_obs − n_eff) ]^½

Predicted U are referred to any origin equally (the model is invariant to the choice
of origin); T and S are reported for the centroid of the fitted atoms.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .adp import cart_to_cif, cart_to_cif_matrix, orthogonalisation, six, sym

N_TLS = 20
DAMP = 0.01           # Tikhonov damping, relative to the largest singular value
POOR = 0.003          # singular values below POOR·s_max: poorly determined combination
TENSOR_NAMES = ('11', '22', '33', '12', '13', '23')


def cross_matrix(r):
    """[r]× : [r]× v = r × v."""
    x, y, z = r
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def unpack(p):
    """20 parameters -> T, L, S (3×3 each)."""
    T, L = sym(p[0:6]), sym(p[6:12])
    s11, s22 = p[12], p[13]
    S = np.array([[s11, p[14], p[15]],
                  [p[16], s22, p[17]],
                  [p[18], p[19], -s11 - s22]])
    return T, L, S


def u_tls(T, L, S, r):
    """Cartesian U of a point at r (relative to the origin of T, L, S)."""
    A = cross_matrix(r)
    AS = A @ S
    return T + A @ L @ A.T - AS - AS.T


def _basis_u(r):
    """6×20: column k = six(U) for parameter vector e_k (the model is linear)."""
    B = np.zeros((6, N_TLS))
    for k in range(N_TLS):
        e = np.zeros(N_TLS)
        e[k] = 1.0
        B[:, k] = six(u_tls(*unpack(e), r))
    return B


@dataclass
class Group:
    """Attached rigid group: libration about the axis through `point` along `axis`."""
    axis: np.ndarray
    point: np.ndarray
    atoms: List[str]
    axis_atoms: List[str]
    phi2: float = 0.0
    s_phi2: float = 0.0


@dataclass
class TLSResult:
    T: np.ndarray
    L: np.ndarray
    S: np.ndarray
    sT: np.ndarray
    sL: np.ndarray
    sS: np.ndarray
    origin: np.ndarray                  # Cartesian centroid of the fitted atoms (Å)
    groups: List[Group]
    R: float
    gof: float
    n_obs: int
    n_par: int
    rank: int
    weighting: str
    fitted: List[str]
    u_obs: Dict[str, np.ndarray]        # CIF frame, fitted atoms
    u_calc: Dict[str, np.ndarray]       # CIF frame, every atom (φ² < 0 taken as 0)
    u_calc_cart: Dict[str, np.ndarray]  # Cartesian 3×3, every atom
    labels: Dict[str, str] = field(default_factory=dict)    # name -> label for the report
    title: str = ''
    notes: List[str] = field(default_factory=list)


def _group_geometry(g, xyz):
    a1, a2 = xyz[g['axis_atom1']], xyz[g['axis_atom2']]
    if g.get('axis_atom3'):
        a3, a4, a5 = xyz[g['axis_atom3']], xyz[g['axis_atom4']], xyz[g['axis_atom5']]
        axis, point = np.cross(a2 - a1, a4 - a3), a5
        names = [g[k] for k in ('axis_atom1', 'axis_atom2', 'axis_atom3', 'axis_atom4', 'axis_atom5')]
    else:
        axis, point = a2 - a1, a2
        names = [g['axis_atom1'], g['axis_atom2']]
    n = np.linalg.norm(axis)
    if n < 1e-8:
        raise ValueError('attached rigid group: degenerate axis (%s)' % ' '.join(names))
    return Group(axis=axis / n, point=point, axis_atoms=names,
                 atoms=[s for s in g['affected'] if s in xyz])


def fit(atoms: Sequence[dict], cell, groups: Sequence[dict] = (), unit_weights=False,
        title='') -> TLSResult:
    """
    atoms   dicts with name, frac (3), and for fitted atoms u (CIF U, six components),
            su (six s.u., may be zeros) and fit=True.  U is predicted for every atom.
    cell    a b c α β γ
    groups  attached rigid groups: dicts with axis_atom1, axis_atom2 (axis through
            axis_atom2), optional axis_atom3..5 (axis = (a2−a1)×(a4−a3) through a5),
            and affected (atom names).
    """
    O, N = orthogonalisation(cell)
    M = cart_to_cif_matrix(N)
    names = [a['name'] for a in atoms]
    labels = {a['name']: a.get('label', a['name']) for a in atoms}
    xyz = {a['name']: O @ np.asarray(a['frac'], float) for a in atoms}
    fitted = [a for a in atoms if a.get('fit')]
    if len(fitted) < 4:
        raise ValueError('TLS fit needs at least 4 anisotropic atoms')
    origin = np.mean([xyz[a['name']] for a in fitted], axis=0)
    rel = {nm: xyz[nm] - origin for nm in names}
    grp = [_group_geometry(g, rel) for g in groups]
    n_par = N_TLS + len(grp)

    def design(nm):
        """6×n_par design block (Cartesian U components)."""
        D = np.zeros((6, n_par))
        D[:, :N_TLS] = _basis_u(rel[nm])
        for m, g in enumerate(grp):
            if nm in g.atoms:
                v = np.cross(g.axis, rel[nm] - g.point)
                D[:, N_TLS + m] = six(np.outer(v, v))
        return D

    A = np.vstack([M @ design(a['name']) for a in fitted])          # CIF frame
    y = np.concatenate([np.asarray(a['u'], float) for a in fitted])
    sig = np.concatenate([np.asarray(a.get('su', [0.0] * 6), float) for a in fitted])
    pos = sig[sig > 0]
    sig_gof = np.where(sig > 0, sig, pos.mean()) if pos.size else None
    if unit_weights or sig_gof is None:
        w, weighting = np.ones_like(y), 'unit weights'
    else:
        w, weighting = pos.mean() / sig_gof, 'weights 1/s.u.'

    # Damped least squares on scaled columns (see the module docstring).
    sw = np.sqrt(w)
    Aw, yw = A * sw[:, None], y * sw
    scale = np.linalg.norm(Aw, axis=0)
    scale[scale == 0] = 1.0
    U_, s_, Vt = np.linalg.svd(Aw / scale, full_matrices=False)
    rank = int(np.sum(s_ > POOR * s_[0]))
    inv_s = s_ / (s_ ** 2 + (DAMP * s_[0]) ** 2)
    p = (Vt.T @ (inv_s * (U_.T @ yw))) / scale
    resid = y - A @ p
    n_obs = y.size
    dof = max(n_obs - rank, 1)
    Vs = Vt.T * inv_s / scale[:, None]                 # cov = Vs Vsᵀ · σ²
    sp = np.sqrt(np.sum(Vs ** 2, axis=1) * (np.sum(w * resid ** 2) / dof))

    R = float(np.sqrt(np.sum(w * resid ** 2) / np.sum(w * y ** 2)))
    gof = float(np.sqrt(np.sum((resid / sig_gof) ** 2) / dof)) if sig_gof is not None else 0.0

    T, L, S = unpack(p[:N_TLS])
    sT, sL, sS = unpack(sp[:N_TLS])
    sS = np.abs(sS)
    sS[2, 2] = np.hypot(sp[12], sp[13])
    notes = []
    if rank < n_par:
        notes.append('%d of the %d parameter combinations are poorly determined by the data '
                     '(few independent atoms); they are damped, and the predicted U are less '
                     'reliable' % (n_par - rank, n_par))
    for m, g in enumerate(grp):
        g.phi2, g.s_phi2 = float(p[N_TLS + m]), float(sp[N_TLS + m])
        if g.phi2 < 0:
            notes.append('attached group %d (axis %s): φ² = %.4f rad² < 0, set to 0 in the '
                         'predicted U' % (m + 1, '-'.join(labels[x] for x in g.axis_atoms[:2]), g.phi2))

    u_calc_cart, u_calc = {}, {}
    for nm in names:
        U = u_tls(T, L, S, rel[nm])
        for g in grp:
            if nm in g.atoms and g.phi2 > 0:
                v = np.cross(g.axis, rel[nm] - g.point)
                U = U + g.phi2 * np.outer(v, v)
        u_calc_cart[nm] = U
        u_calc[nm] = cart_to_cif(U, N)

    return TLSResult(T=T, L=L, S=S, sT=sT, sL=sL, sS=sS, origin=origin, groups=grp,
                     R=R, gof=gof, n_obs=n_obs, n_par=n_par, rank=rank, weighting=weighting,
                     fitted=[a['name'] for a in fitted],
                     u_obs={a['name']: np.asarray(a['u'], float) for a in fitted},
                     u_calc=u_calc, u_calc_cart=u_calc_cart, labels=labels, title=title, notes=notes)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _tensor_lines(name, M, sM, unit, scale=1.0, fmt='%9.5f'):
    rows = []
    for i in range(3):
        cells = ['%s(%s)' % (fmt % (M[i, j] * scale), _su(sM[i, j] * scale)) for j in range(3)]
        rows.append('    ' + '  '.join(c.rjust(16) for c in cells))
    return ['  %s (%s)' % (name, unit)] + rows


def _su(x):
    """s.u. in units of the last printed digit (5 decimals)."""
    return '%d' % round(abs(x) * 1e5) if x == x else '?'


def report(res: TLSResult) -> str:
    deg2 = (180.0 / np.pi) ** 2

    def lab(nm):
        return res.labels.get(nm, nm)

    out = []
    if res.title:
        out.append(res.title)
    out.append('  Atoms in fit: %d   observations: %d   parameters: %d   (%s)'
               % (len(res.fitted), res.n_obs, res.n_par, res.weighting))
    out.append('  R = %.4f' % res.R + ('   GoF = %.3f' % res.gof if res.gof else ''))
    out.append('  Origin (centroid of fitted atoms, Cartesian Å): %8.4f %8.4f %8.4f' % tuple(res.origin))
    out.append('')
    out += _tensor_lines('T', res.T, res.sT, 'Å²')
    out += _tensor_lines('L', res.L, res.sL, 'deg²', scale=deg2, fmt='%9.3f')
    out += _tensor_lines('S', res.S, res.sS, 'deg·Å', scale=180.0 / np.pi, fmt='%9.5f')
    out.append('  (s.u. in parentheses, in units of the last printed digit of a 5-decimal value)')
    ev, vec = np.linalg.eigh(res.L)
    out.append('')
    out.append('  Principal librations:  rms amplitude (deg) and axis (Cartesian)')
    for k in np.argsort(ev)[::-1]:
        out.append('    %7.2f    %8.4f %8.4f %8.4f'
                   % (np.degrees(np.sqrt(max(ev[k], 0.0))), *vec[:, k]))
    if res.groups:
        out.append('')
        out.append('  Attached rigid groups:  φ² (rad²), rms amplitude (deg)')
        for m, g in enumerate(res.groups):
            out.append('    %d  axis %-14s φ² = %8.4f(%d)  %6.2f deg   atoms: %s'
                       % (m + 1, '-'.join(lab(x) for x in g.axis_atoms[:2]), g.phi2,
                          round(g.s_phi2 * 1e4), np.degrees(np.sqrt(max(g.phi2, 0.0))),
                          ' '.join(lab(x) for x in g.atoms)))
    for n in res.notes:
        out.append('  Note: ' + n)
    out.append('')
    out.append('  Observed and TLS-predicted U (CIF frame, Å²)')
    out.append('    %-10s %-4s' % ('atom', '') + ''.join('%9s' % ('U' + t) for t in TENSOR_NAMES))
    for nm in res.fitted:
        uo, uc = res.u_obs[nm], res.u_calc[nm]
        out.append('    %-10s %-4s' % (lab(nm), 'obs') + ''.join('%9.5f' % v for v in uo))
        out.append('    %-10s %-4s' % ('', 'calc') + ''.join('%9.5f' % v for v in uc))
    out.append('')
    out.append('  References: Schomaker & Trueblood (1968) Acta Cryst. B24, 63;')
    out.append('              Dunitz, Schomaker & Trueblood (1988) J. Phys. Chem. 92, 856.')
    return '\n'.join(out) + '\n'
