"""
Internal H-atom MSDs from a neutron structure (SHADE3 with experimental input,
Madsen & Hoser 2014).

    import shade_adp.extract as ex
    res = ex.extract('neutron.cif', target='xray.cif')
    open('xray_internal.cif', 'w').write(res.cif)       # per-atom MSDs for shade_adp.run
    json.dump(res.library, open('msds.json', 'w'))       # type averages for library=...

A TLS model (one per molecule, as in SHADE) is fitted to the neutron ADPs of the non-H
atoms.  For each H atom the internal part is what the rigid body (or, for molecules too
small for TLS, the riding model) does not explain,

    U_int = U_obs(H) - U_ext(H),

and its mean-square displacements along SHADE's local frame (bond, out-of-plane,
in-plane) are the internal MSDs.  They are transferable: to the same compound measured
with X-rays (matched atom by atom, any cell setting and origin), or, as averages per
H type, to related compounds as a library.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ._version import __version__
from .adp import cif_to_cart, orthogonalisation
from .api import run as shade_run
from .cifio import LEGACY_MSD_TAGS, MSD_TAGS, read_cif, structure_from_block
from .cifparse import Editor, format_value
from .crystal import MATCH_TOL, _rotation, match_atoms
from .errors import ShadeError
from .hydrogens import Images, h_environment, local_frame
from .molecules import parse_symop, unique_ops

MSD_FLOOR = 1e-4        # Å²: negative or zero extracted MSDs are raised to this
DT_WARN = 30.0          # K: warn when neutron and X-ray temperatures differ by more


@dataclass
class ExtractedH:
    label: str              # H label in the neutron CIF
    htype: str
    bound: str
    model: str              # external part from 'TLS' or 'riding'
    body: Optional[int]
    msds: List[float]       # bond, out-of-plane, in-plane (Å²), as extracted (may be < 0)
    off_diagonal: float     # largest |off-diagonal| of U_int in the local frame (Å²)
    u_int_cart: np.ndarray = None   # U_int, Cartesian frame of the neutron CIF (Å²)
    target: Optional[str] = None    # matched H label in the target CIF
    target_msds: Optional[List[float]] = None   # U_int projected on the target's local frame


@dataclass
class ExtractResult:
    h_atoms: List[ExtractedH]
    library: Dict               # {'msds': {type: [b, o, i]}, 'counts': {...}, 'source': ...}
    report: str
    cif: Optional[str] = None   # target CIF with _shade_internal_msd_* loop (if target given)
    warnings: List[str] = field(default_factory=list)
    temperature: Optional[float] = None


class _Cell:
    """The neutron structure expanded to the full unit cell, in the form match_atoms needs."""

    def __init__(self, st):
        O, _ = orthogonalisation(st.cell)
        self.lattice = O.T                    # rows: a, b, c in Cartesian
        ops = unique_ops([parse_symop(s) for s in st.symops] or [parse_symop('x,y,z')])
        Oinv = np.linalg.inv(O)
        frac, self.elements, self.source, self.rot = [], [], [], []
        for i in range(st.n):
            for R, t in ops:
                f = (R @ st.frac[i] + t) % 1.0
                if any(_cell_distance(O, f, g) < 0.05 for g, src in zip(frac, self.source) if src == i):
                    continue
                frac.append(f)
                self.elements.append(st.elements[i])
                self.source.append(i)
                self.rot.append(O @ R @ Oinv)     # Cartesian rotation of this image
        self.cart = np.array([O @ f for f in frac])

    @property
    def n(self):
        return len(self.elements)


def _cell_distance(O, f, g):
    d = f - g
    d -= np.round(d)
    return float(np.linalg.norm(O @ d))


def _msd_loop_text(rows):
    lines = ['', 'loop_'] + list(MSD_TAGS)
    width = max(len(lab) for lab, _ in rows)
    for lab, m in rows:
        lines.append('%-*s %.5f %.5f %.5f' % (width, format_value(lab), m[0], m[1], m[2]))
    return '\n'.join(lines) + '\n'


def extract(neutron, target=None, block: Optional[str] = None, target_block: Optional[str] = None,
            rigid_bodies: Optional[str] = None, unit_weights: Optional[bool] = None) -> ExtractResult:
    """
    neutron       path or text of the neutron CIF (anisotropic ADPs for H and non-H atoms)
    target        optional path or text of the CIF to receive the MSDs (same compound and
                  phase, e.g. the X-ray structure); its H atoms are matched by position
    block, target_block   data blocks (default: the first with atoms)
    rigid_bodies, unit_weights   TLS options for the neutron fit, as in shade_adp.run
    """
    warns: List[str] = []
    doc_n, blk_n = read_cif(neutron, block)
    st_n = structure_from_block(doc_n[blk_n], blk_n, [])
    if st_n.has_internal_tensors or st_n.user_msds:
        raise ShadeError('The neutron CIF already contains internal ADPs or MSDs; give the CIF '
                         'with the observed ADPs only.')
    no_aniso = [st_n.labels[i] for i in range(st_n.n) if st_n.is_h(i) and st_n.u6[i] is None]
    if len(no_aniso) == sum(st_n.is_h(i) for i in range(st_n.n)):
        raise ShadeError('No H atom of the neutron CIF has anisotropic ADPs; there is nothing to '
                         'extract.')
    if no_aniso:
        warns.append('H atoms without anisotropic ADPs in the neutron CIF are skipped: %s.'
                     % ', '.join(no_aniso))

    res = shade_run(neutron, block=blk_n, rigid_bodies=rigid_bodies, unit_weights=unit_weights)
    for w in res.warnings:
        if w.startswith('Rigid body'):
            warns.append('Neutron TLS fit: ' + w)
    _, N = orthogonalisation(st_n.cell)
    idx = st_n.index_of_label()
    h_out: List[ExtractedH] = []
    for h in res.h_atoms:
        i = idx[h.label]
        if st_n.u6[i] is None:
            continue
        Uint = cif_to_cart(st_n.u6[i] - np.asarray(h.u_external), N)
        F = np.asarray(h.frame)
        M = F @ Uint @ F.T
        off = float(np.max(np.abs(M - np.diag(np.diag(M)))))
        h_out.append(ExtractedH(label=h.label, htype=h.htype, bound=h.bound, model=h.model,
                                body=h.body, msds=[float(v) for v in np.diag(M)], off_diagonal=off,
                                u_int_cart=Uint))

    # library: averages per H type
    by_type: Dict[str, List[List[float]]] = {}
    for h in h_out:
        by_type.setdefault(h.htype, []).append(h.msds)
    lib_msds, counts, low = {}, {}, []
    for t in sorted(by_type):
        mean = np.mean(by_type[t], axis=0)
        if np.any(mean <= 0):
            low.append(t)
        lib_msds[t] = [round(float(max(v, MSD_FLOOR)), 6) for v in mean]
        counts[t] = len(by_type[t])
    if low:
        warns.append('Mean internal MSDs <= 0 for the H types %s (set to %g Å² in the library): the '
                     'TLS model explains (more than) all the H motion there.'
                     % (', '.join(low), MSD_FLOOR))
    library = {'msds': lib_msds, 'counts': counts,
               'source': 'neutron CIF block %s, T = %s K; shade-adp %s extract'
                         % (blk_n, '%g' % st_n.temperature if st_n.temperature else '?', __version__)}

    out_cif = None
    if target is not None:
        out_cif = _transfer(h_out, st_n, target, target_block, warns)

    neg = []
    for h in h_out:
        m = h.target_msds if h.target_msds is not None else (None if target is not None else h.msds)
        if m is not None and min(m) <= 0:
            neg.append('%s (%s)' % (h.target or h.label, ', '.join(
                n for n, v in zip(('bond', 'out-of-plane', 'in-plane'), m) if v <= 0)))
    if neg:
        warns.append('Internal MSDs <= 0 for %s%s: set to %g Å%s. The rigid-body model explains all '
                     'observed motion there (or the neutron H ADPs are poorly determined).'
                     % ('; '.join(neg), ' (target atoms)' if target is not None else '', MSD_FLOOR,
                        '² in the target CIF' if target is not None else '² if used'))

    return ExtractResult(h_atoms=h_out, library=library, cif=out_cif, warnings=warns,
                         temperature=st_n.temperature,
                         report=_report(h_out, res, library, st_n, warns, target is not None))


def _transfer(h_out, st_n, target, target_block, warns):
    doc, blk = read_cif(target, target_block)
    st = structure_from_block(doc[blk], blk, [])
    b = doc[blk]
    if MSD_TAGS[0] in b or LEGACY_MSD_TAGS[0] in b:
        raise ShadeError('The target CIF already contains internal MSDs (%s); remove them first.'
                         % (MSD_TAGS[0] if MSD_TAGS[0] in b else LEGACY_MSD_TAGS[0]))
    if '_shade_internal_msd_units' in b:
        raise ShadeError('The target CIF has a _shade_internal_msd_units item; remove it first.')
    cell = _Cell(st_n)
    B, matches = match_atoms(cell, st, what='neutron structure', skip_far_h=True)
    O_t, _ = orthogonalisation(st.cell)
    Q = _rotation(O_t @ np.linalg.inv(B))       # neutron Cartesian frame -> target Cartesian frame
    images = Images(st.names, st.frac, O_t, st.symops)
    by_label = {h.label: h for h in h_out}
    rows, missing, far = [], [], []
    for i, (k, d) in enumerate(matches):
        if not st.is_h(i):
            continue
        if k is None:
            far.append('%s (%.2f Å)' % (st.labels[i], d))
            continue
        src = st_n.labels[cell.source[k]]
        h = by_label.get(src)
        env = h_environment(st.names[i], images)
        if h is None or env is None:
            missing.append(st.labels[i])
            continue
        # the neutron tensor, carried to the matched image and into the target frame, then
        # projected on the local frame SHADE will use for this target H atom
        Rk = Q @ cell.rot[k]
        U = Rk @ h.u_int_cart @ Rk.T
        F = local_frame(st.frac[i], env, O_t)
        h.target = st.labels[i]
        h.target_msds = [float(v @ U @ v) for v in F]
        rows.append((st.labels[i], [max(v, MSD_FLOOR) for v in h.target_msds]))
    if far:
        warns.append('No neutron H atom within %.1f Å of the target H atoms %s (another methyl or '
                     'OH orientation?): library values will be used for them.'
                     % (MATCH_TOL, ', '.join(far)))
    if not rows:
        raise ShadeError('No H atom of the target CIF could be given internal MSDs.')
    if missing:
        warns.append('No MSDs for the target H atoms %s (their neutron H atoms have no anisotropic '
                     'ADPs): library values will be used.' % ', '.join(missing))
    with_tensor = [st.labels[i] for i in range(st.n) if st.is_h(i) and st.u_int6 and st.u_int6[i] is not None]
    if with_tensor:
        warns.append('The target CIF has internal U tensors for %s; shade-adp uses those instead '
                     'of the MSDs.' % ', '.join(with_tensor))
    if st_n.temperature and st.temperature and abs(st_n.temperature - st.temperature) > DT_WARN:
        warns.append('The neutron (%g K) and target (%g K) temperatures differ by more than %g K. '
                     'Stretching and bending MSDs hardly depend on T, but methyl torsion does: '
                     'treat CH3 values with care.' % (st_n.temperature, st.temperature, DT_WARN))
    ed = Editor(doc.text)
    ed.insert(b.end, _msd_loop_text(rows))
    ed.insert(b.start, '# Internal H-atom MSDs (_shade_internal_msd_*) extracted from a neutron '
                       'structure (block %s, T = %s K)\n# with shade-adp %s. Use with shade-adp (SHADE3).\n'
                       % (st_n.block_name, '%g' % st_n.temperature if st_n.temperature else '?',
                          __version__))
    return ed.result()


def _report(h_out, res, library, st_n, warns, transferred):
    lines = ['Internal H-atom MSDs from the neutron structure %s (shade-adp %s)'
             % (st_n.block_name, __version__),
             '  temperature  %s' % ('%g K' % st_n.temperature if st_n.temperature else 'not given'), '']
    if res.bodies:
        lines.append('Rigid bodies of the neutron structure:')
        for b in res.bodies:
            lines.append('  body %d: %d atoms: %s' % (b.index, b.n_atoms,
                         'riding model' if b.riding else 'TLS fit, R = %.4f' % b.R))
        lines.append('')
    lines.append('U_int = U_obs - U_ext along the local frame (Å²):')
    lines.append('%-8s %-8s %-6s %-6s %8s %8s %8s %8s' % ('H atom', 'bound to', 'type', 'model', 'bond',
                                                        'oop', 'inplane', 'offdiag'))
    for h in h_out:
        lines.append('%-8s %-8s %-6s %-6s %8.4f %8.4f %8.4f %8.4f' % (h.label, h.bound, h.htype, h.model,
                     h.msds[0], h.msds[1], h.msds[2], h.off_diagonal))
    if transferred:
        lines += ['', 'Written to the target CIF (U_int projected on the target\'s local frames), Å²:',
                  '%-8s %-8s %8s %8s %8s' % ('target H', 'neutron', 'bond', 'oop', 'inplane')]
        for h in sorted((h for h in h_out if h.target), key=lambda h: h.target):
            lines.append('%-8s %-8s %8.4f %8.4f %8.4f' % ((h.target, h.label) + tuple(h.target_msds)))
    lines += ['', 'Averages per H type (library), Å²:',
              '%-6s %4s %8s %8s %8s' % ('type', 'n', 'bond', 'oop', 'inplane')]
    for t, m in library['msds'].items():
        lines.append('%-6s %4d %8.4f %8.4f %8.4f' % (t, library['counts'][t], m[0], m[1], m[2]))
    if warns:
        lines.append('')
        lines.extend('Warning: ' + w for w in warns)
    return '\n'.join(lines) + '\n'


def write_library(library: Dict, path: str):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(library, fh, indent=1)
        fh.write('\n')
