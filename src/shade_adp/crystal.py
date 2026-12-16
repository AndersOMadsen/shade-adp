"""
Internal ADPs from a CRYSTAL frequency calculation (SHADE3, Madsen & Hoser 2014).

    import shade_adp.crystal as cr
    res = cr.internal_from_crystal('freq.out', 'structure.cif')
    open('structure_internal.cif', 'w').write(res.cif)
    print(res.report)

The CRYSTAL output (FREQCALC, CRYSTAL06 to CRYSTAL23) gives Gamma-point frequencies and
normal modes of the primitive cell.  The lowest modes are the external (lattice) modes:
6 per molecule (5 if linear, 3 per single-atom ion), counted from the connectivity in the
CRYSTAL cell.  They are removed, and the remaining (internal) modes give each atom's
internal mean-square displacement matrix

    U_int(k) = sum_j  <Q_j^2>  d_jk d_jk^T,      <Q_j^2> = h/(8 pi^2 c nu_j) coth(h c nu_j / 2kT)

with d_j the Cartesian mode vector normalised to sum_k m_k |d_jk|^2 = 1 amu (masses from
the output).  Atoms are matched to the CIF's asymmetric unit by position: the CRYSTAL cell
is related to the CIF cell by an integer change of basis, an origin shift and a rotation
(found from the lattice vectors, so any CRYSTAL setting and Cartesian frame works).  The
tensors are written as _atom_site_internal_U_ij columns of the CIF's aniso loop, which
shade_adp.run then uses.
"""

import itertools
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ._version import __version__
from .adp import cart_to_cif, orthogonalisation
from .cifio import ELEMENTS, UINT_KEYS, read_cif, structure_from_block
from .cifparse import Editor, format_value
from .errors import ShadeError
from .internal import harmonic_msd
from .molecules import bond_cutoff

_FLOAT = re.compile(r'[-+]?\d+\.\d*(?:[EeDd][-+]?\d+)?')
_AT_LINE = re.compile(r'\s*AT\.\s+(\d+)\s+\S+\s+X(\s.*)$')
_YZ_LINE = re.compile(r'\s+([YZ])(\s.*)$')
MATCH_TOL = 0.6         # Å: largest allowed distance between a CIF atom and its CRYSTAL atom
CELL_TOL = 0.06         # relative tolerance on cell lengths (CRYSTAL cells may be optimised)
ANGLE_TOL = 4.0         # degrees


@dataclass
class CrystalCalc:
    """What is needed from a CRYSTAL frequency output (primitive cell, Cartesian Å)."""
    version: str
    space_group: str
    lattice: np.ndarray             # rows: primitive lattice vectors
    elements: List[str]
    cart: np.ndarray                # (n, 3)
    masses: np.ndarray              # (n,) amu
    freqs: np.ndarray               # (3n,) cm^-1, negative = imaginary
    modes: np.ndarray               # (3n, 3n): column j = mode j as printed (classical amplitudes)

    @property
    def n(self):
        return len(self.elements)


@dataclass
class CrystalResult:
    cif: str                        # the CIF with _atom_site_internal_U_ij columns
    tensors: Dict[str, List[float]]  # CIF label -> internal U11 U22 U33 U12 U13 U23 (CIF frame)
    n_cut: int                      # number of lowest modes removed
    n_molecules: int
    temperature: float
    report: str
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- parsing

def _element(z_text, sym_text):
    try:
        z = int(z_text) % 100           # CRYSTAL adds 200 for pseudopotentials
        if 1 <= z <= len(ELEMENTS):
            return ELEMENTS[z - 1]
    except ValueError:
        pass
    s = sym_text.strip()
    return s[0].upper() + s[1:].lower()


def parse_crystal_output(text: str) -> CrystalCalc:
    lines = text.splitlines()
    mode_hdr = [i for i, l in enumerate(lines) if 'NORMAL MODES NORMALIZED TO CLASSICAL AMPLITUDES' in l]
    if not mode_hdr:
        raise ShadeError('No normal modes found in the CRYSTAL output. Run FREQCALC, and keep the '
                         'default printing of the eigenvectors (normal modes normalised to '
                         'classical amplitudes).')
    if 'DISPERSION K POINT' in text or 'DISPERSION CALCULATION' in text:
        raise ShadeError('This is a phonon-dispersion (supercell) calculation. SHADE3 uses the '
                         'Gamma-point frequencies of the primitive cell: run FREQCALC without '
                         'DISPERSI / SCELPHONO.')
    end = mode_hdr[-1]
    freq_hdr = [i for i, l in enumerate(lines[:end]) if l.strip() == 'FREQUENCY CALCULATION']
    start = freq_hdr[-1] if freq_hdr else 0

    def last(pattern, lo=start):
        hits = [i for i in range(lo, end) if pattern in lines[i]]
        if not hits and lo > 0:
            return last(pattern, 0)
        if not hits:
            raise ShadeError('The CRYSTAL output has no "%s" section.' % pattern)
        return hits[-1] if lo == 0 else hits[0]

    m = re.search(r'\*\s+(CRYSTAL\d\d)', text) or re.search(r'(CRYSTAL\d\d)', text)
    version = m.group(1) if m else 'CRYSTAL'
    sg = ''
    for l in lines:
        if l.lstrip().startswith('SPACE GROUP') and ':' in l:
            sg = l.split(':', 1)[1].strip()
            break

    i = last('DIRECT LATTICE VECTORS CARTESIAN COMPONENTS')
    lattice = np.array([[float(x) for x in _FLOAT.findall(lines[i + 2 + k])[:3]] for k in range(3)])
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1.0:
        raise ShadeError('CRYSTAL output: could not read the direct lattice vectors (a molecular or '
                         'slab calculation cannot be used).')

    i = last('CARTESIAN COORDINATES - PRIMITIVE CELL')
    elements, cart = [], []
    j = i + 1
    while j < len(lines) and (lines[j].strip().startswith('*') or not lines[j].strip()):
        j += 1
    while j < len(lines):
        tok = lines[j].split()
        if len(tok) < 6 or not tok[0].isdigit():
            break
        elements.append(_element(tok[1], tok[2]))
        cart.append([float(x.replace('D', 'E')) for x in tok[3:6]])
        j += 1
    n = len(elements)
    if n == 0:
        raise ShadeError('CRYSTAL output: no atomic coordinates found.')
    cart = np.array(cart)

    i = last('ATOMS ISOTOPIC MASS')
    masses = {}
    j = i + 1
    while j < len(lines) and len(masses) < n:
        for a, _, mass in re.findall(r'(\d+)\s+([A-Za-z]{1,2})\s+(\d+\.\d+)', lines[j]):
            masses[int(a)] = float(mass)
        if lines[j].strip() == '' and masses:
            break
        j += 1
    if len(masses) != n:
        raise ShadeError('CRYSTAL output: atomic masses found for %d of %d atoms.' % (len(masses), n))
    masses = np.array([masses[k + 1] for k in range(n)])

    freqs, cols = [], []
    j = end + 1
    while j < len(lines) and len(freqs) < 3 * n:
        l = lines[j]
        if l.strip().startswith('FREQ(CM**-1)'):
            fr = [float(x) for x in _FLOAT.findall(l.split(')', 1)[1])]
            block = np.zeros((3 * n, len(fr)))
            j += 1
            row = 0
            while j < len(lines) and row < 3 * n:
                s = lines[j]
                if not s.strip():
                    j += 1
                    continue
                ma = _AT_LINE.match(s)
                my = _YZ_LINE.match(s)
                if ma:
                    k, comp, vals = int(ma.group(1)) - 1, 0, ma.group(2)
                elif my:
                    comp, vals = 'XYZ'.index(my.group(1)), my.group(2)
                else:
                    break
                v = [float(x) for x in _FLOAT.findall(vals)]
                if len(v) != len(fr):
                    raise ShadeError('CRYSTAL output: unexpected normal-mode line %d.' % (j + 1))
                block[3 * k + comp] = v
                row += 1
                j += 1
            if row != 3 * n:
                raise ShadeError('CRYSTAL output: incomplete normal-mode block near line %d.' % (j + 1))
            freqs += fr
            cols.append(block)
            continue
        j += 1
    if len(freqs) != 3 * n:
        raise ShadeError('CRYSTAL output: %d normal modes read, expected 3 x %d atoms = %d.'
                         % (len(freqs), n, 3 * n))
    return CrystalCalc(version=version, space_group=sg, lattice=lattice, elements=elements,
                       cart=cart, masses=masses, freqs=np.array(freqs), modes=np.hstack(cols))


# ---------------------------------------------------------------- physics

def count_molecules(calc: CrystalCalc):
    """Molecules in the primitive cell (covalent connectivity, periodic).
    Returns (list of atom-index lists, number of external modes)."""
    n, L = calc.n, calc.lattice
    shifts = [np.array(s) for s in itertools.product((-1, 0, 1), repeat=3)]
    inv = np.linalg.inv(L.T)
    edges = [[] for _ in range(n)]
    for a in range(n):
        for b in range(a, n):
            cut = bond_cutoff(calc.elements[a], calc.elements[b])
            d0 = calc.cart[b] - calc.cart[a]
            base = -np.round(inv @ d0)              # nearest image, then neighbours
            for s in shifts:
                t = base + s
                if a == b and not t.any():
                    continue
                if np.linalg.norm(d0 + L.T @ t) < cut:
                    edges[a].append((b, t))
                    if a != b:
                        edges[b].append((a, -t))
    offset = [None] * n
    comps, periodic = [], False
    for a0 in range(n):
        if offset[a0] is not None:
            continue
        offset[a0] = np.zeros(3)
        comp, stack = [a0], [a0]
        while stack:
            a = stack.pop()
            for b, t in edges[a]:
                ob = offset[a] + t
                if offset[b] is None:
                    offset[b] = ob
                    comp.append(b)
                    stack.append(b)
                elif not np.allclose(offset[b], ob):
                    periodic = True
        comps.append(sorted(comp))
    if periodic:
        raise ShadeError('The CRYSTAL cell contains an infinite (polymeric) network, so the '
                         'number of external modes cannot be counted. Give the number of modes '
                         'to remove (cut_modes / --cut-modes) or a frequency cutoff.')
    n_ext = 0
    for comp in comps:
        if len(comp) == 1:
            n_ext += 3
            continue
        pos = np.array([calc.cart[k] + L.T @ offset[k] for k in comp])
        sv = np.linalg.svd(pos - pos.mean(0), compute_uv=False)
        n_ext += 5 if sv[1] < 1e-3 * max(sv[0], 1e-12) else 6
    return comps, n_ext


def cartesian_modes(calc: CrystalCalc):
    """Mode vectors normalised to sum_k m_k |d_k|^2 = 1 (amu), plus the median ratio of
    this normalisation to CRYSTAL's classical-amplitude convention (should be 1)."""
    m3 = np.repeat(calc.masses, 3)
    norm2 = (m3[:, None] * calc.modes ** 2).sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = calc.modes / np.sqrt(norm2)
        # CRYSTAL: classical amplitudes x sqrt(nu * amu/m_e / Hartree) are mass-normalised
        expected = 219474.631371 / (np.abs(calc.freqs) * 1822.88848)
        ratio = norm2 / expected
    ok = np.abs(calc.freqs) > 50
    return d, float(np.median(ratio[ok])) if ok.any() else float('nan')


def internal_tensors(calc: CrystalCalc, temperature: float, n_cut: int):
    """Internal U (Cartesian, CRYSTAL frame) of every atom in the cell from modes n_cut..3n-1."""
    order = np.argsort(calc.freqs, kind='stable')
    keep = order[n_cut:]
    bad = [calc.freqs[j] for j in keep if calc.freqs[j] <= 0]
    if bad:
        raise ShadeError('Imaginary or zero frequencies remain after removing the %d external modes '
                         '(%s cm^-1): the structure is not at an energy minimum, or more modes must '
                         'be removed.' % (n_cut, ', '.join('%.1f' % f for f in bad)))
    d, ratio = cartesian_modes(calc)
    q2 = np.array([harmonic_msd(calc.freqs[j], temperature) for j in keep])
    D = d[:, keep]
    U = np.einsum('ij,kj,j->ik', D, D, q2)
    return [U[3 * k:3 * k + 3, 3 * k:3 * k + 3] for k in range(calc.n)], ratio


# ---------------------------------------------------------------- matching to the CIF

def _candidate_bases(L, O_cif):
    """Integer combinations of the primitive vectors that reproduce the CIF cell
    (columns: CIF a, b, c in the CRYSTAL frame), best first; proper (det > 0) bases first,
    then improper ones (the CIF may describe the inverted structure)."""
    lens = np.linalg.norm(O_cif, axis=0)
    G = O_cif.T @ O_cif
    vecs = []
    for nvec in itertools.product(range(-2, 3), repeat=3):
        if any(nvec):
            v = L.T @ np.array(nvec, float)
            vecs.append((np.array(nvec), v, np.linalg.norm(v)))
    per_axis = [[(nv, v) for nv, v, l in vecs if abs(l - lens[ax]) < CELL_TOL * lens[ax]]
                for ax in range(3)]
    out = []
    for (na, va), (nb, vb), (nc, vc) in itertools.product(*per_axis):
        T = np.array([na, nb, nc]).T
        det = round(np.linalg.det(T))
        if det == 0:
            continue
        B = np.array([va, vb, vc]).T
        GB = B.T @ B
        ang = []
        for (i, j) in ((1, 2), (0, 2), (0, 1)):
            c1 = GB[i, j] / math.sqrt(GB[i, i] * GB[j, j])
            c2 = G[i, j] / math.sqrt(G[i, i] * G[j, j])
            ang.append(abs(math.degrees(math.acos(max(-1, min(1, c1))) - math.acos(max(-1, min(1, c2))))))
        if max(ang) > ANGLE_TOL:
            continue
        score = float(np.sum((GB - G) ** 2))
        out.append((det < 0, score, B))
    out.sort(key=lambda x: (x[0], x[1]))
    return [B for _, _, B in out]


def _match(calc, st, B, shift):
    """For each CIF atom: (CRYSTAL atom index, distance), positions mapped with basis B and
    origin shift (Cartesian, CRYSTAL frame)."""
    L = calc.lattice
    inv = np.linalg.inv(L.T)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)
    res = []
    for i in range(st.n):
        r = B @ st.frac[i] + shift
        best = (None, np.inf)
        for k in range(calc.n):
            if calc.elements[k] != st.elements[i]:
                continue
            d0 = calc.cart[k] - r
            t = -np.round(inv @ d0)
            dd = np.linalg.norm(d0 + (L.T @ (t[:, None] + shifts.T)).T, axis=1).min()
            if dd < best[1]:
                best = (k, dd)
        res.append(best)
    return res


def match_atoms(calc: CrystalCalc, st, what: str = 'CRYSTAL calculation', skip_far_h: bool = False):
    """Find basis, origin shift and atom correspondence.  Returns (B, matches).
    calc needs .lattice (rows: cell vectors, Cartesian), .elements, .cart and .n;
    what names it in error messages.  skip_far_h: H atoms farther than MATCH_TOL from
    any H of calc get (None, distance) instead of an error (the non-H atoms decide)."""
    O_cif, _ = orthogonalisation(st.cell)
    bases = _candidate_bases(calc.lattice, O_cif)
    if not bases:
        a = np.linalg.norm(calc.lattice, axis=1)
        raise ShadeError('The cell of the %s (vectors %.3f %.3f %.3f Å) is not a setting of '
                         'the CIF cell %s: is this the right %s?'
                         % (what, a[0], a[1], a[2], ' '.join('%.3f' % c for c in st.cell),
                            what.split()[-1]))
    counts = {}
    for i in range(st.n):
        counts[st.elements[i]] = counts.get(st.elements[i], 0) + 1
    anchor = min(range(st.n), key=lambda i: (st.is_h(i), counts[st.elements[i]], i))
    best = None
    for B in bases[:48]:
        for k in range(calc.n):
            if calc.elements[k] != st.elements[anchor]:
                continue
            shift = calc.cart[k] - B @ st.frac[anchor]
            m = _match(calc, st, B, shift)
            dec = [d for i, (_, d) in enumerate(m) if not (skip_far_h and st.is_h(i))]
            worst = max(dec)
            rms = math.sqrt(sum(min(d, MATCH_TOL) ** 2 for _, d in m) / len(m))
            if best is None or (worst, rms) < (best[0], best[1]):
                best = (worst, rms, B, m)
        if best is not None and best[0] < 0.25:
            break
    worst, rms, B, m = best
    if worst > MATCH_TOL:
        i = max(range(st.n), key=lambda i: m[i][1])
        raise ShadeError('The atoms of the %s do not match the CIF: %s is %.2f Å '
                         'from the nearest %s atom of its cell (best match; tolerance %.2f Å).'
                         % (what, st.labels[i], worst, st.elements[i], MATCH_TOL))
    if skip_far_h:
        m = [(None, d) if st.is_h(i) and d > MATCH_TOL else (k, d) for i, (k, d) in enumerate(m)]
    used = {}
    for i, (k, _) in enumerate(m):
        if k is None:
            continue
        if k in used:
            raise ShadeError('CIF atoms %s and %s both match atom %d of the %s: does the CIF '
                             'contain symmetry-equivalent copies, or disorder?'
                             % (st.labels[used[k]], st.labels[i], k + 1, what))
        used[k] = i
    return B, m


def _rotation(A):
    """Nearest rotation to A (polar decomposition)."""
    U, _, Vt = np.linalg.svd(A)
    return U @ Vt               # improper if the CIF describes the inverted structure


# ---------------------------------------------------------------- CIF output

def cif_with_internal(doc, blk, tensors: Dict[str, List[float]], header_lines=()) -> str:
    """The CIF with _atom_site_internal_U_ij columns in the aniso loop (rows added for atoms
    without one; their aniso U are '?')."""
    b = doc[blk]
    aniso = b.loop('_atom_site_aniso_label')
    if aniso is None:
        raise ShadeError('The CIF has no _atom_site_aniso loop; SHADE needs anisotropic ADPs '
                         'of the non-H atoms.')
    ed = Editor(doc.text)
    tags = [k.lower() for k in UINT_KEYS]
    lab_col = aniso.tags.index('_atom_site_aniso_label')
    fmt = lambda lab: ['%.6f' % v for v in tensors[lab]] if lab in tensors else ['?'] * 6
    have = all(t in aniso.tags for t in tags)
    if any(t in aniso.tags for t in tags) and not have:
        raise ShadeError('The aniso loop has only some of the _atom_site_internal_U_ij columns.')
    present = set()
    tail = ''
    for r, row in enumerate(aniso.rows):
        lab = row[lab_col].text
        present.add(lab)
        vals = fmt(lab)
        if have:
            for t, v in zip(tags, vals):
                ed.replace(row[aniso.tags.index(t)], v)
        elif r == len(aniso.rows) - 1:
            tail = ' ' + ' '.join(vals)
        else:
            ed.insert(row[-1].end, ' ' + ' '.join(vals))
    if not have:
        ed.insert(aniso.rows[0][0].start, '\n'.join(UINT_KEYS) + '\n')
    labels = [str(x) for x in b['_atom_site_label']]
    new_rows = []
    for lab in labels:
        if lab in present or lab not in tensors:
            continue
        row = []
        for tag in aniso.tags:
            if tag == '_atom_site_aniso_label':
                row.append(format_value(lab))
            elif tag in tags:
                row.append(fmt(lab)[tags.index(tag)])
            else:
                row.append('?')
        if not have:
            row += fmt(lab)
        new_rows.append(' '.join(row))
    if new_rows:
        tail += '\n' + '\n'.join(new_rows)
    if tail:
        ed.insert(aniso.rows[-1][-1].end, tail)
    if header_lines:
        ed.insert(b.start, ''.join('# %s\n' % h for h in header_lines))
    return ed.result()


# ---------------------------------------------------------------- driver

def internal_from_crystal(crystal_output, cif, block: Optional[str] = None,
                          temperature: Optional[float] = None, cut_modes: Optional[int] = None,
                          cutoff: Optional[float] = None) -> CrystalResult:
    """
    crystal_output  path or text of a CRYSTAL frequency output
    cif             path or text of the structure's CIF (asymmetric unit)
    temperature     K; default _diffrn_ambient_temperature of the CIF
    cut_modes       number of lowest modes to remove (default: 6 per molecule in the cell,
                    5 if linear, 3 per single-atom ion)
    cutoff          alternatively: remove all modes below this wavenumber (cm^-1)
    """
    warns: List[str] = []
    if isinstance(crystal_output, bytes):
        text = crystal_output.decode('utf-8', errors='replace')
    elif isinstance(crystal_output, str) and '\n' in crystal_output:
        text = crystal_output
    else:
        if not os.path.exists(str(crystal_output)):
            raise ShadeError('File not found: %s' % crystal_output)
        with open(crystal_output, encoding='utf-8', errors='replace') as fh:
            text = fh.read()
    calc = parse_crystal_output(text)
    doc, blk = read_cif(cif, block)
    st = structure_from_block(doc[blk], blk, [])
    T = temperature if temperature is not None else st.temperature
    if T is None:
        raise ShadeError('No temperature: the CIF has no _diffrn_ambient_temperature; give one.')

    comps, n_ext = count_molecules(calc)
    freqs_sorted = np.sort(calc.freqs)
    if cut_modes is not None and cutoff is not None:
        raise ShadeError('Give either the number of modes to remove or a cutoff, not both.')
    if cut_modes is not None:
        n_cut, how = int(cut_modes), 'as requested'
    elif cutoff is not None:
        n_cut, how = int(np.sum(freqs_sorted < cutoff)), 'below %g cm^-1, as requested' % cutoff
    else:
        n_cut, how = n_ext, 'external modes of %d molecules/ions in the cell' % len(comps)
    if not 3 <= n_cut < 3 * calc.n:
        raise ShadeError('Number of modes to remove (%d) must be between 3 and %d.' % (n_cut, 3 * calc.n - 1))
    if n_cut != n_ext:
        warns.append('%d modes removed, but the %d molecules/ions in the cell have %d external modes.'
                     % (n_cut, len(comps), n_ext))

    U_cell, ratio = internal_tensors(calc, T, n_cut)
    if not 0.97 < ratio < 1.03:
        warns.append('The mode normalisation differs from CRYSTAL\'s classical-amplitude convention '
                     '(ratio %.3f); check the output file.' % ratio)

    B, matches = match_atoms(calc, st)
    O_cif, N_cif = orthogonalisation(st.cell)
    Q = _rotation(O_cif @ np.linalg.inv(B))         # CRYSTAL frame -> CIF Cartesian frame
    tensors = {}
    for i, (k, _) in enumerate(matches):
        tensors[st.labels[i]] = [float(v) for v in cart_to_cif(Q @ U_cell[k] @ Q.T, N_cif)]
    strain = np.linalg.norm(np.linalg.svd(O_cif @ np.linalg.inv(B), compute_uv=False) - 1, np.inf)
    if np.linalg.det(B) < 0:
        warns.append('The CIF describes the inverted structure relative to the CRYSTAL calculation '
                     '(e.g. the other absolute structure); matched through the inversion, which '
                     'leaves the ADP tensors unchanged.')

    worst_h = max([d for i, (_, d) in enumerate(matches) if st.is_h(i)] or [0.0])
    worst_x = max([d for i, (_, d) in enumerate(matches) if not st.is_h(i)] or [0.0])
    nu_last, nu_first = freqs_sorted[n_cut - 1], freqs_sorted[n_cut]
    lo, hi = max(0, n_cut - 4), min(3 * calc.n, n_cut + 4)
    lines = ['Internal ADPs from %s (shade-adp %s)' % (calc.version, __version__),
             '  space group (CRYSTAL)   %s' % calc.space_group,
             '  atoms in the cell       %d (%d molecules/ions)' % (calc.n, len(comps)),
             '  temperature             %g K' % T,
             '  modes removed           %d (%s): up to %.1f cm^-1; first kept mode %.1f cm^-1'
             % (n_cut, how, nu_last, nu_first),
             '  frequencies around the cut (cm^-1): %s | %s'
             % (' '.join('%.1f' % f for f in freqs_sorted[lo:n_cut]),
                ' '.join('%.1f' % f for f in freqs_sorted[n_cut:hi])),
             '  atom match              largest distance %.3f Å (non-H), %.3f Å (H)' % (worst_x, worst_h),
             '  cell difference         %.1f %% (largest principal strain, CRYSTAL vs CIF)' % (100 * strain),
             '', 'Internal U (Å², CIF frame), U11 U22 U33 U12 U13 U23:']
    for lab in st.labels:
        lines.append('  %-8s' % lab + ' '.join('%9.5f' % v for v in tensors[lab]))
    if warns:
        lines.append('')
        lines.extend('Warning: ' + w for w in warns)
    header = ['Internal ADPs (_atom_site_internal_U_ij) from a %s frequency calculation, '
              'shade-adp %s:' % (calc.version, __version__),
              '%d lowest modes removed (to %.1f cm^-1), T = %g K. Use with shade-adp (SHADE3).'
              % (n_cut, nu_last, T)]
    out_cif = cif_with_internal(doc, blk, tensors, header)
    return CrystalResult(cif=out_cif, tensors=tensors, n_cut=n_cut, n_molecules=len(comps),
                         temperature=T, report='\n'.join(lines) + '\n', warnings=warns)
