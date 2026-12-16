"""SHADE3: internal ADPs from a CRYSTAL frequency output.

A synthetic CRYSTAL output is written for the COD example: all atoms of the cell, an
arbitrary Cartesian frame (rotated), another cell setting, an origin shift, random
orthonormal mass-weighted modes.  The converter must recover the tensors computed
directly from the exact modes."""

import math

import numpy as np
import pytest

import shade_adp
from shade_adp import ShadeError, examples
from shade_adp import crystal as cr
from shade_adp.adp import cart_to_cif, orthogonalisation
from shade_adp.cifio import read_cif, structure_from_block
from shade_adp.internal import harmonic_msd
from shade_adp.molecules import parse_symop

EX = examples.path('cod_4118219')
SALT = examples.path('cod_2225587')
MASS = {'H': 1.00783, 'C': 12.0, 'N': 14.00307, 'O': 15.99491, 'F': 18.99840}
Z = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}


def text(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def p1_cif(path):
    """The CIF with only the identity operator (one molecule per cell)."""
    out, skip = [], False
    for line in text(path).splitlines():
        s = line.strip().strip("'")
        if skip and s and not s.startswith(('_', 'loop_')) and s.replace(' ', '') != 'x,y,z':
            continue
        skip = skip or '_symmetry_equiv_pos_as_xyz' in line or '_space_group_symop_operation_xyz' in line
        if s.startswith(('_', 'loop_')) and 'symop' not in s and 'equiv_pos' not in s:
            skip = False
        out.append(line)
    return '\n'.join(out) + '\n'


def synthetic(cif_text, seed=1, basis=((1, 0, 0), (0, 1, 0), (1, 0, 1)), n_ext=None,
              freq_lo=40.0, low=None):
    """Synthetic CRYSTAL output for the cell of cif_text.  Returns (output text, data)."""
    rng = np.random.default_rng(seed)
    doc, blk = read_cif(cif_text)
    st = structure_from_block(doc[blk], blk, [])
    O, N = orthogonalisation(st.cell)
    ops = [parse_symop(s) for s in st.symops] or [(np.eye(3), np.zeros(3))]
    atoms = []                                   # (element, frac, asym index, op index)
    for k, (R, t) in enumerate(ops):
        for i in range(st.n):
            f = R @ st.frac[i] + t
            atoms.append((st.elements[i], f, i, k))
    # random rotation of the Cartesian frame, other basis, origin shift
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.array(basis, float).T                 # columns: primitive vectors in CIF fractions
    lattice = (Q @ O @ T).T                      # rows
    shift = rng.normal(size=3)
    cart = np.array([Q @ (O @ f) + shift for _, f, _, _ in atoms])
    els = [a[0] for a in atoms]
    n = len(atoms)
    m3 = np.repeat([MASS[e] for e in els], 3)
    # symmetric mass-weighted 'Hessian': a random matrix averaged over the space group, so
    # the modes transform like those of a real crystal (copies have related tensors)
    A = rng.normal(size=(3 * n, 3 * n))
    A = A + A.T
    frac = np.array([a[1] for a in atoms])
    Asym = np.zeros_like(A)
    for (R, t) in ops:
        P = np.zeros((3 * n, 3 * n))
        Rc = O @ R @ np.linalg.inv(O)
        for k in range(n):
            g = R @ frac[k] + t
            dist = np.abs((frac - g) - np.round(frac - g)).sum(1)
            kk = int(np.argmin(dist))
            assert dist[kk] < 1e-6
            P[3 * kk:3 * kk + 3, 3 * k:3 * k + 3] = Rc
        Asym += P @ A @ P.T
    _, E = np.linalg.eigh(Asym)                 # orthonormal; eigenvalue order -> frequency order
    n_ext = n_ext if n_ext is not None else 6 * len(ops)
    low = list(low) if low is not None else [-3.0, 0.5, 1.0]
    freqs = np.concatenate([low, np.sort(rng.uniform(5, freq_lo, n_ext - len(low))),
                            np.sort(rng.uniform(freq_lo + 20, 3500, 3 * n - n_ext))])
    d = E / np.sqrt(m3)[:, None]                                 # sum m d^2 = 1 (CIF frame)
    Qn = np.kron(np.eye(n), Q)                                   # displacements in the rotated frame
    classical = (Qn @ d) * np.sqrt(219474.631371 / (np.abs(freqs) * 1822.88848))
    lines = [' *                              CRYSTAL17                                     *',
             ' SPACE GROUP (CENTROSYMMETRIC)        :  P 1 21/C 1', '',
             '                       FREQUENCY CALCULATION', '',
             ' DIRECT LATTICE VECTORS CARTESIAN COMPONENTS (ANGSTROM)',
             '          X                    Y                    Z']
    lines += ['  %20.12E %20.12E %20.12E' % tuple(v) for v in lattice]
    lines += ['', ' CARTESIAN COORDINATES - PRIMITIVE CELL', ' ' + '*' * 79,
              ' *      ATOM          X(ANGSTROM)         Y(ANGSTROM)         Z(ANGSTROM)', ' ' + '*' * 79]
    lines += ['%5d %5d %-2s %20.12E %20.12E %20.12E' % (k + 1, Z[e], e.upper(), *c)
              for k, (e, c) in enumerate(zip(els, cart))]
    lines += ['', ' ATOMS ISOTOPIC MASS (AMU) FOR FREQUENCY CALCULATION', '']
    for k0 in range(0, n, 4):
        lines.append(''.join('%5d %-2s %11.4f' % (k + 1, els[k].upper(), MASS[els[k]])
                             for k in range(k0, min(n, k0 + 4))))
    lines += ['', ' NORMAL MODES NORMALIZED TO CLASSICAL AMPLITUDES (IN BOHR)', '']
    for j0 in range(0, 3 * n, 6):
        js = range(j0, min(3 * n, j0 + 6))
        lines.append(' FREQ(CM**-1) ' + ''.join('%10.2f' % freqs[j] for j in js))
        lines.append('')
        for k in range(n):
            for c, lab in enumerate('XYZ'):
                head = (' AT.%4d %-2s %s ' % (k + 1, els[k].upper(), lab)) if c == 0 else ' ' * 12 + lab + ' '
                lines.append(head + ''.join('%10.6f' % classical[3 * k + c, j] for j in js))
        lines.append('')
    lines.append(' ' + '*' * 79)

    # expected internal U of each asymmetric-unit atom (its identity copy), CIF frame
    keep = np.argsort(freqs)[n_ext:]
    expected = {}
    for idx, (e, f, i, k) in enumerate(atoms):
        if k != 0:
            continue
        D = d[3 * idx:3 * idx + 3][:, keep]
        U = (D * np.array([harmonic_msd(freqs[j], st.temperature) for j in keep])) @ D.T
        expected[st.labels[i]] = cart_to_cif(U, N)
    return '\n'.join(lines) + '\n', dict(expected=expected, freqs=freqs, n=n, st=st)


@pytest.mark.parametrize('source', ['full', 'p1'])
def test_synthetic_output_recovered(source):
    cif = text(EX) if source == 'full' else p1_cif(EX)
    out, data = synthetic(cif)
    calc = cr.parse_crystal_output(out)
    assert calc.n == data['n'] and len(calc.freqs) == 3 * data['n']
    if source == 'p1':
        assert (3 * calc.n) % 6 != 0                 # last block is partial
    res = cr.internal_from_crystal(out, cif)
    assert res.n_molecules == len(data['st'].symops or [1])
    assert res.n_cut == 6 * res.n_molecules
    assert set(res.tensors) == set(data['expected'])
    for lab, u in data['expected'].items():
        assert np.abs(np.array(res.tensors[lab]) - u).max() < 2e-4 * np.abs(u).max(), lab   # 6-decimal print
    assert not res.warnings


def test_written_cif_is_read_back_and_runs():
    out, data = synthetic(text(EX))
    res = cr.internal_from_crystal(out, text(EX))
    doc, blk = read_cif(res.cif)
    st = structure_from_block(doc[blk], blk, [])
    for i, lab in enumerate(st.labels):
        assert np.abs(st.u_int6[i] - res.tensors[lab]).max() < 1e-6
        if st.is_h(i):
            assert st.u6[i] is None                  # added H rows have '?' ADPs
    sh = shade_adp.run(res.cif)
    assert sh.method == 'SHADE3'
    assert all(h.source == 'internal U' for h in sh.h_atoms)
    assert 'CRYSTAL17' in res.cif.split('data_')[0]
    # converting the converted CIF again replaces the values instead of adding columns
    again = cr.internal_from_crystal(out, res.cif)
    assert again.cif.count('_atom_site_internal_U_11') == 1
    for lab, u in res.tensors.items():
        assert np.abs(np.array(again.tensors[lab]) - u).max() < 1e-12


def test_cut_options_and_errors():
    out, data = synthetic(text(EX))
    f = np.sort(data['freqs'])
    r = cr.internal_from_crystal(out, text(EX), cut_modes=30)
    assert r.n_cut == 30 and r.warnings
    r = cr.internal_from_crystal(out, text(EX), cutoff=(f[29] + f[30]) / 2)
    assert r.n_cut == 30
    with pytest.raises(ShadeError, match='either'):
        cr.internal_from_crystal(out, text(EX), cut_modes=30, cutoff=100)
    imag, _ = synthetic(text(EX), low=[-9.0, -5.0, -2.0, -1.0])
    with pytest.raises(ShadeError, match='Imaginary'):
        cr.internal_from_crystal(imag, text(EX), cut_modes=3)       # -1 cm-1 would be kept
    assert cr.internal_from_crystal(imag, text(EX)).n_cut == 24
    with pytest.raises(ShadeError, match='between'):
        cr.internal_from_crystal(out, text(EX), cut_modes=2)
    with pytest.raises(ShadeError, match='not a setting'):
        cr.internal_from_crystal(out, text(SALT))
    with pytest.raises(ShadeError, match='dispersion'):
        cr.internal_from_crystal(out.replace('FREQUENCY CALCULATION', 'FREQUENCY CALCULATION\n'
                                             ' DISPERSION K POINT NUMBER  1'), text(EX))
    with pytest.raises(ShadeError, match='No normal modes'):
        cr.internal_from_crystal(out.split(' NORMAL MODES')[0], text(EX))
    no_t = '\n'.join(l for l in text(EX).splitlines() if '_diffrn_ambient_temperature' not in l)
    with pytest.raises(ShadeError, match='temperature'):
        cr.internal_from_crystal(out, no_t)
    assert cr.internal_from_crystal(out, no_t, temperature=100).temperature == 100


def test_wrong_structure_rejected():
    out, data = synthetic(text(EX))
    cif = text(EX)
    doc, blk = read_cif(cif)
    st = structure_from_block(doc[blk], blk, [])
    # move one H atom by 1 Å along x
    i = next(i for i in range(st.n) if st.is_h(i))
    lab = st.labels[i]
    loop = doc[blk].loop('_atom_site_label')
    tok = loop.rows[i][loop.tags.index('_atom_site_fract_x')]
    x = float(tok.text.split('(')[0]) + 1.0 / st.cell[0]
    moved = cif[:tok.start] + '%.5f' % x + cif[tok.end:]
    with pytest.raises(ShadeError, match=lab):
        cr.internal_from_crystal(out, moved)


def test_cli_crystal(tmp_path):
    from shade_adp.cli import main
    out, data = synthetic(text(EX))
    (tmp_path / 'freq.out').write_text(out, encoding='utf-8')
    (tmp_path / 'ex.cif').write_text(text(EX), encoding='utf-8')
    assert main(['crystal', str(tmp_path / 'freq.out'), str(tmp_path / 'ex.cif'), '--run', '-q']) == 0
    assert (tmp_path / 'ex_internal.cif').exists()
    assert (tmp_path / 'ex_internal_shade.cif').exists()
    assert main(['crystal', str(tmp_path / 'freq.out'), str(tmp_path / 'missing.cif')]) == 1


def test_inverted_structure_matched_through_inversion():
    """CIF of the inverted structure (e.g. the other absolute structure of a light-atom
    X-ray study): only an improper transformation matches; tensors are unchanged."""
    cif = p1_cif(EX)
    out, data = synthetic(cif)
    doc, blk = read_cif(cif)
    loop = doc[blk].loop('_atom_site_label')
    from shade_adp.cifparse import Editor
    ed = Editor(cif)
    for row in loop.rows:
        for k in ('_atom_site_fract_x', '_atom_site_fract_y', '_atom_site_fract_z'):
            tok = row[loop.tags.index(k)]
            ed.replace(tok, '%.6f' % -float(tok.text.split('(')[0]))
    res = cr.internal_from_crystal(out, ed.result())
    assert any('inverted' in w for w in res.warnings)
    for lab, u in data['expected'].items():
        assert np.abs(np.array(res.tensors[lab]) - u).max() < 2e-4 * np.abs(u).max(), lab
