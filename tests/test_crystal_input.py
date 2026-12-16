"""shade-adp crystal-input: CRYSTAL input in the standard setting of the space group."""

import numpy as np
import pytest

from shade_adp import ShadeError, examples
from shade_adp.adp import orthogonalisation
from shade_adp.cifio import read_cif, structure_from_block
from shade_adp.cifparse import Editor
from shade_adp.crystal_input import crystal_input
from shade_adp.molecules import parse_symop, unique_ops
from shade_adp.setting import (cell_parameters, check_setting, closure, find_setting,
                               op_from_string, op_to_string, standard_ops)

EX = examples.path('cod_4118219')       # P 1 21/c 1
SALT = examples.path('cod_2225587')     # P 1 21/c 1, two components


def text(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def transformed_cif(cif, P, p=(0, 0, 0)):
    """The same crystal described with the basis (a', b', c') = (a, b, c) P and origin p:
    new cell, coordinates and symmetry operators (ADPs untouched)."""
    P = np.array(P, float)
    p = np.array(p, float)
    Pinv = np.linalg.inv(P)
    doc, blk = read_cif(cif)
    b = doc[blk]
    st = structure_from_block(b, blk, [])
    O, _ = orthogonalisation(st.cell)
    cell = cell_parameters(P.T @ O.T @ O @ P)
    ed = Editor(cif)
    for k, v in zip(('_cell_length_a', '_cell_length_b', '_cell_length_c',
                     '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma'), cell):
        ed.replace(b.token(k), '%.5f' % v)
    loop = b.loop('_atom_site_label')
    keys = ('_atom_site_fract_x', '_atom_site_fract_y', '_atom_site_fract_z')
    for row, x in zip(loop.rows, st.frac):
        xn = Pinv @ (x - p)
        for k, v in zip(keys, xn):
            ed.replace(row[loop.tags.index(k)], '%.7f' % v)
    key = next(k for k in ('_space_group_symop_operation_xyz', '_symmetry_equiv_pos_as_xyz') if k in b)
    lp = b.loop(key)
    toks = lp.column(key) if lp else [b.token(key)]
    for tok in toks:
        R, t = parse_symop(tok.text)
        Rn = Pinv @ R @ P
        tn = Pinv @ (t + (R - np.eye(3)) @ p)
        Rn_i = tuple(int(round(v)) for v in Rn.ravel())
        tn_i = tuple(int(round(v * 24)) % 24 for v in tn)
        ed.replace(tok, op_to_string((Rn_i, tn_i)))
    return ed.result()


def deck_fingerprint(deck):
    """Sorted distances (< 3.2 Å) from every asymmetric-unit atom in the crystal the deck
    describes: independent of setting, origin and Cartesian frame."""
    lines = deck.splitlines()
    number = int(lines[3])
    vals = [float(v) for v in lines[4].split()]
    n = int(lines[5])
    atoms = [l.split() for l in lines[6:6 + n]]
    if len(vals) == 4:
        cell = (vals[0], vals[1], vals[2], 90.0, vals[3], 90.0)
    elif len(vals) == 3:
        cell = (vals[0], vals[1], vals[2], 90.0, 90.0, 90.0)
    elif len(vals) == 6:
        cell = tuple(vals)
    else:
        raise AssertionError('fingerprint helper: unexpected cell line')
    ops = [(np.array(R, float).reshape(3, 3), np.array(t, float) / 24) for R, t in standard_ops(number)]
    return _fingerprint(cell, [np.array([float(v) for v in a[1:4]]) for a in atoms],
                        [int(a[0]) for a in atoms], ops)


def cif_fingerprint(cif):
    doc, blk = read_cif(cif)
    st = structure_from_block(doc[blk], blk, [])
    ops = unique_ops([parse_symop(s) for s in st.symops])
    from shade_adp.cifio import ELEMENTS
    return _fingerprint(st.cell, list(st.frac), [ELEMENTS.index(e) + 1 for e in st.elements], ops)


def _fingerprint(cell, frac, z, ops):
    O, _ = orthogonalisation(cell)
    images = [(zz, (R @ f + t) % 1.0) for zz, f in zip(z, frac) for R, t in ops]
    shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    out = []
    for zz, f in zip(z, frac):
        ds = []
        for z2, g in images:
            d = g - f
            d -= np.round(d)
            for dd in np.linalg.norm((d + shifts) @ O.T, axis=1):
                if 0.05 < dd < 3.2:
                    ds.append((z2, round(dd, 3)))
        out.append((zz, tuple(sorted(ds))))
    return sorted(out)


# ---------------------------------------------------------------- examples, standard setting

@pytest.mark.parametrize('path', [EX, SALT])
def test_standard_setting_unchanged(path):
    res = crystal_input(path)
    assert res.number == 14 and not res.transformed
    lines = res.text.splitlines()
    assert lines[1:4] == ['CRYSTAL', '0 0 0', '14']
    assert len(lines[4].split()) == 4                       # monoclinic: a b c beta
    doc, blk = read_cif(path)
    st = structure_from_block(doc[blk], blk, [])
    assert int(lines[5]) == st.n
    for k in ('FREQCALC', 'PREOPTGEOM', 'ATOMONLY', 'BASISSET', 'POB-TZVP-REV2', 'B3LYP-D3', 'SHRINK'):
        assert k in lines
    assert lines[-1] == 'END'
    k = lines.index('FREQCALC')                             # CRYSTAL23 manual 1.2 and 8.1
    assert lines[k:k + 7] == ['FREQCALC', 'PREOPTGEOM', 'ATOMONLY', 'END', 'END', 'BASISSET',
                              'POB-TZVP-REV2']
    assert lines[k + 7] == 'DFT'
    assert deck_fingerprint(res.text) == cif_fingerprint(text(path))


def test_version_and_options():
    res = crystal_input(EX, version='17')
    assert 'POB-TZVP' in res.text.splitlines() and 'POB-TZVP-REV2' not in res.text
    res = crystal_input(EX, functional='pbe0-d3', basis='pob-dzvp-rev2', shrink=6)
    lines = res.text.splitlines()
    assert 'PBE0-D3' in lines and 'POB-DZVP-REV2' in lines and '6 6' in lines
    with pytest.raises(ShadeError):
        crystal_input(EX, version='14')


# ---------------------------------------------------------------- non-standard settings

SETTINGS = {
    'P 1 21/n 1': ([[1, 0, 0], [0, 1, 0], [-1, 0, 1]], (0, 0, 0)),
    'P 1 21/a 1': ([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], (0, 0, 0)),
    'P 1 1 21/b': ([[0, 1, 0], [0, 0, 1], [1, 0, 0]], (0, 0, 0)),
    'shifted origin': ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (0.5, 0.25, 0.25)),
}


@pytest.mark.parametrize('name', sorted(SETTINGS))
def test_nonstandard_monoclinic_settings(name):
    P, p = SETTINGS[name]
    cif = transformed_cif(text(EX), P, p)
    res = crystal_input(cif)
    assert res.number == 14 and res.transformed
    assert deck_fingerprint(res.text) == cif_fingerprint(text(EX))
    beta = float(res.text.splitlines()[4].split()[3])
    assert 90 <= beta < 135


def test_orthorhombic_and_centred_settings():
    # C 1 2/c 1 <-> I 1 2/a 1 and P 21 21 21 permutations, on generic cells
    for ops, cell, n in (
            (['x,y,z', '-x+1/2,y,-z', '-x,-y,-z', 'x+1/2,-y,z',
              'x+1/2,y+1/2,z+1/2', '-x,y+1/2,-z+1/2', '-x+1/2,-y+1/2,-z+1/2', 'x,-y+1/2,z+1/2'],
             (9.1, 7.3, 12.2, 90, 101.0, 90), 15),
            (['x,y,z', '-x+1/2,-y,z+1/2', '-x,y+1/2,-z+1/2', 'x+1/2,-y+1/2,-z'],
             (6.1, 8.3, 11.2, 90, 90, 90), 19),
            (['x,y,z', '-x,-y+1/2,z+1/2', 'x+1/2,-y,-z+1/2', '-x+1/2,y+1/2,-z', '-x,-y,-z',
              'x,y+1/2,-z+1/2', '-x+1/2,y,z+1/2', 'x+1/2,-y+1/2,z'],     # P c a b (= P b c a)
             (8.1, 9.3, 10.2, 90, 90, 90), 61),
            (['x,y,z', '-x,-y,z+1/2', 'x+1/2,-y+1/2,z', '-x+1/2,y+1/2,z+1/2'],  # P n a 21
             (8.1, 9.3, 10.2, 90, 90, 90), 33),
            (['x,y,z', 'x+1/2,y,-z+1/2', '-x+1/2,y+1/2,z+1/2', '-x,y+1/2,-z'],    # P n 21 a (33)
             (8.1, 10.2, 9.3, 90, 90, 90), 33),
            (['x,y,z', '-x+1/2,y+1/2,-z+1/2', 'x+1/2,-y+1/2,-z', '-x,-y,z+1/2'],   # P 21 21 21,
             (8.1, 10.2, 9.3, 90, 90, 90), 19)):                                   # origin shifted
        frac = np.random.default_rng(n).random((4, 3))
        s = find_setting(ops, cell)
        assert s.number == n
        check_setting(s, ops, frac, orthogonalisation(cell)[0])


def test_rhombohedral_axes_to_hexagonal():
    ops = ['x,y,z', 'z,x,y', 'y,z,x', '-x,-y,-z', '-z,-x,-y', '-y,-z,-x']        # R -3, rhombohedral
    cell = (7.5, 7.5, 7.5, 81.0, 81.0, 81.0)
    s = find_setting(ops, cell)
    assert s.number == 148 and s.symbol == 'R -3:H'
    assert abs(s.cell[0] - s.cell[1]) < 1e-6 and abs(s.cell[5] - 120) < 1e-6
    check_setting(s, ops, np.random.default_rng(3).random((3, 3)), orthogonalisation(cell)[0])


def test_operator_round_trip():
    for s in ('-x+1/2,y,-z+3/4', 'y,x-y,z+1/3', 'x,y,z'):
        assert op_from_string(op_to_string(op_from_string(s))) == op_from_string(s)
    assert len(closure([op_from_string('-x,-y,-z')])) == 2
    assert len(standard_ops(227)) == 192


# ---------------------------------------------------------------- problems

def test_symmetry_copies_dropped():
    doc, blk = read_cif(text(EX))
    loop = doc[blk].loop('_atom_site_label')
    row = loop.rows[0]
    vals = [t.text for t in row]
    st = structure_from_block(doc[blk], blk, [])
    x = -st.frac[0]                                         # image under -x,-y,-z
    for k, v in zip(('_atom_site_fract_x', '_atom_site_fract_y', '_atom_site_fract_z'), x):
        vals[loop.tags.index(k)] = '%.6f' % v
    vals[loop.tags.index('_atom_site_label')] = 'F1X'
    ed = Editor(text(EX))
    ed.insert(loop.end, '\n' + ' '.join(vals))
    res = crystal_input(ed.result())
    assert any('F1X' in w for w in res.warnings)
    assert int(res.text.splitlines()[5]) == st.n


def test_errors():
    doc, blk = read_cif(text(EX))
    occ = doc[blk].loop('_atom_site_label').column('_atom_site_occupancy')[0]
    ed = Editor(text(EX))
    ed.replace(occ, '0.5')
    with pytest.raises(ShadeError, match='partial occupancy'):
        crystal_input(ed.result())


def test_cli_crystal_input(tmp_path):
    from shade_adp.cli import main
    cif = tmp_path / 'ex.cif'
    cif.write_text(transformed_cif(text(EX), *SETTINGS['P 1 21/n 1']), encoding='utf-8')
    assert main(['crystal-input', str(cif), '-q']) == 0
    deck = (tmp_path / 'ex.d12').read_text(encoding='utf-8')
    assert deck.splitlines()[3] == '14'
    assert main(['crystal-input', str(cif), '--crystal', '17', '-o', str(tmp_path / 'c17.d12'), '-q']) == 0
    assert 'POB-TZVP\n' in (tmp_path / 'c17.d12').read_text(encoding='utf-8')
    assert main(['crystal-input', str(tmp_path / 'missing.cif')]) == 1


# ---------------------------------------------------------------- against gemmi (if installed)

COMMON = (1, 2, 4, 5, 7, 9, 13, 14, 15, 18, 19, 29, 33, 43, 56, 60, 61, 62, 76, 88, 89, 92, 115,
          139, 148, 161, 167)


def test_settings_against_gemmi():
    gemmi = pytest.importorskip('gemmi')
    from shade_adp.setting import crystal_system
    from shade_adp.sgtable import STANDARD
    ref_cell = {'triclinic': (7.1, 8.3, 9.7, 78., 84., 71.), 'monoclinic': (7.1, 8.3, 9.7, 90, 104., 90),
                'orthorhombic': (7.1, 8.3, 9.7, 90, 90, 90), 'tetragonal': (7.1, 7.1, 9.7, 90, 90, 90),
                'hexagonal': (7.1, 7.1, 9.7, 90, 90, 120), 'cubic': (7.1, 7.1, 7.1, 90, 90, 90)}
    rng = np.random.default_rng(0)
    for n in range(1, 231):                     # the table is gemmi's reference setting
        sg = gemmi.find_spacegroup_by_number(n)
        if sg.ext == '1':
            sg = gemmi.SpaceGroup(sg.hm + ':2')         # CRYSTAL's convention
        assert standard_ops(n) == {op_from_string(o.triplet()) for o in sg.operations()}
        assert STANDARD[n][0].split(':')[0] == sg.hm
    for sg in gemmi.spacegroup_table():
        if sg.number not in COMMON:
            continue
        A_ref, _ = orthogonalisation(ref_cell[crystal_system(sg.number)])
        bo = sg.basisop
        Q = np.array(bo.rot, float) / bo.DEN
        q = np.array(bo.tran, float) / bo.DEN
        A = A_ref @ np.linalg.inv(Q)
        cell = cell_parameters(A.T @ A)
        ops = [o.triplet() for o in sg.operations()]
        x = (Q @ rng.random((3, 3)).T).T + q
        s = find_setting(ops, cell)
        assert s.number == sg.number, sg.xhm()
        check_setting(s, ops, x, orthogonalisation(cell)[0])


# ---------------------------------------------------------------- round trip with shade-adp crystal

def deck_to_cif(deck, temperature=100.0):
    """A CIF of the structure the deck describes (reference setting, dummy ADPs)."""
    from shade_adp.cifio import ELEMENTS
    lines = deck.splitlines()
    number = int(lines[3])
    vals = [float(v) for v in lines[4].split()]
    assert len(vals) == 4                                   # monoclinic in this test
    cell = (vals[0], vals[1], vals[2], 90.0, vals[3], 90.0)
    n = int(lines[5])
    atoms = [l.split() for l in lines[6:6 + n]]
    out = ['data_deck', '_diffrn_ambient_temperature %g' % temperature]
    out += ['%s %.6f' % (k, v) for k, v in zip(('_cell_length_a', '_cell_length_b', '_cell_length_c',
                                                '_cell_angle_alpha', '_cell_angle_beta',
                                                '_cell_angle_gamma'), cell)]
    out += ['loop_', '_space_group_symop_operation_xyz']
    out += [op_to_string(op) for op in sorted(standard_ops(number))]
    out += ['loop_', '_atom_site_label', '_atom_site_type_symbol', '_atom_site_fract_x',
            '_atom_site_fract_y', '_atom_site_fract_z', '_atom_site_U_iso_or_equiv']
    for a in atoms:
        out.append('%s %s %s %s %s 0.02' % (a[4], ELEMENTS[int(a[0]) - 1], a[1], a[2], a[3]))
    out += ['loop_', '_atom_site_aniso_label'] + ['_atom_site_aniso_U_%s' % k for k in
                                                  ('11', '22', '33', '12', '13', '23')]
    for a in atoms:
        if a[0] != '1':
            out.append('%s 0.02 0.02 0.02 0 0 0' % a[4])
    return '\n'.join(out) + '\n'


@pytest.mark.parametrize('name', ['P 1 21/n 1', 'shifted origin'])
def test_round_trip_through_crystal(name):
    """Non-standard CIF -> deck (standard setting) -> simulated CRYSTAL output of that
    structure -> shade-adp crystal on the original CIF: every atom is matched, and its
    internal tensor has the eigenvalues the simulation put there."""
    import shade_adp.crystal as cr
    from test_crystal import synthetic
    original = transformed_cif(text(EX), *SETTINGS[name])
    deck = crystal_input(original).text
    out, data = synthetic(deck_to_cif(deck), basis=((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    res = cr.internal_from_crystal(out, original)
    doc, blk = read_cif(original)
    st = structure_from_block(doc[blk], blk, [])
    _, N = orthogonalisation(st.cell)
    _, N_deck = orthogonalisation(data['st'].cell)
    from shade_adp.adp import cif_to_cart
    for lab, u in data['expected'].items():
        e_ref = np.linalg.eigvalsh(cif_to_cart(np.asarray(u), N_deck))
        e_got = np.linalg.eigvalsh(cif_to_cart(np.asarray(res.tensors[lab]), N))
        assert np.allclose(e_ref, e_got, rtol=1e-3, atol=1e-7), lab


# ---------------------------------------------------------------- a real CRYSTAL23 run

def test_real_crystal23_run():
    """HCN in I m 2 m: the deck is what was run with CRYSTAL23, and its real output maps
    back onto the non-standard CIF (one linear molecule: 5 modes cut, chain along b)."""
    import os
    import shade_adp
    import shade_adp.crystal as cr
    from shade_adp import examples
    d = os.path.join(os.path.dirname(__file__), 'data', 'crystal23_hcn')
    cif = examples.text('hcn')
    deck = crystal_input(cif).text.splitlines()
    ran = text(os.path.join(d, 'hcn.d12')).splitlines()
    assert deck[1:] == ran[1:]                              # line 0: title with the version
    res = cr.internal_from_crystal(examples.crystal_text('hcn'), cif)
    assert res.n_cut == 5 and res.n_molecules == 1
    assert 'CRYSTAL23' in res.report
    uH = np.array(res.tensors['H1'])
    assert np.allclose(uH, [0.01482, 0.00537, 0.01494, 0, 0, 0], atol=2e-5)   # bond along b
    run = shade_adp.run(res.cif)
    h = run.h_atoms[0]
    assert h.source == 'internal U' and h.model == 'riding'
    assert np.allclose(h.msds, [0.0054, 0.0149, 0.0148], atol=2e-4)
