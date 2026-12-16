"""SHADE3 input: user-supplied internal MSDs of H atoms and full internal U tensors."""

import math

import numpy as np
import pytest

import shade_adp
from shade_adp import ShadeError, examples
from shade_adp.adp import cart_to_cif, cif_to_cart, orthogonalisation
from shade_adp.cifio import read_cif, structure_from_block
from shade_adp.internal import harmonic_msd

EX = examples.path('cod_4118219')       # one molecule: CH1a, CH2, CH3, OH1
SALT = examples.path('cod_2225587')     # two bodies: NH1, NH2, CH3
TOL = 2e-6


def text(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def h_u(res):
    return {h.label: np.array(h.u_total) for h in res.h_atoms}


def with_aniso_loop(cif_text, uint=None, extra=''):
    """The CIF with its aniso loop rewritten: every atom gets a row (H: dummy U) and, if
    uint is given, _atom_site_internal_U_ij columns ({label: 6 values}; missing -> '?')."""
    doc, blk = read_cif(cif_text)
    st = structure_from_block(doc[blk], blk, [])
    loop_start = cif_text.rindex('loop_', 0, cif_text.index('_atom_site_aniso_label'))
    loop_end = doc[blk].loop('_atom_site_aniso_label').end
    tags = ['_atom_site_aniso_label'] + ['_atom_site_aniso_U_%s' % k for k in
                                         ('11', '22', '33', '12', '13', '23')]
    if uint is not None:
        tags += ['_atom_site_internal_U_%s' % k for k in ('11', '22', '33', '12', '13', '23')]
    rows = []
    for i, lab in enumerate(st.labels):
        u = st.u6[i] if st.u6[i] is not None else [0.01, 0.01, 0.01, 0.0, 0.0, 0.0]
        row = [lab] + ['%.6f' % v for v in u]
        if uint is not None:
            row += ['%.8f' % v for v in uint[lab]] if lab in uint else ['?'] * 6
        rows.append(' '.join(row))
    loop = 'loop_\n' + '\n'.join(tags) + '\n' + '\n'.join(rows) + '\n' + extra
    return cif_text[:loop_start] + loop + cif_text[loop_end:]


def cell_matrix(cif_text):
    doc, blk = read_cif(cif_text)
    st = structure_from_block(doc[blk], blk, [])
    return st, orthogonalisation(st.cell)[1]


# ---------------------------------------------------------------- physics

def test_harmonic_msd():
    legacy = lambda f, T: 33.69 / f * (0.5 + 1 / (math.exp(f / (0.695 * T)) - 1))
    for f, T in ((3000, 100), (1000, 20), (300, 300)):
        assert harmonic_msd(f, T) == pytest.approx(legacy(f, T), rel=1e-3)
    # high-temperature limit kT / (mu omega^2)
    f, T = 50.0, 2000.0
    kT = 1.380649e-23 * T
    omega = 2 * math.pi * 2.99792458e10 * f
    assert harmonic_msd(f, T) == pytest.approx(kT / (1.66053906660e-27 * omega ** 2) * 1e20, rel=1e-3)
    assert harmonic_msd(1000, 100, reduced_mass=2.0) == pytest.approx(harmonic_msd(1000, 100) / 2)
    with pytest.raises(ValueError):
        harmonic_msd(-10, 100)


# ---------------------------------------------------------------- user MSDs (H atoms)

def _msd_loop(tags, rows, units=None):
    s = ('_shade_internal_msd_units %s\n' % units) if units else ''
    return s + 'loop_\n' + '\n'.join(tags) + '\n' + '\n'.join(' '.join(map(str, r)) for r in rows) + '\n'


NEW = ('_shade_internal_msd_label', '_shade_internal_msd_bond',
       '_shade_internal_msd_out_of_plane', '_shade_internal_msd_in_plane')
LEGACY = ('_atom_site_internal_mode_label', '_atom_site_msd_bond_direction',
          '_atom_site_msd_in_plane', '_atom_site_msd_out_of_plane')


def test_user_msds_equal_to_library_reproduce_library():
    ref = shade_adp.run(EX)
    rows = [(h.label, *h.msds) for h in ref.h_atoms]
    res = shade_adp.run(text(EX) + _msd_loop(NEW, rows))
    assert all(h.source == 'user MSDs' for h in res.h_atoms)
    for lab, u in h_u(ref).items():
        assert np.abs(h_u(res)[lab] - u).max() < 1e-12


def test_user_msds_only_change_their_atom():
    ref = shade_adp.run(EX)
    h0 = ref.h_atoms[0]
    res = shade_adp.run(text(EX) + _msd_loop(NEW, [(h0.label, 0.006, 0.030, 0.020)]))
    by = {h.label: h for h in res.h_atoms}
    assert by[h0.label].msds == [0.006, 0.030, 0.020]
    assert by[h0.label].source == 'user MSDs'
    for h in ref.h_atoms[1:]:
        assert by[h.label].source == 'library'
        assert np.abs(np.array(by[h.label].u_total) - h.u_total).max() < 1e-12
    # trace of the internal part = sum of the three MSDs
    st, N = cell_matrix(text(EX))
    assert np.trace(cif_to_cart(by[h0.label].u_internal, N)) == pytest.approx(0.056)


def test_legacy_tags_keep_the_server_column_order():
    """The SHADE3 server read (bond, in_plane, out_of_plane) as (bond, oop, inplane)."""
    h0 = shade_adp.run(EX).h_atoms[0].label
    new = shade_adp.run(text(EX) + _msd_loop(NEW, [(h0, 0.006, 0.030, 0.020)]))
    old = shade_adp.run(text(EX) + _msd_loop(LEGACY, [(h0, 0.006, 0.030, 0.020)]))
    assert old.h_atoms[0].msds == new.h_atoms[0].msds == [0.006, 0.030, 0.020]


def test_frequencies():
    st, _ = cell_matrix(text(EX))
    T = st.temperature
    h0 = shade_adp.run(EX).h_atoms[0].label
    res = shade_adp.run(text(EX) + _msd_loop(NEW, [(h0, 3000, 800, 1200)], units='cm-1'))
    assert res.h_atoms[0].msds == pytest.approx([harmonic_msd(f, T) for f in (3000, 800, 1200)])
    assert any('frequencies' in w for w in res.warnings)
    # legacy tags: values above 1 are frequencies, the others MSDs
    res = shade_adp.run(text(EX) + _msd_loop(LEGACY, [(h0, 3000, 0.03, 1200)]))
    assert res.h_atoms[0].msds == pytest.approx([harmonic_msd(3000, T), 0.03, harmonic_msd(1200, T)])


def test_user_msd_errors():
    st, _ = cell_matrix(text(EX))
    heavy = next(l for i, l in enumerate(st.labels) if not st.is_h(i))
    h0 = next(l for i, l in enumerate(st.labels) if st.is_h(i))
    for rows in ([('X99', 0.005, 0.02, 0.01)], [(heavy, 0.005, 0.02, 0.01)],
                 [(h0, 0.005, -0.02, 0.01)]):
        with pytest.raises(ShadeError):
            shade_adp.run(text(EX) + _msd_loop(NEW, rows))
    with pytest.raises(ShadeError):
        shade_adp.run(text(EX) + _msd_loop(NEW, [(h0, 1, 2, 3)], units='nm'))
    no_t = '\n'.join(l for l in text(EX).splitlines() if '_diffrn_ambient_temperature' not in l)
    with pytest.raises(ShadeError, match='temperature'):
        shade_adp.run(no_t + '\n' + _msd_loop(NEW, [(h0, 3000, 800, 1200)], units='cm-1'))


# ---------------------------------------------------------------- internal U tensors

def _library_internal(path):
    return {h.label: h.u_internal for h in shade_adp.run(path).h_atoms}


@pytest.mark.parametrize('path', [EX, SALT])
def test_h_tensors_from_library_and_zero_heavy_reproduce_shade2(path):
    """Internal U of H = the library's tensor, of non-H = 0: same result as SHADE2."""
    ref = shade_adp.run(path)
    st, _ = cell_matrix(text(path))
    uint = {lab: [0.0] * 6 for i, lab in enumerate(st.labels) if not st.is_h(i)}
    uint.update(_library_internal(path))
    res = shade_adp.run(with_aniso_loop(text(path), uint))
    assert res.method == 'SHADE3'
    assert all(h.source == 'internal U' for h in res.h_atoms)
    for lab, u in h_u(ref).items():
        assert np.abs(h_u(res)[lab] - u).max() < 1e-7, lab
    # projected MSDs are the library values
    for h, h_ref in zip(res.h_atoms, ref.h_atoms):
        assert h.msds == pytest.approx(h_ref.msds, abs=1e-7)


def test_subtraction_of_isotropic_internal_part():
    """An isotropic internal U c*I on every non-H atom is absorbed by the T tensor, so the
    external part of each H drops by c*I (exactly, apart from the small TLS damping)."""
    c = 0.002
    path = EX
    st, N = cell_matrix(text(path))
    cI = cart_to_cif(c * np.eye(3), N)
    lib_int = _library_internal(path)
    uint = {lab: list(cI) for i, lab in enumerate(st.labels) if not st.is_h(i)}
    uint.update(lib_int)
    ref = shade_adp.run(path)
    sub = shade_adp.run(with_aniso_loop(text(path), uint))
    add = shade_adp.run(with_aniso_loop(text(path), uint), internal='add')
    assert add.method == 'SHADE2.5'
    for lab, u in h_u(ref).items():
        assert np.abs(h_u(add)[lab] - u).max() < 1e-7                # not subtracted
        assert np.abs(h_u(sub)[lab] - (u - cI)).max() < 2e-5          # subtracted
    # the CIF item gives the same as the option
    via_item = shade_adp.run(with_aniso_loop(text(path), uint, extra="_shade_no_int_non-H yes\n"))
    for lab, u in h_u(add).items():
        assert np.abs(h_u(via_item)[lab] - u).max() < 1e-12


def test_riding_uses_external_part_of_parent():
    path = EX
    st, N = cell_matrix(text(path))
    c = 0.003
    cI = cart_to_cif(c * np.eye(3), N)
    uint = {lab: list(cI) for i, lab in enumerate(st.labels) if not st.is_h(i)}
    uint.update(_library_internal(path))
    ref = shade_adp.run(path, riding=True)
    res = shade_adp.run(with_aniso_loop(text(path), uint), riding=True)
    for lab, u in h_u(ref).items():
        assert np.abs(h_u(res)[lab] - (u - cI)).max() < 1e-7


def test_partial_tensors_fall_back_with_warnings():
    path = EX
    st, _ = cell_matrix(text(path))
    lib_int = _library_internal(path)
    first_h = next(iter(lib_int))
    heavy = [lab for i, lab in enumerate(st.labels) if not st.is_h(i)]
    uint = {lab: [0.0] * 6 for lab in heavy[1:]}        # first heavy atom without tensor
    uint.update({k: v for k, v in lib_int.items() if k != first_h})
    res = shade_adp.run(with_aniso_loop(text(path), uint))
    by = {h.label: h for h in res.h_atoms}
    assert by[first_h].source == 'library'
    assert any(heavy[0] in w and 'unchanged' in w for w in res.warnings)
    assert any(first_h in w and 'library' in w for w in res.warnings)
    ref = h_u(shade_adp.run(path))
    for lab, u in ref.items():           # zero tensors: nothing changes
        assert np.abs(h_u(res)[lab] - u).max() < 1e-7


def test_uint_marker_becomes_uani_and_output_rereads():
    path = EX
    st, _ = cell_matrix(text(path))
    uint = {lab: [0.0] * 6 for i, lab in enumerate(st.labels) if not st.is_h(i)}
    uint.update(_library_internal(path))
    cif = with_aniso_loop(text(path), uint)
    doc, blk = read_cif(cif)
    loop = doc[blk].loop('_atom_site_label')
    key = next(k for k in ('_atom_site_adp_type', '_atom_site_thermal_displace_type') if k in loop.tags)
    col = loop.tags.index(key)
    from shade_adp.cifparse import Editor
    ed = Editor(cif)
    for row in loop.rows:
        ed.replace(row[col], 'Uint')
    cif = ed.result()
    res = shade_adp.run(cif)
    assert 'Uint' not in res.total_cif
    assert 'SHADE3' in res.total_cif.split('data_')[0]
    again = shade_adp.run(res.total_cif)         # internal columns are kept: same answer
    for lab, u in h_u(res).items():
        assert np.abs(h_u(again)[lab] - u).max() < TOL


def test_incomplete_internal_columns_rejected():
    cif = with_aniso_loop(text(EX), {})
    cif = cif.replace('_atom_site_internal_U_23', '_atom_site_other_23')
    with pytest.raises(ShadeError, match='internal'):
        shade_adp.run(cif)


def test_cli_no_subtract(tmp_path):
    from shade_adp.cli import main
    st, N = cell_matrix(text(EX))
    cI = cart_to_cif(0.002 * np.eye(3), N)
    uint = {lab: list(cI) for i, lab in enumerate(st.labels) if not st.is_h(i)}
    uint.update(_library_internal(EX))
    cif = tmp_path / 'sh3.cif'
    cif.write_text(with_aniso_loop(text(EX), uint), encoding='utf-8')
    for opt, mode in (([], 'subtract'), (['--no-subtract'], 'add')):
        assert main([str(cif), '-o', str(tmp_path / mode), '-q'] + opt) == 0
        ref = shade_adp.run(str(cif), internal=mode)
        doc, blk = read_cif(str(tmp_path / mode / 'sh3_shade.cif'))    # H ADPs as written
        written = structure_from_block(doc[blk], blk, [])
        for h in ref.h_atoms:
            assert np.abs(written.u6[written.labels.index(h.label)] - h.u_total).max() < TOL
        assert ('SHADE2.5' in (tmp_path / mode / 'sh3_shade_tls.txt').read_text(encoding='utf-8')) \
            == (mode == 'add')
