"""Tests for shade_adp that run anywhere (only repository data)."""

import json
import os

import numpy as np
import pytest

import shade_adp
from shade_adp import ShadeError, examples
from shade_adp.cifio import read_cif, structure_from_block, element_from_type, element_from_label

DATA = os.path.join(os.path.dirname(__file__), 'data')
EX = examples.path('cod_4118219')               # one molecule, CF3 group
EX_ARG = os.path.join(DATA, 'cod_4118219_arg.cif')  # same, CF3 as attached rigid group
SALT = examples.path('cod_2225587')             # cation + anion
REF = json.load(open(os.path.join(DATA, 'reference.json'), encoding='utf-8'))
TOL = 2e-6      # output CIFs are rounded to 6 decimals


def h_u(result):
    return {h.label: np.array(h.u_total) for h in result.h_atoms}


@pytest.mark.parametrize('path,key', [(EX, 'cod_4118219'), (EX_ARG, 'cod_4118219_arg'),
                                      (SALT, 'cod_2225587')])
def test_matches_reference(path, key):
    res = shade_adp.run(path)
    got = h_u(res)
    assert set(got) == set(REF[key])
    for lab, ref in REF[key].items():
        assert np.abs(got[lab] - np.array(ref)).max() < TOL, lab


def test_arg_changes_fit():
    r0 = shade_adp.run(EX)
    r1 = shade_adp.run(EX_ARG)
    assert r0.bodies[0].R == pytest.approx(REF['cod_4118219_R'], abs=1e-6)
    assert r1.bodies[0].R == pytest.approx(REF['cod_4118219_arg_R'], abs=1e-6)
    assert r1.bodies[0].R < r0.bodies[0].R - 0.02   # the CF3 group librates
    line = next(l for l in r1.tls_report.splitlines() if 'axis C2-C1' in l)
    assert 'F1 F2 F3' in line and float(line.split('φ² =')[1].split('(')[0]) > 0.005


def test_salt_gives_two_bodies():
    res = shade_adp.run(SALT)
    assert len(res.bodies) == 2
    assert {h.htype for h in res.h_atoms} >= {'NH1', 'NH2', 'CH1a', 'CH3'}
    assert all(b.R < 0.1 for b in res.bodies)


def test_text_and_bytes_input_equal_path_input():
    text = open(EX, encoding='utf-8').read()
    a, b, c = shade_adp.run(EX), shade_adp.run(text), shade_adp.run(text.encode())
    for r in (b, c):
        for lab, u in h_u(a).items():
            assert np.allclose(h_u(r)[lab], u, atol=1e-12)


def test_output_cif_has_anisotropic_h():
    res = shade_adp.run(EX)
    cf, blk = read_cif(res.total_cif)
    b = cf[blk]
    aniso = [str(x) for x in b['_atom_site_aniso_label']]
    keys = ('_atom_site_aniso_U_11', '_atom_site_aniso_U_22', '_atom_site_aniso_U_33',
            '_atom_site_aniso_U_12', '_atom_site_aniso_U_13', '_atom_site_aniso_U_23')
    for h in res.h_atoms:
        assert aniso.count(h.label) == 1
        j = aniso.index(h.label)
        written = [float(b[k][j]) for k in keys]          # the values in the file itself
        assert np.allclose(written, h.u_total, atol=1e-6), h.label
        assert np.abs(np.array(written) - REF['cod_4118219'][h.label]).max() < TOL
    types = dict(zip(map(str, b['_atom_site_label']), map(str, b['_atom_site_adp_type']))) \
        if '_atom_site_adp_type' in b else \
        dict(zip(map(str, b['_atom_site_label']), map(str, b['_atom_site_thermal_displace_type'])))
    assert all(types[h.label] == 'Uani' for h in res.h_atoms)
    i = res.total_cif.index('data_4118219')
    assert 'estimated with shade-adp' in res.total_cif[:i].rstrip().rsplit('\n', 1)[-1]


def test_rerun_on_own_output_is_idempotent():
    """H atoms already anisotropic in the input are overwritten, not duplicated or kept."""
    first = shade_adp.run(EX)
    second = shade_adp.run(first.total_cif)
    for lab, u in h_u(first).items():
        assert np.abs(h_u(second)[lab] - u).max() < TOL
    cf, blk = read_cif(second.total_cif)
    aniso = [str(x) for x in cf[blk]['_atom_site_aniso_label']]
    assert len(aniso) == len(set(aniso))


def test_internal_plus_external_is_total():
    res = shade_adp.run(EX)
    cf, blk = read_cif(res.internal_cif)
    b = cf[blk]
    lab = list(map(str, b['_atom_site_aniso_label']))
    h = res.h_atoms[0]
    j = lab.index(h.label)
    u_int_cif = [float(b[k][j]) for k in ('_atom_site_aniso_U_11', '_atom_site_aniso_U_22',
                                          '_atom_site_aniso_U_33', '_atom_site_aniso_U_12',
                                          '_atom_site_aniso_U_13', '_atom_site_aniso_U_23')]
    assert np.allclose(u_int_cif, h.u_internal, atol=1e-6)


def test_mopro_lines():
    res = shade_adp.run(EX)
    lines = res.mopro.strip().split('\n')
    assert len(lines) == len(res.h_atoms)
    assert lines[0].split()[0] == 'FIXUIJ' and lines[0].split()[1] == res.h_atoms[0].label


def test_single_body_equals_molecules_for_one_molecule():
    a, b = shade_adp.run(EX), shade_adp.run(EX, rigid_bodies='single')
    for lab, u in h_u(a).items():
        assert np.allclose(h_u(b)[lab], u, atol=1e-12)


def test_riding_option():
    res = shade_adp.run(EX, riding=True)
    assert all(h.model == 'riding' for h in res.h_atoms)
    assert res.bodies == []


def test_library_override_changes_only_that_type():
    base = shade_adp.run(EX)
    lib = {'CH1a': [0.005, 0.030, 0.015]}
    mod = shade_adp.run(EX, library=lib)
    for hb, hm in zip(base.h_atoms, mod.h_atoms):
        if hb.htype == 'CH1a':
            assert hm.msds == [0.005, 0.030, 0.015]
            assert not np.allclose(hb.u_total, hm.u_total)
        else:
            assert np.allclose(hb.u_total, hm.u_total)


def test_h_types_and_summary():
    res = shade_adp.run(EX)
    types = {h.label: h.htype for h in res.h_atoms}
    assert types['H10'] == 'OH1' and types['H1'] == 'CH1a' and types['H3'] == 'CH2'
    assert types['H4'] == 'CH3'
    s = res.summary()
    assert 'body 1' in s and 'H1' in s


def test_errors():
    with pytest.raises(ShadeError):
        shade_adp.run('/no/such/file.cif')
    with pytest.raises(ShadeError):
        shade_adp.run('data_x\n_cell_length_a 5\n')
    text = open(EX, encoding='utf-8').read()
    with pytest.raises(ShadeError):
        shade_adp.run(text, block='not_there')
    with pytest.raises(ShadeError):
        shade_adp.run(EX, rigid_bodies='banana')


def test_element_assignment():
    assert element_from_type('O2-') == 'O'
    assert element_from_type('Fe3+') == 'Fe'
    assert element_from_type('D') == 'H'
    assert element_from_label('Cl12') == 'Cl'
    assert element_from_label('C12') == 'C'
    assert element_from_label('D1') == 'H'
    assert element_from_label('Xx1') is None


def test_symmetry_operators_read():
    w = []
    cf, blk = read_cif(EX)
    st = structure_from_block(cf[blk], blk, w)
    assert len(st.symops) == 4
    assert st.names[0][0] == st.elements[0][0]


def test_unit_weights_default_and_su_option():
    r_unit = shade_adp.run(EX)
    r_su = shade_adp.run(EX, unit_weights=False)
    assert 'unit weights' in r_unit.tls_report and 'weights 1/s.u.' in r_su.tls_report
    assert r_unit.bodies[0].R != pytest.approx(r_su.bodies[0].R, abs=1e-4)
    assert r_unit.bodies[0].gof > 0          # GoF from the s.u. even with unit weights
    text = open(EX, encoding='utf-8').read().rstrip() + '\n_shade_tls_weights su\n'
    assert shade_adp.run(text).bodies[0].R == pytest.approx(r_su.bodies[0].R, abs=1e-12)
