"""shade-adp extract: internal H-atom MSDs from a neutron structure."""

import json

import numpy as np
import pytest

import shade_adp
from shade_adp import ShadeError, examples
from shade_adp.cifio import read_cif, structure_from_block
from shade_adp.cifparse import Editor
from shade_adp.extract import MSD_FLOOR, extract
from shade_adp.library import SHADE2
from shade_adp.molecules import parse_symop

EX = examples.path('cod_4118219')       # one molecule: CH1a, CH2, CH3, OH1
SALT = examples.path('cod_2225587')     # two bodies: NH1, NH2, CH3
TOL = 5e-6                              # SHADE output CIFs are written to 6 decimals


def text(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def pseudo_neutron(path, library=None):
    """A 'neutron' CIF whose H ADPs are exactly TLS + library internal motion."""
    return shade_adp.run(path, library=library).total_cif


def moved(cif, op='-x,y+1/2,-z+1/2', prefix='X', reverse=False):
    """The same structure with every atom replaced by its image under op, labels renamed
    and optionally the atom_site rows in reverse order (positions only; for matching tests)."""
    doc, blk = read_cif(cif)
    b = doc[blk]
    R, t = parse_symop(op)
    loop = b.loop('_atom_site_label')
    rows = []
    for row in loop.rows:
        vals = [tok.text for tok in row]
        f = np.array([float(vals[loop.tags.index(k)].split('(')[0])
                      for k in ('_atom_site_fract_x', '_atom_site_fract_y', '_atom_site_fract_z')])
        g = R @ f + t
        for k, v in zip(('_atom_site_fract_x', '_atom_site_fract_y', '_atom_site_fract_z'), g):
            vals[loop.tags.index(k)] = '%.6f' % v
        vals[loop.tags.index('_atom_site_label')] = prefix + vals[loop.tags.index('_atom_site_label')]
        rows.append(' '.join(vals))
    ed = Editor(cif)
    ed.edits.append((loop.rows[0][0].start, loop.end, '\n'.join(reversed(rows) if reverse else rows)))
    aniso = b.loop('_atom_site_aniso_label')
    for row in aniso.rows:
        tok = row[aniso.tags.index('_atom_site_aniso_label')]
        ed.replace(tok, prefix + tok.text)
    return ed.result()


@pytest.mark.parametrize('path', [EX, SALT])
def test_library_values_recovered(path):
    res = extract(pseudo_neutron(path))
    assert res.h_atoms
    for h in res.h_atoms:
        assert np.allclose(h.msds, SHADE2[h.htype], atol=TOL), h.label
        assert h.off_diagonal < TOL
    for t, m in res.library['msds'].items():
        assert np.allclose(m, SHADE2[t], atol=TOL)
    assert sum(res.library['counts'].values()) == len(res.h_atoms)


@pytest.mark.parametrize('path', [EX, SALT])
def test_transfer_reproduces_shade2(path):
    res = extract(pseudo_neutron(path), target=text(path))
    assert all(h.target == h.label for h in res.h_atoms)
    for h in res.h_atoms:
        assert np.allclose(h.target_msds, SHADE2[h.htype], atol=TOL), h.label
    ref = {h.label: np.array(h.u_total) for h in shade_adp.run(path).h_atoms}
    new = shade_adp.run(res.cif)
    assert all(h.source == 'user MSDs' for h in new.h_atoms)
    for h in new.h_atoms:
        assert np.abs(np.array(h.u_total) - ref[h.label]).max() < 2e-5, h.label


@pytest.mark.parametrize('reverse, tol', [(False, TOL), (True, 3e-5)])
def test_transfer_to_moved_relabelled_target(reverse, tol):
    """Target = a symmetry image of the molecule with other labels: the tensors are carried
    through the operator and projected on the target's frames.  With the atom order reversed,
    SHADE picks the other ring neighbour as plane atom of aromatic H; the ring is not exactly
    planar, so the values differ slightly from the library (in the neutron's frame)."""
    target = moved(text(EX), reverse=reverse)
    res = extract(pseudo_neutron(EX), target=target)
    for h in res.h_atoms:
        assert h.target == 'X' + h.label
        assert np.allclose(h.target_msds, SHADE2[h.htype], atol=tol), h.label
    doc, blk = read_cif(res.cif)
    assert sorted(doc[blk]['_shade_internal_msd_label']) == sorted('X' + h.label for h in res.h_atoms)


def test_non_positive_msds_floored():
    zero = {t: [0.0, 0.0, 0.0] for t in SHADE2}
    res = extract(pseudo_neutron(EX, library=zero), target=text(EX))
    assert any('<= 0' in w for w in res.warnings)
    doc, blk = read_cif(res.cif)
    vals = [float(v) for k in ('_shade_internal_msd_bond', '_shade_internal_msd_out_of_plane',
                               '_shade_internal_msd_in_plane') for v in doc[blk][k]]
    assert min(vals) >= MSD_FLOOR
    shade_adp.run(res.cif)          # the written CIF is valid SHADE3 input


def test_errors():
    with pytest.raises(ShadeError, match='anisotropic'):
        extract(EX)                                  # X-ray CIF: H isotropic
    with pytest.raises(ShadeError, match='do not match|not a setting'):
        extract(pseudo_neutron(EX), target=SALT)     # another compound
    res = extract(pseudo_neutron(EX), target=EX)
    with pytest.raises(ShadeError, match='already contains internal MSDs'):
        extract(pseudo_neutron(EX), target=res.cif)
    with pytest.raises(ShadeError, match='already contains'):
        extract(res.cif)


def test_temperature_warning():
    neutron = pseudo_neutron(EX)
    doc, blk = read_cif(neutron)
    T = float(doc[blk]['_diffrn_ambient_temperature'].split('(')[0])
    ed = Editor(neutron)
    ed.replace(doc[blk].token('_diffrn_ambient_temperature'), '%g' % (T + 100))
    res = extract(ed.result(), target=EX)
    assert any('temperatures differ' in w for w in res.warnings)


def test_cli_extract(tmp_path):
    from shade_adp.cli import main
    (tmp_path / 'n.cif').write_text(pseudo_neutron(EX), encoding='utf-8')
    (tmp_path / 'x.cif').write_text(text(EX), encoding='utf-8')
    assert main(['extract', str(tmp_path / 'n.cif'), '--to', str(tmp_path / 'x.cif'), '--run', '-q']) == 0
    lib = json.loads((tmp_path / 'n_msds.json').read_text(encoding='utf-8'))
    assert set(lib['msds']) == {'CH1a', 'CH2', 'CH3', 'OH1'}
    assert (tmp_path / 'x_internal.cif').exists()
    assert (tmp_path / 'x_internal_shade.cif').exists()
    # the library route
    assert main([str(tmp_path / 'x.cif'), '--library', str(tmp_path / 'n_msds.json'), '-q']) == 0
    assert main(['extract', str(tmp_path / 'n.cif'), '--run']) == 1      # --run needs --to
