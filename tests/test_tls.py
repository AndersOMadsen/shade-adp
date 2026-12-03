"""Tests of the TLS engine against the model equations (synthetic data)."""

import numpy as np
import pytest

from shade_adp import tls
from shade_adp.adp import cart_to_cif, cif_to_cart, orthogonalisation, six, sym

CELL = (9.1, 10.3, 7.7, 84.0, 101.0, 95.0)      # triclinic: exercises the frame transforms
O, N = orthogonalisation(CELL)
rng = np.random.default_rng(7)

T0 = sym([0.020, 0.016, 0.024, 0.002, -0.001, 0.003])
L0 = sym([0.0030, 0.0020, 0.0040, 0.0005, -0.0004, 0.0006])          # rad²
S0 = np.array([[0.0010, 0.0003, -0.0002],
               [0.0001, -0.0004, 0.0005],
               [-0.0003, 0.0002, -0.0006]])                          # trace 0


@pytest.fixture
def undamped(monkeypatch):
    monkeypatch.setattr(tls, 'DAMP', 0.0)


def molecule(n=12, scale=3.0):
    cart = rng.normal(size=(n, 3)) * scale + O @ [0.3, 0.4, 0.2]
    frac = (np.linalg.inv(O) @ cart.T).T
    return cart, frac


def synthetic(cart, frac, origin):
    return [dict(name='C%d' % i, frac=f, u=cart_to_cif(tls.u_tls(T0, L0, S0, r - origin), N),
                 su=[0.001] * 6, fit=True) for i, (r, f) in enumerate(zip(cart, frac))]


def test_adp_transforms_round_trip():
    u = [0.03, 0.02, 0.025, 0.004, -0.002, 0.001]
    assert np.allclose(cart_to_cif(cif_to_cart(u, N), N), u)
    O90, N90 = orthogonalisation((5, 6, 7, 90, 90, 90))
    assert np.allclose(O90, np.diag([5, 6, 7])) and np.allclose(N90, np.eye(3))


def test_model_matches_displacement_definition():
    """U from the formula equals <u uᵀ> for u = t + λ × r with the given second moments."""
    r = np.array([1.2, -0.7, 2.1])
    cov = np.zeros((6, 6))                      # joint covariance of (t, λ)
    cov[:3, :3], cov[3:, 3:], cov[3:, :3] = T0, L0, S0
    cov[:3, 3:] = S0.T
    A = np.hstack([np.eye(3), -tls.cross_matrix(r)])     # u = t − r × λ ... = t + λ × r
    assert np.allclose(A @ cov @ A.T, tls.u_tls(T0, L0, S0, r))


def test_recovers_exact_tls(undamped):
    cart, frac = molecule()
    origin = cart.mean(axis=0)
    res = tls.fit(synthetic(cart, frac, origin), CELL)
    assert res.R < 1e-6
    assert np.allclose(res.T, T0, atol=1e-7) and np.allclose(res.L, L0, atol=1e-7)
    assert np.allclose(res.S, S0, atol=1e-7)


def test_prediction_independent_of_origin_and_lattice_translation(undamped):
    cart, frac = molecule()
    atoms = synthetic(cart, frac, cart[0])          # T, L, S given about another point
    atoms.append(dict(name='H1', frac=frac[0] + [0.05, 0.0, 0.02]))
    res = tls.fit(atoms, CELL)
    shifted = [dict(a, frac=np.asarray(a['frac']) + [1, -2, 0]) for a in atoms]
    res2 = tls.fit(shifted, CELL)
    rH = O @ atoms[-1]['frac'] - cart[0]
    assert np.allclose(res.u_calc['H1'], cart_to_cif(tls.u_tls(T0, L0, S0, rH), N), atol=1e-8)
    assert np.allclose(res2.u_calc['H1'], res.u_calc['H1'], atol=1e-8)


def test_attached_rigid_group_amplitude_recovered(undamped):
    cart, frac = molecule(n=14)
    origin = cart.mean(axis=0)
    atoms = synthetic(cart, frac, origin)
    axis = cart[1] - cart[0]
    axis /= np.linalg.norm(axis)
    group = ['C%d' % i for i in range(2, 7)]
    phi2 = 0.012
    for a, r in zip(atoms, cart):
        if a['name'] in group:
            v = np.cross(axis, r - cart[1])
            a['u'] = cart_to_cif(cif_to_cart(a['u'], N) + phi2 * np.outer(v, v), N)
    g = dict(axis_atom1='C0', axis_atom2='C1', affected=group)
    res = tls.fit(atoms, CELL, [g])
    assert res.groups[0].phi2 == pytest.approx(phi2, rel=1e-5)
    assert res.R < 1e-6


def test_default_damping_negligible_for_well_determined_fit(monkeypatch):
    cart, frac = molecule()
    atoms = synthetic(cart, frac, cart.mean(axis=0))
    atoms.append(dict(name='H1', frac=frac[0] + [0.05, 0.0, 0.02]))
    damped = tls.fit(atoms, CELL)
    monkeypatch.setattr(tls, 'DAMP', 0.0)
    exact = tls.fit(atoms, CELL)
    assert damped.rank == damped.n_par and not damped.notes
    for nm in exact.u_calc:
        assert np.abs(damped.u_calc[nm] - exact.u_calc[nm]).max() < 2e-4


def test_unit_weights_and_missing_su():
    cart, frac = molecule()
    atoms = synthetic(cart, frac, cart.mean(axis=0))
    for a in atoms:
        a['su'] = [0.0] * 6
    assert tls.fit(atoms, CELL).weighting == 'unit weights'
    assert tls.fit(synthetic(cart, frac, cart.mean(axis=0)), CELL, unit_weights=True).weighting \
        == 'unit weights'


def test_planar_centrosymmetric_ion_is_damped_and_flagged():
    """3 independent atoms of a planar ion on an inversion centre: not all parameters are
    determined; the result must stay finite and moderate, and be flagged."""
    half = np.array([[0.77, 0.0, 0.0], [1.30, 1.10, 0.0], [1.30, -1.10, 0.0]])
    cart = np.vstack([half, -half])
    frac = (np.linalg.inv(O) @ cart.T).T
    atoms = synthetic(cart, frac, np.zeros(3))
    atoms.append(dict(name='H1', frac=np.linalg.inv(O) @ [2.2, 1.6, 0.0]))
    res = tls.fit(atoms, CELL)
    assert res.rank < res.n_par and res.notes
    assert np.all(np.isfinite(res.u_calc['H1']))
    assert np.abs(res.u_calc['H1']).max() < 0.2
    report = tls.report(res)
    assert 'poorly determined' in report and 'Schomaker & Trueblood (1968)' in report
