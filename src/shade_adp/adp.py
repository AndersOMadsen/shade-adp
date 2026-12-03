"""
Cell geometry and transformations of anisotropic displacement parameters.

Conventions
  x_cart = O · x_frac                        (a along x, b in the xy plane)
  U_cart = N · U_cif · Nᵀ,   N = O · diag(a*, b*, c*)
where U_cif holds the CIF components U11 U22 U33 U12 U13 U23 (the U^ij of
Grosse-Kunstleve & Adams 2002, J. Appl. Cryst. 35, 477).  Six-component vectors are
always ordered 11 22 33 12 13 23.
"""

import math

import numpy as np

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def orthogonalisation(cell):
    """O (fractional -> Cartesian, Å) and N (CIF U -> Cartesian U) for a b c α β γ."""
    a, b, c, al, be, ga = (float(v) for v in cell)
    ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
    sg = math.sin(math.radians(ga))
    v = math.sqrt(max(0.0, 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg))
    O = np.array([[a, b * cg, c * cb],
                  [0.0, b * sg, c * (ca - cb * cg) / sg],
                  [0.0, 0.0, c * v / sg]])
    recip = np.linalg.norm(np.linalg.inv(O), axis=1)       # a*, b*, c*
    return O, O @ np.diag(recip)


def sym(u6):
    """Six components -> symmetric 3×3 matrix."""
    u = np.asarray(u6, float)
    return np.array([[u[0], u[3], u[4]],
                     [u[3], u[1], u[5]],
                     [u[4], u[5], u[2]]])


def six(U):
    """Symmetric 3×3 matrix -> six components."""
    return np.array([U[i, j] for i, j in PAIRS])


def cif_to_cart(u6, N):
    """CIF U (six components) -> Cartesian 3×3."""
    return N @ sym(u6) @ N.T


def cart_to_cif(U, N):
    """Cartesian 3×3 -> CIF U (six components)."""
    Ni = np.linalg.inv(N)
    return six(Ni @ U @ Ni.T)


def cart_to_cif_matrix(N):
    """6×6 matrix M with u_cif = M · six(U_cart)."""
    M = np.zeros((6, 6))
    for k in range(6):
        e = np.zeros(6)
        e[k] = 1.0
        M[:, k] = cart_to_cif(sym(e), N)
    return M
