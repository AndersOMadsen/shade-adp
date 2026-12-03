#!/usr/bin/env python3
"""
molecules.py  –  Molecule-aware rigid-body (TLS) analysis for SHADE.

The asymmetric unit of a crystal structure need not contain whole molecules
(molecules on special positions) and may contain several independent molecules
or ions (salts, solvates, Z' > 1).  A TLS model describes ONE rigid molecule, so
this module

  1. splits the asymmetric unit into covalently bonded molecules, completing
     each molecule with symmetry-generated copies (ADPs and their standard
     uncertainties rotated accordingly), and
  2. fits one TLS model per molecule (tls.fit), then maps the
     TLS-predicted U back to every atom of the asymmetric unit.

Molecules with fewer than MIN_TLS_ATOMS anisotropic non-H atoms (water, NH4+, ...)
are not fitted; their H atoms are treated with the riding approximation by SHADE.
Polymeric (infinitely bonded) structures are not completed: their asymmetric-unit
fragment is used as is, with a warning.

Input: a dict with title, temperature, cell, atoms, args, unit_weights, plus
    symmetry:      [ 'x,y,z', '-x,y+1/2,-z+1/2', ... ]      (optional)
    rigid_bodies:  molecules | single                       (default molecules)
'single' reproduces the old behaviour: one TLS fit to all atoms as given.

Also holds the bonding / symmetry helpers shared with hydrogens.py.
"""

import re
import numpy as np

from . import tls
from .adp import cart_to_cif, cif_to_cart, orthogonalisation, six

MIN_TLS_ATOMS = 5           # anisotropic non-H atoms needed for a TLS fit
MAX_MOLECULE_ATOMS = 3000   # guard against runaway growth

# ---------------------------------------------------------------------------
# Elements, bonding and symmetry (shared with hydrogens.py)
# ---------------------------------------------------------------------------

# Covalent radii (Å; Cordero et al. 2008, Dalton Trans. 2832).  Two atoms are bonded
# when d < r1 + r2 + BOND_TOL.
COV_R = {'H': 0.31, 'Li': 1.28, 'Be': 0.96, 'B': 0.84, 'C': 0.76, 'N': 0.71, 'O': 0.66,
         'F': 0.57, 'Na': 1.66, 'Mg': 1.41, 'Al': 1.21, 'Si': 1.11, 'P': 1.07, 'S': 1.05,
         'Cl': 1.02, 'K': 2.03, 'Ca': 1.76, 'Sc': 1.70, 'Ti': 1.60, 'V': 1.53, 'Cr': 1.39,
         'Mn': 1.39, 'Fe': 1.32, 'Co': 1.26, 'Ni': 1.24, 'Cu': 1.32, 'Zn': 1.22, 'Ga': 1.22,
         'Ge': 1.20, 'As': 1.19, 'Se': 1.20, 'Br': 1.20, 'Rb': 2.20, 'Sr': 1.95, 'Y': 1.90,
         'Zr': 1.75, 'Nb': 1.64, 'Mo': 1.54, 'Tc': 1.47, 'Ru': 1.46, 'Rh': 1.42, 'Pd': 1.39,
         'Ag': 1.45, 'Cd': 1.44, 'In': 1.42, 'Sn': 1.39, 'Sb': 1.39, 'Te': 1.38, 'I': 1.39,
         'Cs': 2.44, 'Ba': 2.15, 'Hf': 1.75, 'Ta': 1.70, 'W': 1.62, 'Re': 1.51, 'Os': 1.44,
         'Ir': 1.41, 'Pt': 1.36, 'Au': 1.36, 'Hg': 1.32, 'Tl': 1.45, 'Pb': 1.46, 'Bi': 1.48}
BOND_TOL = 0.40


def element(label):
    """Element of an internal atom name (<element><serial>, e.g. 'C12', 'Hg3', 'C12_2')."""
    m = re.match(r'([A-Z][a-z]?)', label)
    return m.group(1) if m else label[:1]


def is_h(label):
    return re.match(r'^H\d', label) is not None


def bond_cutoff(el1, el2):
    return COV_R.get(el1, 1.50) + COV_R.get(el2, 1.50) + BOND_TOL


def parse_symop(op):
    """'-x+1/2, y, z-1/2' -> (R, t) acting on fractional coordinates."""
    R = np.zeros((3, 3))
    t = np.zeros(3)
    comps = str(op).replace(' ', '').replace("'", '').replace('"', '').lower().split(',')
    if len(comps) != 3:
        raise ValueError('cannot parse symmetry operator %r' % op)
    for i, comp in enumerate(comps):
        for sign, term in re.findall(r'([+-]?)([^+-]+)', comp):
            v = -1.0 if sign == '-' else 1.0
            if term in ('x', 'y', 'z'):
                R[i, 'xyz'.index(term)] += v
            elif '/' in term:
                a, b = term.split('/')
                t[i] += v * float(a) / float(b)
            else:
                t[i] += v * float(term)
    return R, t


def unique_ops(symops):
    """Identity first, then the other operators (lattice-translation duplicates removed)."""
    ops = [(np.eye(3), np.zeros(3))]
    for R, t in symops or []:
        R, t = np.asarray(R, float), np.asarray(t, float)
        if any(np.allclose(R, R2) and np.allclose((t - t2 + 0.5) % 1.0 - 0.5, 0.0, atol=1e-4)
               for R2, t2 in ops):
            continue
        ops.append((R, t))
    return ops


# ---------------------------------------------------------------------------
# Molecule finding
# ---------------------------------------------------------------------------

def find_molecules(names, frac, O, ops, max_atoms=MAX_MOLECULE_ATOMS):
    """
    Split the atoms (asymmetric unit) into bonded molecules completed by symmetry.

    names : internal atom names;  frac : (n,3) fractional coordinates;  O : frac→Cartesian
    ops   : list of (R, t), identity first (see unique_ops)

    Returns a list of molecules, each a dict
        nodes     : list of dict(frac, aliases=[(atom index, op index), ...])
                    one node per distinct position; aliases are all asymmetric-unit
                    atoms/operators that land on that position (CIFs that already
                    contain symmetry-generated atoms give several aliases)
        polymeric : True if the bonded network is infinite (then not completed)
    """
    n = len(names)
    frac = np.asarray(frac, float)
    els = [element(x) for x in names]
    hyd = [is_h(x) for x in names]
    imgs = np.array([[R @ frac[i] + t for i in range(n)] for (R, t) in ops])   # (nops, n, 3)
    assigned = np.zeros(n, bool)
    molecules = []

    def grow(start, use_symmetry):
        nodes = [dict(frac=frac[start].copy(), aliases=[(start, 0)])]
        queue, polymeric = [0], False
        op_range = range(len(ops)) if use_symmetry else range(1)
        while queue and not polymeric:
            a = nodes[queue.pop()]
            ia = a['aliases'][0][0]
            for k in op_range:
                d = imgs[k] - a['frac']
                if use_symmetry:
                    d = d - np.round(d)
                pos_all = a['frac'] + d
                dist = np.linalg.norm(d @ O.T, axis=1)
                for i in np.nonzero(dist < 3.5)[0]:
                    if dist[i] < 1e-3 or (hyd[i] and hyd[ia]):
                        continue
                    if dist[i] >= bond_cutoff(els[ia], els[i]):
                        continue
                    pos = pos_all[i]
                    hit = None
                    for nd in nodes:
                        if np.linalg.norm((nd['frac'] - pos) @ O.T) < 0.05:
                            hit = nd
                            break
                    if hit is not None:
                        if (i, k) not in hit['aliases']:
                            hit['aliases'].append((i, k))
                        continue
                    # same atom reappearing at a lattice-translated position → infinite network
                    for nd in nodes:
                        for (j, _) in nd['aliases']:
                            if j == i:
                                diff = nd['frac'] - pos
                                if np.allclose(diff, np.round(diff), atol=1e-3):
                                    polymeric = True
                    if polymeric:
                        break
                    nodes.append(dict(frac=pos.copy(), aliases=[(i, k)]))
                    queue.append(len(nodes) - 1)
                    if len(nodes) > max_atoms:
                        polymeric = True
                        break
                if polymeric:
                    break
        return nodes, polymeric

    for start in range(n):
        if assigned[start]:
            continue
        nodes, polymeric = grow(start, use_symmetry=len(ops) > 1)
        if polymeric:
            nodes, _ = grow(start, use_symmetry=False)
        # also record identity aliases of asymmetric-unit atoms that coincide with
        # generated positions, up to a lattice translation (CIFs that already contain
        # symmetry copies).  A lattice translation leaves U unchanged.
        for i in range(n):
            if assigned[i]:
                continue
            for nd in nodes:
                if (i, 0) not in nd['aliases']:
                    dd = frac[i] - nd['frac']
                    if np.linalg.norm((dd - np.round(dd)) @ O.T) < 0.05:
                        nd['aliases'].append((i, 0))
        for nd in nodes:
            for (i, _) in nd['aliases']:
                assigned[i] = True
        molecules.append(dict(nodes=nodes, polymeric=polymeric))
    return molecules


# ---------------------------------------------------------------------------
# U-tensor transformation under a symmetry operator
# ---------------------------------------------------------------------------

def _cart_rotation(R, O):
    return O @ R @ np.linalg.inv(O)


def _u_transform_matrix(Rc, N):
    """6×6 matrix J with u6_cryst' = J · u6_cryst for U_cart' = Rc U_cart Rc^T."""
    J = np.zeros((6, 6))
    for m in range(6):
        e = np.zeros(6)
        e[m] = 1.0
        J[:, m] = cart_to_cif(Rc @ cif_to_cart(e, N) @ Rc.T, N)
    # remove floating-point noise: symmetry operators map U components onto (signed,
    # sometimes combined) components exactly.  Without this, a zero s.u. (component
    # fixed by site symmetry) can become ~1e-20 and get a weight of ~1e40 in the TLS fit.
    J[np.abs(J) < 1e-9] = 0.0
    return J


def _propagate_esd(J, e):
    """s.u. of J·u from s.u. of u (covariances neglected); tiny values -> 0 (unit weight)."""
    e2 = np.sqrt((J ** 2) @ (np.asarray(e, float) ** 2))
    e2[e2 < 1e-7] = 0.0
    return e2


# ---------------------------------------------------------------------------
# Per-molecule TLS
# ---------------------------------------------------------------------------

def run(data):
    """
    Molecule-aware TLS.  data: see the module docstring.

    Returns dict(bodies=[...], atoms={asym name: dict(body, ucalc_cryst_6 or None)}, ...)
    where each body has: index, names (asymmetric-unit atoms), n_nodes, n_generated,
    n_fit, polymeric, riding (bool), res (tls.TLSResult or None), note.
    """
    cell = data['cell']
    a, b, c = float(cell['a']), float(cell['b']), float(cell['c'])
    al, be, ga = (float(cell.get(k, 90.0)) for k in ('alpha', 'beta', 'gamma'))
    O, N = orthogonalisation((a, b, c, al, be, ga))

    atoms = data['atoms']
    names = [str(x['name']) for x in atoms]
    labels = [str(x.get('label', x['name'])) for x in atoms]
    idx = {nm: i for i, nm in enumerate(names)}
    frac = np.array([[float(x['x']), float(x['y']), float(x['z'])] for x in atoms])

    mode = str(data.get('rigid_bodies', 'molecules')).lower()
    symops = [parse_symop(s) for s in data.get('symmetry', [])]
    ops = unique_ops(symops)

    if mode == 'single':
        molecules = [dict(nodes=[dict(frac=frac[i].copy(), aliases=[(i, 0)]) for i in range(len(names))],
                          polymeric=False)]
    else:
        molecules = find_molecules(names, frac, O, ops)

    def anisotropic_nonH(i):
        x = atoms[i]
        u = x.get('uij', [0.0] * 6)
        return (not is_h(names[i])) and float(x.get('weight', 1.0)) > 0 and float(u[1]) != 0.0

    bodies, per_atom = [], {}
    for k, mol in enumerate(molecules):
        nodes = mol['nodes']
        # primary alias of each node: an identity alias if possible
        node_names, sub_atoms, home = [], [], {}
        copies, used = {}, set()
        for nd in nodes:
            prim = next((al for al in nd['aliases'] if al[1] == 0), nd['aliases'][0])
            i, op = prim
            if op == 0 and names[i] not in used:
                nm = names[i]
                used.add(nm)
            else:
                copies[names[i]] = copies.get(names[i], 0) + 1
                nm = '%s_%d' % (names[i], copies[names[i]])
            lab = labels[i] if nm == names[i] else '%s_%d' % (labels[i], copies[names[i]])
            node_names.append(nm)
            src = atoms[i]
            u = np.asarray(src.get('uij', [0.02, 0, 0, 0, 0, 0]), float)
            e = np.asarray(src.get('esd', [0.0] * 6), float)
            if op != 0 and anisotropic_nonH(i):
                Rc = _cart_rotation(ops[op][0], O)
                J = _u_transform_matrix(Rc, N)
                u = J @ u
                e = _propagate_esd(J, e)
            entry = dict(name=nm, label=lab, frac=np.array(nd['frac'], float), u=u, su=e, fit=anisotropic_nonH(i))
            sub_atoms.append(entry)
            # every alias of this node is mapped to it (identity aliases preferred)
            for (j, opj) in nd['aliases']:
                if names[j] not in home or (opj == 0 and home[names[j]][1] != 0):
                    home[names[j]] = (nm, opj)

        n_fit = sum(1 for nd in nodes if anisotropic_nonH(next(
            (al for al in nd['aliases'] if al[1] == 0), nd['aliases'][0])[0]))
        body = dict(index=k + 1, names=sorted(home, key=lambda s: idx[s]), n_nodes=len(nodes),
                    n_generated=sum(1 for nm in node_names if '_' in nm), n_fit=n_fit,
                    polymeric=mol['polymeric'], riding=n_fit < MIN_TLS_ATOMS, res=None, note='')
        if mol['polymeric']:
            body['note'] = 'polymeric network: asymmetric-unit fragment used, not completed by symmetry'

        if not body['riding']:
            groups = [g for g in data.get('args', []) or []
                      if str(g['axis_atom1']) in home and home[str(g['axis_atom1'])][1] == 0]
            groups = [dict(g, axis_atom1=home[g['axis_atom1']][0],
                           **{key: home[g[key]][0] for key in
                              ('axis_atom2', 'axis_atom3', 'axis_atom4', 'axis_atom5')
                              if g.get(key) and g[key] in home},
                           affected=[home[x][0] for x in g['affected'] if x in home])
                      for g in groups]
            body['res'] = tls.fit(sub_atoms, (a, b, c, al, be, ga), groups,
                                  unit_weights=bool(data.get('unit_weights')),
                                  title='Rigid body %d' % (k + 1))
            if body['res'].rank < body['res'].n_par:
                body['note'] = '; '.join(x for x in (body['note'], (
                    'TLS model poorly determined (few independent atoms); H ADPs less reliable'))
                    if x)

        for nm_asym, (nm_node, op) in home.items():
            rec = dict(body=k + 1, ucalc_cryst_6=None)
            res = body['res']
            if res is not None:
                if op == 0:
                    rec['ucalc_cryst_6'] = res.u_calc[nm_node]
                else:
                    # node is a symmetry copy of this atom: rotate the prediction back
                    Rc = _cart_rotation(ops[op][0], O)
                    rec['ucalc_cryst_6'] = cart_to_cif(Rc.T @ res.u_calc_cart[nm_node] @ Rc, N)
            per_atom[nm_asym] = rec
        bodies.append(body)

    return dict(bodies=bodies, atoms=per_atom, names=names, labels=dict(zip(names, labels)), frac=frac,
                cell=(a, b, c, al, be, ga), title=data.get('title', ''),
                temperature=float(data.get('temperature', 296.0)), mode=mode)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def report(out):
    lines = ['Rigid-body model: %s' % ('one TLS fit per molecule' if out['mode'] != 'single'
                                        else 'one TLS fit for the whole asymmetric unit')]
    for bd in out['bodies']:
        status = 'riding model (fewer than %d anisotropic non-H atoms)' % MIN_TLS_ATOMS \
            if bd['riding'] else 'TLS R = %.4f' % bd['res'].R
        lines.append('  Rigid body %d: %d atoms (%d symmetry-generated), %d in fit -- %s'
                     % (bd['index'], bd['n_nodes'], bd['n_generated'], bd['n_fit'], status))
        lines.append('      asymmetric-unit atoms: ' + ' '.join(out['labels'].get(n, n) for n in bd['names']))
        if bd['note']:
            lines.append('      NOTE: ' + bd['note'])
    text = '\n'.join(lines) + '\n'
    for bd in out['bodies']:
        if bd['res'] is not None:
            text += '\n' + '-' * 78 + '\n' + tls.report(bd['res'])
    return text
