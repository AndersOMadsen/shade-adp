"""
Input for a CRYSTAL frequency calculation (SHADE3), written from the CIF.

    import shade_adp.crystal_input as ci
    res = ci.crystal_input('structure.cif')
    open('structure.d12', 'w').write(res.text)

The structure is transformed to the setting CRYSTAL uses for its space-group number
(sgtable: ITA standard setting, origin choice 2 where there are two, hexagonal axes for R
groups; established with CRYSTAL23 for all 230 groups) and checked by regenerating the
crystal.  The calculation optimises the atomic
positions with the cell fixed at the experimental one (FREQCALC/PREOPTGEOM/ATOMONLY),
then computes the Gamma-point frequencies; its output is read by shade-adp crystal.
Default level of theory: B3LYP-D3 with CRYSTAL's built-in pob-TZVP-rev2 basis (CRYSTAL23;
pob-TZVP for CRYSTAL17).
"""

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ._version import __version__
from .adp import orthogonalisation
from .cifio import ELEMENTS, read_cif, structure_from_block
from .errors import ShadeError
from .molecules import parse_symop, unique_ops
from .setting import check_setting, crystal_system, find_setting

DEFAULT_FUNCTIONAL = 'B3LYP-D3'
DEFAULT_BASIS = {'23': 'POB-TZVP-REV2', '17': 'POB-TZVP'}
# elements covered by CRYSTAL23's internal basis sets (manual, section 1.2)
_R = lambda a, b: set(range(a, b + 1))
BASIS_Z = {'POB-TZVP': _R(1, 35) | {49, 83}, 'POB-DZVP': _R(1, 35), 'POB-DZVPP': _R(1, 35),
           'POB-DZVP-REV2': _R(1, 35),
           'POB-TZVP-REV2': _R(1, 35) | _R(37, 53) | {55, 56} | _R(72, 84)}
SHRINK_LENGTH = 30.0    # Å: k-mesh so that IS * (shortest cell length) >= this
NUMBER_KEYS = ('_space_group_IT_number', '_symmetry_Int_Tables_number')


@dataclass
class CrystalInput:
    text: str                   # the CRYSTAL input deck (.d12)
    number: int
    symbol: str
    transformed: bool           # False if the CIF already is in the reference setting
    report: str
    warnings: List[str] = field(default_factory=list)


def _cell_line(number, cell):
    a, b, c, al, be, ga = cell
    system = crystal_system(number)
    vals = {'triclinic': (a, b, c, al, be, ga), 'monoclinic': (a, b, c, be),
            'orthorhombic': (a, b, c), 'tetragonal': (a, c), 'hexagonal': (a, c),
            'cubic': (a,)}[system]
    return ' '.join('%.6f' % v if v < 50 else '%.4f' % v for v in vals)


def _unique_atoms(st, O):
    """Indices of the atoms that are not symmetry copies of earlier ones."""
    ops = unique_ops([parse_symop(s) for s in st.symops])
    keep, dropped = [], []
    for i in range(st.n):
        dup = None
        for j in keep:
            if st.elements[j] != st.elements[i]:
                continue
            for R, t in ops:
                d = R @ st.frac[j] + t - st.frac[i]
                d -= np.round(d)
                if np.linalg.norm(O @ d) < 0.1:
                    dup = j
                    break
            if dup is not None:
                break
        if dup is None:
            keep.append(i)
        else:
            dropped.append((st.labels[i], st.labels[dup]))
    return keep, dropped


def crystal_input(cif, block: Optional[str] = None, version: str = '23',
                  functional: Optional[str] = None, basis: Optional[str] = None,
                  shrink: Optional[int] = None) -> CrystalInput:
    """
    cif         path or text of the CIF
    version     '23' or '17' (CRYSTAL version; chooses the default basis set)
    functional  DFT functional keyword (default B3LYP-D3: B3LYP with Grimme's D3)
    basis       name for CRYSTAL's BASISSET keyword (default POB-TZVP-REV2 / POB-TZVP)
    shrink      Monkhorst-Pack shrinking factor (default from the shortest cell length)
    """
    if version not in DEFAULT_BASIS:
        raise ShadeError("CRYSTAL version must be '17' or '23'.")
    warns: List[str] = []
    doc, blk = read_cif(cif, block)
    b = doc[blk]
    st = structure_from_block(b, blk, [])
    if not st.symops:
        raise ShadeError('The CIF has no symmetry operators (_space_group_symop_operation_xyz); '
                         'they are needed to write the CRYSTAL input.')
    if '_atom_site_occupancy' in b:
        part = [st.labels[i] for i, v in enumerate(b['_atom_site_occupancy'])
                if v not in ('.', '?') and abs(float(v.split('(')[0]) - 1.0) > 1e-3]
        if part:
            raise ShadeError('Atoms with partial occupancy (%s): disordered structures cannot be '
                             'calculated with CRYSTAL as they are; resolve the disorder first.'
                             % ', '.join(part[:6]) + (' ...' if len(part) > 6 else ''))
    if '_atom_site_type_symbol' in b and any(re.match(r'(D|T)(?![a-z])', str(t).strip())
                                             for t in b['_atom_site_type_symbol']):
        warns.append('The CIF contains deuterium/tritium: the input uses hydrogen masses; add the '
                     'ISOTOPES keyword to FREQCALC by hand if you want the heavier masses.')

    hint = None
    for k in NUMBER_KEYS:
        if k in b:
            try:
                hint = int(str(b[k]).strip())
            except ValueError:
                pass
            break
    s = find_setting(st.symops, st.cell, hint)
    if hint and s.number != hint:
        warns.append('The CIF gives space group number %d, but its symmetry operators are those of '
                     'number %d (%s); the operators were used.' % (hint, s.number, s.symbol))
    O, _ = orthogonalisation(st.cell)
    keep, dropped = _unique_atoms(st, O)
    if dropped:
        warns.append('Symmetry-equivalent atoms in the CIF left out: %s.'
                     % ', '.join('%s (= %s)' % d for d in dropped))
    frac = st.frac[keep]
    check_setting(s, st.symops, frac, O)
    xn = s.transform(frac)

    zs = [ELEMENTS.index(st.elements[i]) + 1 for i in keep]
    basis = basis or DEFAULT_BASIS[version]
    covered = BASIS_Z.get(basis.upper())
    if covered is not None:
        missing = sorted({st.elements[i] for i in keep if ELEMENTS.index(st.elements[i]) + 1 not in covered})
        if missing:
            warns.append('The %s basis set does not cover %s; choose another basis set (--basis) '
                         'or give one in a BASISSETS.DAT file.' % (basis.upper(), ', '.join(missing)))
    functional = functional or DEFAULT_FUNCTIONAL
    if shrink is None:
        shrink = int(min(8, max(2, math.ceil(SHRINK_LENGTH / min(s.cell[:3])))))

    lab = [st.labels[i] for i in keep]
    lines = ['%s - shade-adp %s crystal-input, %s' % (blk, __version__, s.symbol),
             'CRYSTAL', '0 0 0', '%d' % s.number, _cell_line(s.number, s.cell), '%d' % len(keep)]
    for z, x, l in zip(zs, xn, lab):
        lines.append('%3d %11.7f %11.7f %11.7f   %s' % (z, x[0], x[1], x[2], l))
    # FREQCALC block (PREOPTGEOM sub-block: atomic positions only), then BASISSET, which
    # replaces the END of the geometry block and the basis-set block (CRYSTAL23 manual 1.2)
    lines += ['FREQCALC', 'PREOPTGEOM', 'ATOMONLY', 'END', 'END',
              'BASISSET', basis.upper(),
              'DFT', functional.upper(), 'XLGRID', 'END',
              'SHRINK', '%d %d' % (shrink, shrink),
              'TOLINTEG', '8 8 8 8 16',
              'TOLDEE', '10',
              'END']
    text = '\n'.join(lines) + '\n'

    rep = ['CRYSTAL input from %s (shade-adp %s)' % (blk, __version__),
           '  space group     %d  %s%s' % (s.number, s.symbol,
                                          '' if s.identity else '  (CIF setting transformed)'),
           '  cell            %s' % ' '.join('%.4f' % c for c in s.cell)]
    if not s.identity:
        rep.append('  new basis       a\' = %s, b\' = %s, c\' = %s;  origin shift %s'
                   % tuple([_vec(s.P[:, i]) for i in range(3)]
                           + ['(%s)' % ', '.join('%g' % v for v in s.p)]))
    rep += ['  atoms           %d (asymmetric unit)' % len(keep),
            '  method          %s / %s (CRYSTAL%s), SHRINK %d' % (functional.upper(), basis.upper(),
                                                                version, shrink),
            '  calculation     positions optimised with the experimental cell fixed, then Gamma-point '
            'frequencies',
            '', 'Run CRYSTAL with this input, then:  shade-adp crystal OUTPUT.out %s --run'
            % ('STRUCTURE.cif')]
    if warns:
        rep.append('')
        rep.extend('Warning: ' + w for w in warns)
    return CrystalInput(text=text, number=s.number, symbol=s.symbol, transformed=not s.identity,
                        report='\n'.join(rep) + '\n', warnings=warns)


def _vec(v):
    from fractions import Fraction
    terms = []
    for c, n in zip(v, 'abc'):
        f = Fraction(float(c)).limit_denominator(12)
        if f:
            mag = '' if abs(f) == 1 else '%s' % abs(f)
            terms.append(('-' if f < 0 else '+') + mag + n)
    return ''.join(terms).lstrip('+')
