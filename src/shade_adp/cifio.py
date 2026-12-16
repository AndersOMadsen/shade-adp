"""
Reading the input CIF into a Structure.

Element assignment, internal atom names, ADPs with standard uncertainties,
symmetry operators, segmented-rigid-body (ARG) entries and SHADE control items.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .cifparse import CifDocument, CifSyntaxError
from .errors import ShadeError
from .internal import harmonic_msd

ELEMENTS = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P',
            'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
            'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru',
            'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce',
            'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf',
            'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn',
            'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm']

U_KEYS = ('_atom_site_aniso_U_11', '_atom_site_aniso_U_22', '_atom_site_aniso_U_33',
          '_atom_site_aniso_U_12', '_atom_site_aniso_U_13', '_atom_site_aniso_U_23')
CELL_KEYS = ('_cell_length_a', '_cell_length_b', '_cell_length_c',
             '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma')
SYMOP_KEYS = ('_space_group_symop_operation_xyz', '_symmetry_equiv_pos_as_xyz')

# SHADE3: internal U tensors as extra columns of the aniso loop (crystal frame, Å²)
UINT_KEYS = ('_atom_site_internal_U_11', '_atom_site_internal_U_22', '_atom_site_internal_U_33',
             '_atom_site_internal_U_12', '_atom_site_internal_U_13', '_atom_site_internal_U_23')

# SHADE3: internal MSDs of single H atoms (bond, out-of-plane, in-plane).
#   New tags: the values mean what the tags say; units from _shade_internal_msd_units.
MSD_TAGS = ('_shade_internal_msd_label', '_shade_internal_msd_bond',
            '_shade_internal_msd_out_of_plane', '_shade_internal_msd_in_plane')
#   Tags of the SHADE3 server.  The server used the 2nd column (named in_plane) as the
#   out-of-plane MSD and the 3rd (named out_of_plane) as in-plane, and its users' CIFs follow
#   that (e.g. CH1a entered as 0.0047 0.0232 0.0146): read in that order, so old CIFs give
#   the same result.  Values > 1 are frequencies in cm^-1.
LEGACY_MSD_TAGS = ('_atom_site_internal_mode_label', '_atom_site_msd_bond_direction',
                   '_atom_site_msd_in_plane', '_atom_site_msd_out_of_plane')


def parse_su(text) -> Tuple[float, float]:
    """'0.0123(4)' -> (0.0123, 0.0004);  '0.5' -> (0.5, 0.0)."""
    s = str(text).strip()
    if s in ('.', '?', ''):
        raise ValueError('missing value')
    if '(' in s:
        val, err = s.split('(', 1)
        err = err.rstrip(')')
        dec = len(val.split('.')[1]) if '.' in val else 0
        return float(val), float(err) * 10.0 ** (-dec)
    return float(s), 0.0


def element_from_type(symbol) -> Optional[str]:
    """Element from an _atom_site_type_symbol ('C', 'O2-', 'Fe3+', 'D'); D/T -> 'H'."""
    m = re.match(r'([A-Za-z]{1,2})', str(symbol).strip())
    if not m:
        return None
    s = m.group(1)
    for cand in (s[0].upper() + s[1:].lower(), s[0].upper()):
        if cand in ('D', 'T'):
            return 'H'
        if cand in ELEMENTS:
            return cand
    return None


def element_from_label(label) -> Optional[str]:
    """Element from the start of an atom label (longest matching symbol; 'D1' -> 'H')."""
    matches = [e for e in ELEMENTS if label.startswith(e)]
    if not matches:
        return 'H' if label[:1] in ('D', 'T') else None
    return max(matches, key=len)


def _yes(value) -> bool:
    return str(value).strip().lower() in ('yes', 'y', 'true', '1')


@dataclass
class Structure:
    """The asymmetric unit as read from the CIF.

    names  : internal names <element><serial> (serial = position in the atom_site loop),
             the convention the H-atom and molecule code rely on
    labels : the CIF's own atom labels (used for output)
    """
    block_name: str
    cell: Tuple[float, ...]
    temperature: Optional[float]
    labels: List[str]
    names: List[str]
    elements: List[str]
    frac: np.ndarray
    uiso: List[Optional[float]]
    u6: List[Optional[np.ndarray]]          # crystal-frame U11 U22 U33 U12 U13 U23
    su6: List[Optional[np.ndarray]]
    symops: List[str]
    args: List[dict] = field(default_factory=list)
    riding_requested: bool = False
    rigid_bodies: str = 'molecules'
    unit_weights: bool = True
    # SHADE3 input
    user_msds: Dict[int, List[float]] = field(default_factory=dict)  # H index -> [bond, oop, inplane] Å²
    u_int6: List[Optional[np.ndarray]] = field(default_factory=list)  # internal U, crystal frame
    subtract_internal: bool = True       # subtract internal U from non-H ADPs before the TLS fit

    @property
    def has_internal_tensors(self):
        return any(u is not None for u in self.u_int6)

    @property
    def n(self):
        return len(self.labels)

    def is_h(self, i):
        return self.elements[i] == 'H'

    def index_of_label(self) -> Dict[str, int]:
        return {lab: i for i, lab in enumerate(self.labels)}



def load_text(source) -> str:
    """CIF text from a path, a CIF text (str) or bytes."""
    if isinstance(source, bytes):
        return source.decode('utf-8', errors='replace')
    if isinstance(source, str) and os.path.exists(source):
        with open(source, encoding='utf-8', errors='replace') as fh:
            return fh.read()
    if isinstance(source, str) and 'data_' in source:
        return source
    raise ShadeError('File not found: %s' % source)


def read_cif(source, block: Optional[str] = None):
    """
    Parse a CIF (path, text or bytes).  Returns (CifDocument, block_name); the default
    block is the first one with atom sites.
    """
    text = load_text(source)
    try:
        doc = CifDocument(text)
    except CifSyntaxError as exc:
        raise ShadeError('The CIF could not be read: %s. Please check that the file conforms '
                         'to the CIF standard.' % exc)
    keys = doc.keys()
    if not keys:
        raise ShadeError('The CIF contains no data block.')
    if block is None:
        cand = [k for k in keys if '_atom_site_label' in doc[k]]
        if not cand:
            raise ShadeError('No data block with _atom_site_label found.')
        return doc, cand[0]
    match = [k for k in keys if k.lower() == block.lower()]
    if not match:
        raise ShadeError('Data block %r not found; available: %s' % (block, ', '.join(keys)))
    return doc, match[0]


def structure_from_block(b, block_name: str, warnings: List[str]) -> Structure:
    for key in CELL_KEYS + ('_atom_site_label', '_atom_site_fract_x', '_atom_site_fract_y',
                            '_atom_site_fract_z'):
        if key not in b:
            raise ShadeError('Mandatory CIF item %s is missing.' % key)
    cell = tuple(parse_su(b[k])[0] for k in CELL_KEYS)

    temperature = None
    if '_diffrn_ambient_temperature' in b:
        try:
            temperature = parse_su(b['_diffrn_ambient_temperature'])[0]
        except ValueError:
            pass
    if temperature is None:
        warnings.append('No _diffrn_ambient_temperature given; it is only used in the TLS report.')

    labels = [str(x) for x in b['_atom_site_label']]
    types = [str(x) for x in b['_atom_site_type_symbol']] if '_atom_site_type_symbol' in b \
        else [None] * len(labels)
    elements, names = [], []
    for i, (lab, typ) in enumerate(zip(labels, types)):
        el = element_from_type(typ) if typ not in (None, '?', '.') else None
        if el is None:
            el = element_from_label(lab)
        if el is None:
            raise ShadeError('The element of atom %s could not be determined. Give an '
                             '_atom_site_type_symbol, or let the label start with the element.' % lab)
        elements.append(el)
        names.append('%s%d' % (el, i + 1))

    frac = np.array([[parse_su(b[k][i])[0] for k in ('_atom_site_fract_x', '_atom_site_fract_y',
                                                     '_atom_site_fract_z')] for i in range(len(labels))])
    uiso = []
    for i in range(len(labels)):
        try:
            uiso.append(parse_su(b['_atom_site_U_iso_or_equiv'][i])[0])
        except (KeyError, ValueError, IndexError):
            uiso.append(None)

    idx = {lab: i for i, lab in enumerate(labels)}
    u6 = [None] * len(labels)
    su6 = [None] * len(labels)
    if '_atom_site_aniso_label' in b:
        for k in U_KEYS:
            if k not in b:
                raise ShadeError('The anisotropic ADP loop lacks %s.' % k)
        for j, lab in enumerate(b['_atom_site_aniso_label']):
            lab = str(lab)
            if lab not in idx:
                raise ShadeError('Atom %s in the _atom_site_aniso loop is not in the _atom_site loop.' % lab)
            try:
                vals = [parse_su(b[k][j]) for k in U_KEYS]
            except ValueError:
                continue
            u6[idx[lab]] = np.array([v[0] for v in vals])
            su6[idx[lab]] = np.array([v[1] for v in vals])

    nonh_aniso = [i for i in range(len(labels)) if elements[i] != 'H' and u6[i] is not None]
    if not nonh_aniso:
        raise ShadeError('No non-hydrogen atom has anisotropic ADPs; SHADE needs them.')
    no_aniso = [labels[i] for i in range(len(labels)) if elements[i] != 'H' and u6[i] is None]
    if no_aniso:
        warnings.append('Non-H atoms without anisotropic ADPs are left out of the TLS fit: '
                        + ', '.join(no_aniso))

    symops = []
    for key in SYMOP_KEYS:
        if key in b:
            ops = b[key]
            symops = [str(ops)] if isinstance(ops, str) else [str(o) for o in ops]
            break
    if not symops:
        warnings.append('No symmetry operators in the CIF: molecules cannot be completed by '
                        'symmetry, and bonds across the asymmetric unit are not seen.')

    # segmented rigid body (attached rigid groups)
    args = []
    if '_segmented_tls_axis_defining_atoms' in b:
        name_of = dict(zip(labels, names))
        axes = list(b['_segmented_tls_axis_defining_atoms'])
        segs = list(b['_segmented_tls_atoms_in_segment']) if '_segmented_tls_atoms_in_segment' in b \
            else [''] * len(axes)
        for ax, seg in zip(axes, segs):
            try:
                ax_n = [name_of[a] for a in str(ax).split()]
                seg_n = [name_of[a] for a in str(seg).split()]
            except KeyError as exc:
                raise ShadeError('Segmented rigid body: unknown atom %s.' % exc)
            g = dict(axis_atom1=ax_n[0], axis_atom2=ax_n[1], affected=seg_n)
            if len(ax_n) == 5:
                g.update(axis_atom3=ax_n[2], axis_atom4=ax_n[3], axis_atom5=ax_n[4])
            args.append(g)

    u_int6 = _internal_tensors(b, idx, labels)
    user_msds = _user_msds(b, idx, labels, elements, temperature, warnings)
    subtract = not ('_shade_no_int_non-h' in b and _yes(b['_shade_no_int_non-H']))

    riding = '_shade_use_riding_approximation' in b and _yes(b['_shade_use_riding_approximation'])
    rigid = 'molecules'
    if '_shade_rigid_body_model' in b and str(b['_shade_rigid_body_model']).strip().lower() == 'single':
        rigid = 'single'
    # default unit weights; '_shade_tls_weights su' weights the TLS fit by the s.u.
    # (the SHADE server's '_shade_thma_unit_weights yes' is the default now)
    unit_w = str(b.get('_shade_tls_weights', 'unit')).strip().lower() != 'su'

    return Structure(block_name=block_name, cell=cell, temperature=temperature, labels=labels,
                     names=names, elements=elements, frac=frac, uiso=uiso, u6=u6, su6=su6,
                     symops=symops, args=args, riding_requested=riding, rigid_bodies=rigid,
                     unit_weights=unit_w, user_msds=user_msds, u_int6=u_int6,
                     subtract_internal=subtract)


def _internal_tensors(b, idx, labels) -> List[Optional[np.ndarray]]:
    """Internal U tensors from the _atom_site_internal_U_ij columns, matched by label."""
    out: List[Optional[np.ndarray]] = [None] * len(labels)
    present = [k for k in UINT_KEYS if k in b]
    if not present:
        return out
    if len(present) < 6:
        raise ShadeError('Internal ADPs: the aniso loop has only some of the columns %s.'
                         % ', '.join(UINT_KEYS))
    if any(b.loop(k) is not b.loop('_atom_site_aniso_label') for k in UINT_KEYS):
        raise ShadeError('Internal ADPs: the _atom_site_internal_U_ij items must be columns of '
                         'the _atom_site_aniso loop.')
    for j, lab in enumerate(b['_atom_site_aniso_label']):
        try:
            out[idx[str(lab)]] = np.array([parse_su(b[k][j])[0] for k in UINT_KEYS])
        except ValueError:          # '?' or '.': no internal tensor for this atom
            pass
    return out


def _user_msds(b, idx, labels, elements, temperature, warnings) -> Dict[int, List[float]]:
    """Internal MSDs of individual H atoms: {atom index: [bond, out-of-plane, in-plane]} in Å²."""
    if MSD_TAGS[0] in b:
        tags, legacy = MSD_TAGS, False
    elif LEGACY_MSD_TAGS[0] in b:
        tags, legacy = LEGACY_MSD_TAGS, True
    else:
        return {}
    for t in tags[1:]:
        if t not in b:
            raise ShadeError('Internal MSDs: %s is missing.' % t)
    units = str(b.get('_shade_internal_msd_units', 'A^2')).strip().lower()
    if not legacy and units not in ('a^2', 'a2', 'cm-1', 'cm^-1'):
        raise ShadeError("_shade_internal_msd_units must be 'A^2' or 'cm-1', not %r." % units)
    freq_units = not legacy and units.startswith('cm')

    out: Dict[int, List[float]] = {}
    converted = []
    for j, lab in enumerate(b[tags[0]]):
        lab = str(lab)
        if lab not in idx:
            raise ShadeError('Internal MSDs given for %s, which is not in the _atom_site loop.' % lab)
        i = idx[lab]
        if elements[i] != 'H':
            raise ShadeError('Internal MSDs given for %s, which is not an H atom.' % lab)
        vals = []
        for t in tags[1:]:
            try:
                v = parse_su(b[t][j])[0]
            except ValueError:
                raise ShadeError('Internal MSDs of %s: %s is not a number.' % (lab, t))
            if freq_units or (legacy and v > 1.0):
                if temperature is None:
                    raise ShadeError('Internal motion of %s is given as frequencies; converting them '
                                     'needs _diffrn_ambient_temperature.' % lab)
                converted.append('%s %g cm-1 -> %.5f' % (lab, v, harmonic_msd(v, temperature)))
                v = harmonic_msd(v, temperature)
            elif v <= 0:
                raise ShadeError('Internal MSDs of %s must be positive.' % lab)
            vals.append(v)
        out[i] = vals
    if converted:
        warnings.append('Internal H motion given as frequencies, converted to MSDs (Å², harmonic, '
                        'reduced mass 1 amu, T = %g K): %s' % (temperature, '; '.join(converted)))
    return out
