"""
Output: the user's CIF with H-atom ADPs set (total or internal part), edited in place,
and MoPro FIXUIJ lines.

Only these entries change: the ADP type of the H atoms in the atom_site loop becomes
'Uani', existing H rows of the aniso loop get new U values, and rows for the other H
atoms are appended to the aniso loop.  A comment line is inserted before the data block.
SHADE3 input marks atoms with the ADP type 'Uint'; that becomes 'Uani' too.
Everything else in the file is kept as it was.
"""

from typing import Dict, Sequence

from .cifio import U_KEYS
from .cifparse import CifDocument, Editor, format_value
from .errors import ShadeError

ADP_TYPE_KEYS = ('_atom_site_adp_type', '_atom_site_thermal_displace_type')


def edited_cif(doc: CifDocument, block_name: str, values: Dict[str, Sequence[float]],
               header_lines=()) -> str:
    """values: {CIF label: U11 U22 U33 U12 U13 U23 (crystal frame)}."""
    blk = doc[block_name]
    ed = Editor(doc.text)

    site = blk.loop('_atom_site_label')
    labels = [t.text for t in site.column('_atom_site_label')]
    for key in ADP_TYPE_KEYS:
        lp = blk.loop(key)
        if lp is site:
            for lab, tok in zip(labels, lp.column(key)):
                # 'Uint' (SHADE3 input marker) is not a valid CIF ADP type: Uani for all
                if (lab in values or tok.text.lower() == 'uint') and tok.text != 'Uani':
                    ed.replace(tok, 'Uani')
            break

    aniso = blk.loop('_atom_site_aniso_label')
    if aniso is None:
        raise ShadeError('The CIF has no _atom_site_aniso loop to write H-atom ADPs into.')
    u_tags = [k.lower() for k in U_KEYS]
    u_cols = [aniso.tags.index(k) for k in u_tags]
    lab_col = aniso.tags.index('_atom_site_aniso_label')
    present = {row[lab_col].text: row for row in aniso.rows}

    new_rows = []
    for lab in labels:                      # atom_site order
        if lab not in values:
            continue
        vals = ['%8.6f' % v for v in values[lab][:6]]
        if lab in present:
            for k, v in zip(u_cols, vals):
                ed.replace(present[lab][k], v.strip())
            continue
        row = []
        for tag in aniso.tags:
            if tag == '_atom_site_aniso_label':
                row.append(format_value(lab))
            elif tag in u_tags:
                row.append(vals[u_tags.index(tag)])
            elif tag == '_atom_site_aniso_type_symbol':
                row.append('H')
            else:
                row.append('?')
        new_rows.append(' '.join(row))
    if new_rows:
        ed.insert(aniso.end, '\n' + '\n'.join(new_rows))

    if header_lines:
        ed.insert(blk.start, ''.join('# %s\n' % h for h in header_lines))
    return ed.result()


def mopro_text(labels_in_order, values: Dict[str, Sequence[float]]) -> str:
    """MoPro constraint lines, as the old CONSTRAIN.txt: FIXUIJ <label> 1 U11 ... U23."""
    out = []
    for lab in labels_in_order:
        if lab in values:
            out.append('FIXUIJ %6s  1' % lab + ''.join('%10.6f ' % v for v in values[lab][:6]))
    return '\n'.join(out) + ('\n' if out else '')
