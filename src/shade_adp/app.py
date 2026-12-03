"""
Streamlit app for SHADE.

Runs unchanged
  - locally:          shade-adp-gui   (or: streamlit run <this package>/_streamlit_entry.py)
  - in the browser:   stlite (Pyodide), see web/index.html — the CIF never leaves the computer.
"""

import os
import sys

import streamlit as st

import shade_adp
from shade_adp.cifio import read_cif
from shade_adp import examples
from shade_adp.errors import ShadeError

IN_BROWSER = sys.platform == 'emscripten'

CITATION = """
**Please cite**

- A. Ø. Madsen (2006). SHADE web server for estimation of hydrogen anisotropic
  displacement parameters. *J. Appl. Cryst.* **39**, 757–758.
- P. Munshi, A. Ø. Madsen, M. A. Spackman, S. Larsen & R. Destro (2008). Estimated H-atom
  anisotropic displacement parameters: a comparison between different methods and with
  neutron diffraction results. *Acta Cryst.* A**64**, 465–475.
"""

METHOD = """
SHADE estimates anisotropic displacement parameters (ADPs) for hydrogen atoms as the sum of

1. the **rigid-body motion** at the H position, from a TLS fit to the ADPs of the non-H
   atoms. Each molecule gets its own TLS fit; molecules on special positions are first
   completed by symmetry. Molecules with fewer than 5 anisotropic non-H atoms (water,
   small ions) use the **riding model** instead (the ADP of the atom the H is bound to);
2. **internal H-atom vibrations** along the X–H bond, out of plane and in plane, taken
   from neutron diffraction statistics for each H type (the SHADE2 library).

A TLS R above 0.15 suggests that the molecule is not entirely rigid; consider a
segmented model (attached rigid groups, `_segmented_tls_axis_defining_atoms` in the CIF).
"""


def _status(body):
    if body.riding:
        return 'riding model (too few atoms for TLS)'
    if body.R >= shade_adp.api.R_BAD:
        return 'very high R: molecule probably not rigid'
    if body.R > shade_adp.api.R_WARN:
        return 'high R: consider attached rigid groups'
    return 'OK'


def _settings_text(opts, res):
    if opts['riding']:
        parts = ['riding model for all H atoms']
    else:
        parts = ['one TLS fit for the whole asymmetric unit' if opts['rigid_bodies'] == 'single'
                 else 'one TLS fit per molecule',
                 'unit weights' if opts['unit_weights'] else 'weights 1/s.u.']
    parts.append('library ' + res.library_name)
    return '; '.join(parts) + '.'


def _single_complete_molecule(res):
    return (len(res.bodies) == 1 and not res.bodies[0].riding
            and not res.bodies[0].n_generated)


def _model_note(opts, res, cif_text, block):
    """Explain when the two rigid-body models give the same result."""
    if opts['riding']:
        return None
    if opts['rigid_bodies'] == 'molecules':
        same = _single_complete_molecule(res)
    else:
        try:
            per_mol = shade_adp.run(cif_text, block=block, **dict(opts, rigid_bodies='molecules'))
        except ShadeError:
            return None
        same = _single_complete_molecule(per_mol)
    if same:
        return ('The asymmetric unit is one complete molecule, so both rigid-body models give '
                'the same result.')
    return None


def _example_picker():
    """'No CIF at hand?' selector; returns an example key or None."""
    keys = list(examples.EXAMPLES)
    choice = st.selectbox('No CIF at hand? Try an example structure',
                          [None] + keys, key='example',
                          format_func=lambda k: '—' if k is None else examples.EXAMPLES[k]['title'])
    if choice:
        ex = examples.EXAMPLES[choice]
        st.caption('%s  Source: %s (Crystallography Open Database, public domain).'
                   % (ex['description'], ex['reference']))
    return choice


def _sidebar():
    st.sidebar.header('Options')
    model = st.sidebar.radio(
        'Rigid-body model',
        ['One TLS fit per molecule (recommended)', 'One TLS fit for the whole asymmetric unit'],
        help='Per molecule: each molecule (completed by symmetry) is its own rigid body. '
             'The second option reproduces the original SHADE server.')
    riding = st.sidebar.checkbox('Riding model for all H atoms', value=False,
                                 help='Skip the TLS analysis; each H follows the atom it is bound to.')
    su_w = st.sidebar.checkbox('Weight the TLS fit by the s.u. of the ADPs', value=False,
                               help='Default: unit weights, which agreed best with neutron '
                                    'H-atom ADPs (the rigid-body model error is usually much '
                                    'larger than the s.u.).')
    lib_file = st.sidebar.file_uploader(
        'Internal-motion library (optional JSON)', type=['json'],
        help='{"CH1a": [bond, out-of-plane, in-plane], ...} in Å²; types not given keep SHADE2 values.')
    st.sidebar.divider()
    st.sidebar.markdown(CITATION)
    st.sidebar.caption('shade-adp %s' % shade_adp.__version__)
    library = None
    if lib_file is not None:
        import json
        try:
            library = json.loads(lib_file.getvalue().decode('utf-8'))
        except ValueError as exc:
            st.sidebar.error('Could not read the library file: %s' % exc)
    return dict(rigid_bodies='single' if model.startswith('One TLS fit for the whole') else 'molecules',
                riding=riding, unit_weights=not su_w, library=library)


def _results(res, stem):
    for w in res.warnings:
        st.warning(w)

    st.subheader('Download')
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button('CIF with H ADPs', res.total_cif, file_name=stem + '_shade.cif',
                       mime='chemical/x-cif', type='primary', width='stretch')
    c2.download_button('Internal parts only', res.internal_cif, file_name=stem + '_shade_internal.cif',
                       mime='chemical/x-cif', width='stretch')
    c3.download_button('MoPro FIXUIJ', res.mopro, file_name=stem + '_shade_mopro.txt',
                       mime='text/plain', width='stretch')
    c4.download_button('Report', res.summary() + '\n' + res.tls_report,
                       file_name=stem + '_shade_tls.txt', mime='text/plain', width='stretch')

    if res.bodies:
        st.subheader('Rigid bodies')
        st.dataframe([{
            'Body': b.index,
            'TLS R': b.R,
            'Assessment': _status(b),
            'Atoms in molecule': b.n_atoms,
            'Generated by symmetry': b.n_generated,
            'Non-H atoms in fit': b.n_fit,
            'Atoms (asymmetric unit)': ' '.join(b.atoms),
        } for b in res.bodies], hide_index=True, width='stretch',
            column_config={'TLS R': st.column_config.NumberColumn(format='%.4f'),
                           'Atoms (asymmetric unit)': st.column_config.TextColumn(width='large')})

    st.subheader('Hydrogen atoms')
    st.caption('Internal mean-square displacements (MSD) and the resulting U, crystal frame, in Å².')
    u_names = ('U11', 'U22', 'U33', 'U12', 'U13', 'U23')
    rows = []
    for h in res.h_atoms:
        r = {'H': h.label, 'Bound to': h.bound, 'Type': h.htype, 'Plane atom': h.plane_atom,
             'Model': h.model, 'Body': h.body,
             'MSD bond': h.msds[0], 'MSD out-of-plane': h.msds[1], 'MSD in-plane': h.msds[2]}
        r.update(dict(zip(u_names, h.u_total)))
        r['Note'] = h.note
        rows.append(r)
    fmt = {k: st.column_config.NumberColumn(format='%.4f')
           for k in ('MSD bond', 'MSD out-of-plane', 'MSD in-plane') + u_names}
    st.dataframe(rows, hide_index=True, width='stretch', column_config=fmt)

    with st.expander('TLS report'):
        st.code(res.tls_report or '(no TLS fit)', language=None)


def main(cif_text=None, cif_name='structure.cif'):
    st.set_page_config(page_title='SHADE – hydrogen ADPs', layout='wide')
    head, pic = st.columns([3, 2], vertical_alignment='center')
    head.title('SHADE')
    head.markdown('Anisotropic displacement parameters for **hydrogen atoms**, from a rigid-body '
                  'analysis of the other atoms plus internal H-atom motion.')
    logo = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'shade.png')
    if os.path.exists(logo):
        pic.image(logo, width=320)
    if IN_BROWSER:
        st.info('This app runs entirely in your web browser. Your CIF is **not uploaded** '
                'anywhere; it never leaves your computer.')
    opts = _sidebar()

    up = st.file_uploader('CIF file', type=['cif'],
                          help='The block needs cell, fractional coordinates, H atoms and '
                               'anisotropic ADPs (with standard uncertainties) of the non-H atoms.')
    if up is not None:
        cif_text, cif_name = up.getvalue().decode('utf-8', errors='replace'), up.name
    elif cif_text is None:
        cif_text = st.session_state.get('cif_text')
        cif_name = st.session_state.get('cif_name', cif_name)
    if up is None and not cif_text:
        ex = _example_picker()
        if ex:
            cif_text, cif_name = examples.text(ex), examples.EXAMPLES[ex]['file']
    if not cif_text:
        with st.expander('How SHADE works', expanded=True):
            st.markdown(METHOD)
        return

    try:
        doc, first = read_cif(cif_text)
        blocks = [k for k in doc.keys() if '_atom_site_label' in doc[k]]
        block = st.selectbox('Data block', blocks) if len(blocks) > 1 else first
        res = shade_adp.run(cif_text, block=block, **opts)
    except ShadeError as exc:
        st.error(str(exc))
        return

    stem = os.path.splitext(os.path.basename(cif_name))[0]
    if len(blocks) > 1:
        stem += '_' + block
    st.success('%d H atoms in data block %s: %d rigid bod%s.'
               % (len(res.h_atoms), res.block, len(res.bodies), 'y' if len(res.bodies) == 1 else 'ies'))
    st.caption('Settings used: ' + _settings_text(opts, res))
    note = _model_note(opts, res, cif_text, block)
    if note:
        st.info(note)
    _results(res, stem)
    with st.expander('How SHADE works'):
        st.markdown(METHOD)
