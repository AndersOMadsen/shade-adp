"""
Streamlit app for SHADE.

Runs unchanged
  - locally:          shade-adp-gui   (or: streamlit run <this package>/_streamlit_entry.py)
  - in the browser:   stlite (Pyodide), see web/index.html — the CIF never leaves the computer.

Two modes: SHADE2 (internal H motion from the library) and SHADE3 (internal motion from a
CRYSTAL frequency calculation: the app writes the CRYSTAL input for the CIF, reads the
output, and runs SHADE with the resulting internal ADPs).
"""

import os
import sys

import streamlit as st

import shade_adp
from shade_adp.cifio import read_cif
from shade_adp import crystal, crystal_input, examples
from shade_adp.errors import ShadeError

IN_BROWSER = sys.platform == 'emscripten'

CITATION = """
**Please cite**

- A. Ø. Madsen (2006). SHADE web server for estimation of hydrogen anisotropic
  displacement parameters. *J. Appl. Cryst.* **39**, 757–758.
- P. Munshi, A. Ø. Madsen, M. A. Spackman, S. Larsen & R. Destro (2008). Estimated H-atom
  anisotropic displacement parameters: a comparison between different methods and with
  neutron diffraction results. *Acta Cryst.* A**64**, 465–475.
- SHADE3: A. Ø. Madsen & A. A. Hoser (2014). SHADE3 server: a streamlined approach to
  estimate H-atom anisotropic displacement parameters using periodic *ab initio*
  calculations or experimental information. *J. Appl. Cryst.* **47**, 2100–2104.
"""

SHADE2 = 'SHADE2: library (neutron statistics)'
SHADE3 = 'SHADE3: CRYSTAL frequency calculation'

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

**SHADE3** replaces the library by the internal motion of your own compound, from a
periodic DFT frequency calculation with CRYSTAL at the Γ point. The lowest modes (6 per
molecule in the cell: the rigid-body motion) are removed, and the others give an internal
ADP for every atom. These are subtracted from the observed non-H ADPs before the TLS fit
and added to the TLS motion at the H positions.
"""

CRYSTAL_HOWTO = """
1. Download the CRYSTAL input for your structure (upload the CIF first). It optimises the
   atomic positions with the cell fixed at the experimental one, then computes the
   frequencies at the Γ point, with B3LYP-D3 / pob-TZVP-rev2. If the CIF is not in
   CRYSTAL's setting of the space group, the input uses a transformed cell; you do not
   need to transform anything back.
2. Run it with CRYSTAL23 or CRYSTAL17, e.g. `crystal < structure.d12 > structure.out`.
   For a molecular crystal this takes hours to days, depending on its size and the
   number of cores.
3. Upload the output here, together with the same CIF.

Command line: `shade-adp crystal-input structure.cif`, then
`shade-adp crystal structure.out structure.cif --run`.
"""


def _status(body):
    if body.riding:
        return 'riding model (too few atoms for TLS)'
    if body.R >= shade_adp.api.R_BAD:
        return 'very high R: molecule probably not rigid'
    if body.R > shade_adp.api.R_WARN:
        return 'high R: consider attached rigid groups'
    return 'OK'


def _settings_text(opts, res, internal=None):
    if opts['riding']:
        parts = ['riding model for all H atoms']
    else:
        parts = ['one TLS fit for the whole asymmetric unit' if opts['rigid_bodies'] == 'single'
                 else 'one TLS fit per molecule',
                 'unit weights' if opts['unit_weights'] else 'weights 1/s.u.']
    if internal is not None:
        parts.append('SHADE3: internal ADPs from CRYSTAL at %g K, %d lowest modes removed%s'
                     % (internal.temperature, internal.n_cut,
                        '' if res.method == 'SHADE3' else ', not subtracted from the non-H atoms'))
    elif res.method != 'SHADE2':
        parts.append('internal ADPs given in the CIF (%s); library %s for H atoms without them'
                     % (res.method, res.library_name))
    else:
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


def _example_picker(shade3):
    """'No CIF at hand?' selector; returns an example key or None.  The SHADE3 test case
    (an example with a CRYSTAL output) is offered only in SHADE3 mode, and first there."""
    keys = [k for k in examples.EXAMPLES if shade3 or not examples.EXAMPLES[k].get('crystal')]
    if shade3:
        keys.sort(key=lambda k: not examples.EXAMPLES[k].get('crystal'))
    choice = st.selectbox('No CIF at hand? Try an example structure',
                          [None] + keys, key='example3' if shade3 else 'example',
                          format_func=lambda k: '—' if k is None else examples.EXAMPLES[k]['title'])
    if choice:
        ex = examples.EXAMPLES[choice]
        src = '' if ex.get('crystal') else ' (Crystallography Open Database, public domain)'
        st.caption('%s  Source: %s%s.' % (ex['description'], ex['reference'], src))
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
        help='{"CH1a": [bond, out-of-plane, in-plane], ...} in Å²; types not given keep SHADE2 '
             'values. Used for H atoms without other internal-motion data.')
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


def _shade3_options():
    """Options of the CRYSTAL route: keyword arguments for internal_from_crystal, the
    internal= option of run, and the CRYSTAL version for the input file."""
    with st.expander('SHADE3 options'):
        T = st.number_input('Temperature (K)', min_value=1.0, max_value=1000.0, value=None,
                            placeholder='from the CIF (_diffrn_ambient_temperature)',
                            help='Temperature at which the internal ADPs are computed from the '
                                 'frequencies. Default: the temperature of the experiment.')
        cut = st.radio('Modes removed as rigid-body motion',
                       ['6 per molecule in the cell (recommended)', 'a given number',
                        'all below a wavenumber'], key='cut')
        kw = dict(temperature=T)
        if cut == 'a given number':
            kw['cut_modes'] = int(st.number_input('Number of lowest modes to remove',
                                                  min_value=3, value=6, step=1))
        elif cut == 'all below a wavenumber':
            kw['cutoff'] = st.number_input('Remove modes below (cm⁻¹)', min_value=1.0,
                                           value=200.0, step=10.0)
        no_sub = st.checkbox('Do not subtract the internal ADPs from the non-H atoms before '
                             'the TLS fit', value=False,
                             help='"SHADE2.5": the TLS fit uses the observed ADPs; the internal '
                                  'motion is only added at the H atoms.')
        version = st.selectbox('CRYSTAL version (for the input file)', ['23', '17'])
    return kw, ('add' if no_sub else None), version


def _crystal_input_download(cif_text, block, stem, version):
    """Offer the CRYSTAL input for the CIF."""
    try:
        ci = crystal_input.crystal_input(cif_text, block=block, version=version)
    except ShadeError as exc:
        st.error('Could not write a CRYSTAL input for this structure: %s' % exc)
        return
    st.download_button('CRYSTAL input (.d12)', ci.text, file_name=stem + '.d12',
                       mime='text/plain', type='primary')
    for w in ci.warnings:
        st.warning(w)
    with st.expander('CRYSTAL input: space-group setting and file'):
        st.code(ci.report, language=None)
        st.code(ci.text, language=None)


def _results(res, stem, internal=None):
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
    if internal is not None:
        st.download_button('CIF with the internal ADPs from CRYSTAL (SHADE3 input)', internal.cif,
                           file_name=stem + '_crystal_internal.cif', mime='chemical/x-cif')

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
             'MSD bond': h.msds[0], 'MSD out-of-plane': h.msds[1], 'MSD in-plane': h.msds[2],
             'Internal motion from': h.source}
        r.update(dict(zip(u_names, h.u_total)))
        r['Note'] = h.note
        rows.append(r)
    fmt = {k: st.column_config.NumberColumn(format='%.4f')
           for k in ('MSD bond', 'MSD out-of-plane', 'MSD in-plane') + u_names}
    st.dataframe(rows, hide_index=True, width='stretch', column_config=fmt)

    if internal is not None:
        with st.expander('Internal ADPs from CRYSTAL'):
            st.code(internal.report, language=None)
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
        st.info('This app runs entirely in your web browser. Your files are **not uploaded** '
                'anywhere; they never leave your computer.')
    opts = _sidebar()
    mode = st.radio('Internal H-atom motion', [SHADE2, SHADE3], key='mode', horizontal=True,
                    help='SHADE2 takes the internal H-atom motion from neutron statistics for each '
                         'H type. SHADE3 computes the internal motion of your compound from a '
                         'periodic DFT frequency calculation with CRYSTAL.')
    shade3 = mode == SHADE3
    kw3, version = {}, '23'
    if shade3:
        kw3, opts['internal'], version = _shade3_options()

    up = st.file_uploader('CIF file', type=['cif'],
                          help='The block needs cell, fractional coordinates, H atoms and '
                               'anisotropic ADPs (with standard uncertainties) of the non-H atoms.')
    if up is not None:
        cif_text, cif_name = up.getvalue().decode('utf-8', errors='replace'), up.name
    elif cif_text is None:
        cif_text = st.session_state.get('cif_text')
        cif_name = st.session_state.get('cif_name', cif_name)
    out_text = None
    if shade3:
        out = st.file_uploader('CRYSTAL frequency output', type=None, key='crystal_file',
                               help='Output of a CRYSTAL17/23 frequency calculation (FREQCALC) '
                                    'of this structure; any file name.')
        out_text = (out.getvalue().decode('utf-8', errors='replace') if out is not None
                    else st.session_state.get('crystal_text'))
    if up is None and not cif_text:
        ex = _example_picker(shade3)
        if ex:
            cif_text, cif_name = examples.text(ex), examples.EXAMPLES[ex]['file']
            if shade3 and not out_text:
                out_text = examples.crystal_text(ex)
    if not cif_text:
        if shade3:
            with st.expander('How to get the CRYSTAL output', expanded=True):
                st.markdown(CRYSTAL_HOWTO)
        with st.expander('How SHADE works', expanded=True):
            st.markdown(METHOD)
        return

    try:
        doc, first = read_cif(cif_text)
        blocks = [k for k in doc.keys() if '_atom_site_label' in doc[k]]
        block = st.selectbox('Data block', blocks) if len(blocks) > 1 else first
    except ShadeError as exc:
        st.error(str(exc))
        return
    stem = os.path.splitext(os.path.basename(cif_name))[0]
    if len(blocks) > 1:
        stem += '_' + block

    if shade3 and not out_text:
        st.info('Now upload the output of a CRYSTAL frequency calculation of this structure. '
                'No calculation yet? Here is the CRYSTAL input for it:')
        _crystal_input_download(cif_text, block, stem, version)
        with st.expander('How to get the CRYSTAL output'):
            st.markdown(CRYSTAL_HOWTO)
        return

    internal = None
    try:
        if shade3:
            internal = crystal.internal_from_crystal(out_text, cif_text, block=block, **kw3)
            res = shade_adp.run(internal.cif, block=block, **opts)
        else:
            res = shade_adp.run(cif_text, block=block, **opts)
    except ShadeError as exc:
        st.error(str(exc))
        return

    st.success('%d H atoms in data block %s: %d rigid bod%s.'
               % (len(res.h_atoms), res.block, len(res.bodies), 'y' if len(res.bodies) == 1 else 'ies'))
    st.caption('Settings used: ' + _settings_text(opts, res, internal))
    note = _model_note(opts, res, internal.cif if internal else cif_text, block)
    if note:
        st.info(note)
    if internal is not None:
        for w in internal.warnings:
            st.warning('CRYSTAL: ' + w)
    _results(res, stem, internal)
    with st.expander('How SHADE works'):
        st.markdown(METHOD)
