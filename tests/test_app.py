"""Streamlit app tests (AppTest runs the script headless). Skipped without streamlit."""

import os

import pytest

st_testing = pytest.importorskip('streamlit.testing.v1')
AppTest = st_testing.AppTest

from shade_adp import examples  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), 'data')
ENTRY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'src', 'shade_adp', '_streamlit_entry.py')


def _app_with_cif(text, name='cod_4118219.cif'):
    at = AppTest.from_file(ENTRY, default_timeout=120)
    at.session_state['cif_text'] = text
    at.session_state['cif_name'] = name
    return at.run()


def test_start_page_without_input():
    at = AppTest.from_file(ENTRY, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == 'SHADE'
    assert any('rigid-body motion' in e.markdown[0].value for e in at.expander if e.markdown)


def test_runs_on_example():
    at = _app_with_cif(examples.text('cod_4118219'))
    assert not at.exception
    assert '10 H atoms' in at.success[0].value
    assert len(at.dataframe) == 2                       # rigid bodies + H atoms
    assert at.dataframe[1].value.shape[0] == 10


def test_single_body_and_riding_options():
    at = _app_with_cif(examples.text('cod_4118219'))
    at.sidebar.radio[0].set_value('One TLS fit for the whole asymmetric unit').run()
    assert not at.exception
    at.sidebar.checkbox[0].check().run()
    assert not at.exception
    assert set(at.dataframe[0].value['Model']) == {'riding'}


def test_error_is_shown_not_raised():
    at = _app_with_cif('data_x\n_cell_length_a 5\n', 'bad.cif')
    assert not at.exception
    assert at.error and 'atom_site' in at.error[0].value


def test_settings_shown_and_identical_models_explained():
    at = _app_with_cif(examples.text('cod_4118219'))
    assert 'one TLS fit per molecule' in at.caption[0].value
    assert 'same result' in at.info[0].value
    at.sidebar.radio[0].set_value('One TLS fit for the whole asymmetric unit').run()
    assert 'whole asymmetric unit' in at.caption[0].value
    assert 'same result' in at.info[0].value
    assert 'unit weights' in at.caption[0].value
    at.sidebar.checkbox[1].check().run()
    assert 'weights 1/s.u.' in at.caption[0].value
    at.sidebar.checkbox[0].check().run()
    assert 'riding model' in at.caption[0].value
    assert not at.info


def test_example_picker_runs_example():
    at = AppTest.from_file(ENTRY, default_timeout=120).run()
    at.selectbox(key='example').set_value('cod_2225587').run()
    assert not at.exception
    assert '2 rigid bodies' in at.success[0].value


# ---------------------------------------------------------------- SHADE3 (CRYSTAL) mode

from shade_adp.app import SHADE3  # noqa: E402


def _shade3_app(cif_text=None, crystal_text=None, name='hcn.cif'):
    at = AppTest.from_file(ENTRY, default_timeout=120)
    at.session_state['mode'] = SHADE3
    if cif_text is not None:
        at.session_state['cif_text'] = cif_text
        at.session_state['cif_name'] = name
    if crystal_text is not None:
        at.session_state['crystal_text'] = crystal_text
    return at.run()


def test_shade3_start_page_offers_the_crystal_example_first():
    at = _shade3_app()
    assert not at.exception
    assert at.selectbox(key='example3').options[1].startswith('HCN')
    assert any('CRYSTAL input' in e.markdown[0].value for e in at.expander if e.markdown)


def test_shade3_crystal_output_to_h_adps():
    at = _shade3_app(examples.text('hcn'), examples.crystal_text('hcn'))
    assert not at.exception, at.exception
    assert '1 H atoms' in at.success[0].value
    assert 'internal ADPs from CRYSTAL at 100 K, 5 lowest modes removed' in at.caption[0].value
    h = at.dataframe[-1].value
    assert list(h['Internal motion from']) == ['internal U']
    assert abs(h['MSD bond'][0] - 0.0054) < 2e-4
    assert any('CRYSTAL23' in c.value for c in at.code)


def test_shade3_options_change_the_cut():
    at = _shade3_app(examples.text('hcn'), examples.crystal_text('hcn'))
    at.radio(key='cut').set_value('a given number').run()
    assert not at.exception
    assert '6 lowest modes removed' in at.caption[0].value       # warned: 5 external modes
    assert any('CRYSTAL:' in w.value for w in at.warning)


def test_shade3_without_output_offers_the_crystal_input():
    at = _shade3_app(examples.text('cod_4118219'), name='cod_4118219.cif')
    assert not at.exception
    assert 'upload the output' in at.info[-1].value
    assert any('FREQCALC' in c.value and 'BASISSET' in c.value for c in at.code)


def test_shade3_output_of_another_structure_is_an_error():
    at = _shade3_app(examples.text('cod_4118219'), examples.crystal_text('hcn'), 'cod_4118219.cif')
    assert not at.exception
    assert at.error
