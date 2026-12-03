"""Tests for the pure-Python CIF reader and the in-place output editing."""

import difflib
import os

import numpy as np
import pytest

import shade_adp
from shade_adp import examples
from shade_adp.cifparse import CifDocument, CifSyntaxError, format_value

DATA = os.path.join(os.path.dirname(__file__), 'data')
EX = examples.path('cod_4118219')

SAMPLE = """#\\#CIF_1.1
# a comment
data_test
_cell_length_a   5.123(4)
_chemical_name_common 'name with spaces'
_quote_inside  "it's"
_text_field
;
first line
 second; line
;
loop_
 _atom_site_label
 _atom_site_fract_x
 C1  0.1(2)   # trailing comment
 'H 1' 0.2
save_frame
_ignored 1
save_
data_other
_x 1
"""


def test_tokens_and_values():
    doc = CifDocument(SAMPLE)
    assert doc.keys() == ['test', 'other']
    b = doc['TEST']                                 # block names are case-insensitive
    assert b['_cell_length_a'] == '5.123(4)'
    assert b['_CHEMICAL_name_common'] == 'name with spaces'
    assert b['_quote_inside'] == "it's"
    assert b['_text_field'] == 'first line\n second; line'
    assert b['_atom_site_label'] == ['C1', 'H 1']
    assert b['_atom_site_fract_x'] == ['0.1(2)', '0.2']
    assert '_ignored' not in b                      # save frames are skipped


@pytest.mark.parametrize('bad', [
    'data_x\n_a\n',                                 # tag without value
    'data_x\nloop_\n_a\n_b\n1 2 3\n',              # wrong number of loop values
    "data_x\n_a 'open\n",                          # unterminated quote
    'data_x\n_a 1\n_a 2\n',                        # duplicate tag
    'data_x\n_a 1\ndata_X\n_b 2\n',                # duplicate block
    'data_x\n_a [1 2]\n',                          # CIF2 list
])
def test_syntax_errors(bad):
    with pytest.raises(CifSyntaxError):
        CifDocument(bad)


def test_format_value():
    assert format_value('C1') == 'C1'
    assert format_value('H 1') == "'H 1'"
    assert format_value("it's x") == '"it\'s x"'
    assert format_value('_x') == "'_x'"


def test_output_only_changes_h_adp_entries():
    """The output is the input plus: a comment line, H ADP types -> Uani, new aniso rows."""
    src = open(EX, encoding='utf-8').read()
    res = shade_adp.run(EX)
    diff = [l for l in difflib.unified_diff(src.splitlines(), res.total_cif.splitlines(),
                                            lineterm='', n=0)
            if l[:1] in '+-' and not l.startswith(('+++', '---'))]
    removed = [l for l in diff if l.startswith('-')]
    added = [l for l in diff if l.startswith('+')]
    h_labels = {h.label for h in res.h_atoms}
    for l in removed:                                   # only H atom_site lines change (Uiso -> Uani)
        assert l[1:].split()[0] in h_labels, l
    assert sum(1 for l in added if l[1:].split() and l[1:].split()[0] in h_labels) == 2 * len(h_labels)
    assert any('estimated with shade-adp' in l for l in added)
    assert len(added) == len(removed) + len(h_labels) + 1


def test_output_readable_by_pycifrw():
    CifFile = pytest.importorskip('CifFile')
    import tempfile
    res = shade_adp.run(EX)
    with tempfile.NamedTemporaryFile('w', suffix='.cif', delete=False) as fh:
        fh.write(res.total_cif)
    try:
        b = CifFile.CifFile(fh.name)['4118219']
        lab = list(b['_atom_site_aniso_label'])
        for h in res.h_atoms:
            j = lab.index(h.label)
            u = [float(b[k][j]) for k in ('_atom_site_aniso_U_11', '_atom_site_aniso_U_22',
                                          '_atom_site_aniso_U_33', '_atom_site_aniso_U_12',
                                          '_atom_site_aniso_U_13', '_atom_site_aniso_U_23')]
            assert np.allclose(u, h.u_total, atol=1e-6)
    finally:
        os.remove(fh.name)
