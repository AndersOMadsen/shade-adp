"""Tests for the shade-adp command-line interface."""

import os
import shutil

import pytest

from shade_adp import examples
from shade_adp.cli import main

EX = examples.path('cod_4118219')


@pytest.fixture
def voq(tmp_path):
    dst = tmp_path / 'cod_4118219.cif'
    shutil.copy(EX, dst)
    return dst


def test_default_outputs_next_to_input(voq, capsys):
    assert main([str(voq)]) == 0
    for suffix in ('_shade.cif', '_shade_internal.cif', '_shade_mopro.txt', '_shade_tls.txt'):
        assert (voq.parent / ('cod_4118219' + suffix)).exists()
    out = capsys.readouterr().out
    assert 'body 1' in out and 'H1' in out and 'Written:' in out


def test_outdir_and_switches(voq, tmp_path, capsys):
    outdir = tmp_path / 'out'
    assert main([str(voq), '-o', str(outdir), '--no-internal', '--no-mopro', '--no-report', '-q']) == 0
    assert sorted(os.listdir(outdir)) == ['cod_4118219_shade.cif']
    assert capsys.readouterr().out.strip().endswith('cod_4118219_shade.cif')


def test_missing_file_gives_exit_1_but_processes_others(voq, capsys):
    assert main(['does_not_exist.cif', str(voq), '-q']) == 1
    cap = capsys.readouterr()
    assert 'File not found' in cap.err
    assert (voq.parent / 'cod_4118219_shade.cif').exists()


def test_riding_and_single_options(voq, capsys):
    assert main([str(voq), '--riding']) == 0
    assert 'riding' in capsys.readouterr().out
    assert main([str(voq), '--single', '-q']) == 0


def test_library_option(voq, tmp_path, capsys):
    lib = tmp_path / 'lib.json'
    lib.write_text('{"msds": {"CH1a": [0.005, 0.030, 0.015]}}')
    assert main([str(voq), '--library', str(lib)]) == 0
    assert '0.0300' in capsys.readouterr().out


def test_missing_library_is_usage_error(voq):
    with pytest.raises(SystemExit) as e:
        main([str(voq), '--library', 'nope.json'])
    assert e.value.code == 2


def test_multiple_blocks(tmp_path, capsys):
    text = open(EX, encoding='utf-8').read()
    two = tmp_path / 'two.cif'
    two.write_text('data_header\n_journal_name_full "test"\n\n' + text + '\n'
                   + text.replace('data_4118219', 'data_second', 1))
    assert main([str(two), '--all-blocks', '-q']) == 0
    names = sorted(os.listdir(tmp_path))
    assert 'two_4118219_shade.cif' in names and 'two_second_shade.cif' in names
    assert main([str(two), '-b', 'second', '-q']) == 0
    assert (tmp_path / 'two_shade.cif').exists()
    assert main([str(two), '-q']) == 0                       # first block with atoms


def test_bad_block_is_error(voq, capsys):
    assert main([str(voq), '-b', 'nothere']) == 1
    assert 'not found' in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(['--version'])
    assert e.value.code == 0
    assert 'shade-adp' in capsys.readouterr().out
