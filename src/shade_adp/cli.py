"""
Command-line interface:  shade-adp structure.cif [options]

For each input CIF (and data block) it writes, next to the input or into --outdir:

    <stem>_shade.cif            input CIF with anisotropic H-atom ADPs (the main result)
    <stem>_shade_internal.cif   only the internal H-atom contributions
    <stem>_shade_mopro.txt      MoPro FIXUIJ lines (the old CONSTRAIN.txt)
    <stem>_shade_tls.txt        summary and TLS report per rigid body

With several data blocks (--all-blocks) the block name is added to the stem.
Exit status: 0 success, 1 if any input failed, 2 usage error.
"""

import argparse
import os
import re
import sys
import textwrap

from ._version import __version__
from .api import run
from .cifio import read_cif
from .errors import ShadeError

EPILOG = textwrap.dedent("""\
    examples:
      shade-adp structure.cif
      shade-adp *.cif -o shade_out
      shade-adp structure.cif --block mydata --library mylib.json
      shade-adp structure.cif --single        # one TLS fit for the whole asymmetric unit

    SHADE3 helpers (see 'shade-adp crystal-input -h', 'shade-adp crystal -h', 'shade-adp extract -h'):
      shade-adp crystal-input structure.cif              # CRYSTAL input for the frequencies
      shade-adp crystal freq.out structure.cif --run     # internal ADPs from CRYSTAL
      shade-adp extract neutron.cif --to xray.cif --run  # internal MSDs from a neutron structure

    CIF control items (in the data block) are also honoured:
      _shade_use_riding_approximation yes
      _shade_rigid_body_model single
      _shade_tls_weights su
      _segmented_tls_axis_defining_atoms / _segmented_tls_atoms_in_segment  (attached rigid groups)

    Please cite: Madsen (2006) J. Appl. Cryst. 39, 757;
                 Munshi, Madsen, Spackman, Larsen & Destro (2008) Acta Cryst. A64, 465.
""")


def build_parser():
    p = argparse.ArgumentParser(
        prog='shade-adp',
        description='SHADE: estimate anisotropic displacement parameters for hydrogen atoms '
                    'from a rigid-body (TLS) analysis plus internal H-atom motion.',
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cif', nargs='+', help='input CIF file(s)')
    p.add_argument('-o', '--outdir', help='directory for the output files (default: next to each input)')
    g = p.add_mutually_exclusive_group()
    g.add_argument('-b', '--block', help='data block to process (default: first block with atoms)')
    g.add_argument('--all-blocks', action='store_true', help='process every data block with atoms')
    p.add_argument('--library', metavar='JSON',
                   help='internal-MSD library {type: [bond, out-of-plane, in-plane]} (default: SHADE2)')
    p.add_argument('--single', action='store_true',
                   help='one TLS fit for the whole asymmetric unit instead of one per molecule')
    p.add_argument('--riding', action='store_true', help='riding model for all H atoms (no TLS)')
    p.add_argument('--su-weights', action='store_true',
                   help='weight the TLS fit by the s.u. of the ADPs (default: unit weights)')
    p.add_argument('--no-subtract', action='store_true',
                   help='SHADE3 input with internal ADPs (_atom_site_internal_U_ij): fit TLS to the '
                        'observed non-H ADPs instead of subtracting the internal part first')
    p.add_argument('--no-internal', action='store_true', help='do not write <stem>_shade_internal.cif')
    p.add_argument('--no-mopro', action='store_true', help='do not write <stem>_shade_mopro.txt')
    p.add_argument('--no-report', action='store_true', help='do not write <stem>_shade_tls.txt')
    p.add_argument('-q', '--quiet', action='store_true', help='print only file names and errors')
    p.add_argument('--version', action='version', version='shade-adp %s' % __version__)
    return p


def _blocks_with_atoms(path):
    cf, _ = read_cif(path)
    return [k for k in cf.keys() if '_atom_site_label' in cf[k]]


def _safe(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name)


def _show(path):
    try:
        rel = os.path.relpath(path)
    except ValueError:              # Windows: path on another drive than the current directory
        return path
    return path if rel.startswith('..') else rel


def process(path, block, stem_suffix, args, out=None):
    out = out or sys.stdout
    res = run(path, block=block, library=args.library,
              rigid_bodies='single' if args.single else None,
              riding=True if args.riding else None,
              unit_weights=False if args.su_weights else None,
              internal='add' if args.no_subtract else None)
    outdir = args.outdir or os.path.dirname(os.path.abspath(path))
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.join(outdir, os.path.splitext(os.path.basename(path))[0] + stem_suffix)
    files = [(stem + '_shade.cif', res.total_cif)]
    if not args.no_internal:
        files.append((stem + '_shade_internal.cif', res.internal_cif))
    if not args.no_mopro:
        files.append((stem + '_shade_mopro.txt', res.mopro))
    if not args.no_report:
        files.append((stem + '_shade_tls.txt', res.summary() + '\n' + res.tls_report))
    for fn, text in files:
        with open(fn, 'w', encoding='utf-8') as fh:
            fh.write(text)
    if args.quiet:
        print(_show(files[0][0]), file=out)
    else:
        print(res.summary(), file=out)
        print('Written: ' + ', '.join(_show(f) for f, _ in files), file=out)
        print(file=out)
    return res


def build_crystal_parser():
    p = argparse.ArgumentParser(
        prog='shade-adp crystal',
        description='SHADE3: internal ADPs from a CRYSTAL frequency calculation (FREQCALC), '
                    'written as _atom_site_internal_U_ij columns into a copy of the CIF, '
                    'ready for shade-adp.')
    p.add_argument('output', help='CRYSTAL output file of the frequency calculation')
    p.add_argument('cif', help='CIF of the structure (asymmetric unit, as refined)')
    p.add_argument('-b', '--block', help='data block (default: first block with atoms)')
    p.add_argument('-o', '--out', help='CIF to write (default: <cif stem>_internal.cif next to the CIF)')
    p.add_argument('-T', '--temperature', type=float,
                   help='temperature in K (default: _diffrn_ambient_temperature of the CIF)')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--cut-modes', type=int, metavar='N',
                   help='remove the N lowest modes (default: 6 per molecule in the cell, '
                        '5 if linear, 3 per single-atom ion)')
    g.add_argument('--cutoff', type=float, metavar='CM-1',
                   help='remove all modes below this wavenumber instead')
    p.add_argument('--run', action='store_true',
                   help='then run SHADE on the written CIF (default options)')
    p.add_argument('-q', '--quiet', action='store_true', help='print only file names and errors')
    return p


def crystal_main(argv):
    from .crystal import internal_from_crystal
    args = build_crystal_parser().parse_args(argv)
    try:
        for f in (args.output, args.cif):
            if not os.path.exists(f):
                raise ShadeError('File not found: %s' % f)
        res = internal_from_crystal(args.output, args.cif, block=args.block,
                                    temperature=args.temperature, cut_modes=args.cut_modes,
                                    cutoff=args.cutoff)
        out = args.out or os.path.splitext(os.path.abspath(args.cif))[0] + '_internal.cif'
        with open(out, 'w', encoding='utf-8') as fh:
            fh.write(res.cif)
        if args.quiet:
            print(_show(out))
        else:
            print(res.report)
            print('Written: ' + _show(out))
            print()
        if args.run:
            shade_args = build_parser().parse_args([out] + (['-q'] if args.quiet else []))
            process(out, args.block, '', shade_args)
    except ShadeError as exc:
        print('ERROR: %s' % exc, file=sys.stderr)
        return 1
    return 0


def build_extract_parser():
    p = argparse.ArgumentParser(
        prog='shade-adp extract',
        description='SHADE3: internal H-atom MSDs from a neutron structure (observed H ADPs minus '
                    'the TLS part fitted to its non-H atoms). Writes a library of averages per H '
                    'type and, with --to, a copy of a target CIF of the same phase (e.g. the X-ray '
                    'structure) with per-atom MSDs, ready for shade-adp.')
    p.add_argument('neutron', help='neutron CIF with anisotropic ADPs for H and non-H atoms')
    p.add_argument('--to', metavar='CIF', dest='target',
                   help='CIF to receive per-atom MSDs (same compound and phase; atoms are matched '
                        'by position, any cell setting and origin)')
    p.add_argument('-b', '--block', help='data block of the neutron CIF (default: first with atoms)')
    p.add_argument('--target-block', help='data block of the target CIF')
    p.add_argument('-o', '--out', help='target CIF to write (default: <target stem>_internal.cif)')
    p.add_argument('--library-out', metavar='JSON',
                   help='library file to write (default: <neutron stem>_msds.json); use it with '
                        'shade-adp --library')
    p.add_argument('--single', action='store_true',
                   help='one TLS fit for the whole neutron asymmetric unit')
    p.add_argument('--su-weights', action='store_true',
                   help='weight the neutron TLS fit by the s.u. of the ADPs')
    p.add_argument('--run', action='store_true',
                   help='then run SHADE on the written target CIF (default options)')
    p.add_argument('-q', '--quiet', action='store_true', help='print only file names and errors')
    return p


def extract_main(argv):
    from .extract import extract, write_library
    args = build_extract_parser().parse_args(argv)
    try:
        for f in (args.neutron, args.target):
            if f is not None and not os.path.exists(f):
                raise ShadeError('File not found: %s' % f)
        if args.out and not args.target:
            raise ShadeError('--out needs a target CIF (--to).')
        if args.run and not args.target:
            raise ShadeError('--run needs a target CIF (--to).')
        res = extract(args.neutron, target=args.target, block=args.block,
                      target_block=args.target_block,
                      rigid_bodies='single' if args.single else None,
                      unit_weights=False if args.su_weights else None)
        written = []
        lib = args.library_out or os.path.splitext(os.path.abspath(args.neutron))[0] + '_msds.json'
        write_library(res.library, lib)
        written.append(lib)
        out = None
        if args.target:
            out = args.out or os.path.splitext(os.path.abspath(args.target))[0] + '_internal.cif'
            with open(out, 'w', encoding='utf-8') as fh:
                fh.write(res.cif)
            written.append(out)
        if args.quiet:
            for f in written:
                print(_show(f))
        else:
            print(res.report)
            print('Written: ' + ', '.join(_show(f) for f in written))
            print()
        if args.run:
            shade_args = build_parser().parse_args([out] + (['-q'] if args.quiet else []))
            process(out, args.target_block, '', shade_args)
    except ShadeError as exc:
        print('ERROR: %s' % exc, file=sys.stderr)
        return 1
    return 0


def build_crystal_input_parser():
    p = argparse.ArgumentParser(
        prog='shade-adp crystal-input',
        description='SHADE3: write a CRYSTAL17/23 input for the frequency calculation that '
                    'shade-adp crystal needs: atomic positions optimised with the experimental '
                    'cell fixed, then Gamma-point frequencies. The structure is transformed to '
                    'the standard setting of its space group.')
    p.add_argument('cif', help='CIF of the structure (asymmetric unit, ordered)')
    p.add_argument('-b', '--block', help='data block (default: first block with atoms)')
    p.add_argument('-o', '--out', help='input file to write (default: <cif stem>.d12 next to the CIF)')
    p.add_argument('--crystal', choices=('23', '17'), default='23',
                   help='CRYSTAL version (default 23; 17 uses the pob-TZVP basis by default)')
    p.add_argument('--functional', help='DFT functional keyword (default B3LYP-D3)')
    p.add_argument('--basis', help='basis set name for the BASISSET keyword '
                                   '(default POB-TZVP-REV2, or POB-TZVP with --crystal 17)')
    p.add_argument('--shrink', type=int, metavar='N',
                   help='k-point shrinking factor (default from the shortest cell length)')
    p.add_argument('-q', '--quiet', action='store_true', help='print only file names and errors')
    return p


def crystal_input_main(argv):
    from .crystal_input import crystal_input
    args = build_crystal_input_parser().parse_args(argv)
    try:
        if not os.path.exists(args.cif):
            raise ShadeError('File not found: %s' % args.cif)
        res = crystal_input(args.cif, block=args.block, version=args.crystal,
                            functional=args.functional, basis=args.basis, shrink=args.shrink)
        out = args.out or os.path.splitext(os.path.abspath(args.cif))[0] + '.d12'
        with open(out, 'w', encoding='utf-8') as fh:
            fh.write(res.text)
        if args.quiet:
            print(_show(out))
        else:
            print(res.report.replace('STRUCTURE.cif', _show(args.cif)))
            print('Written: ' + _show(out))
            print()
    except ShadeError as exc:
        print('ERROR: %s' % exc, file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    # subcommands (a file with such a name can still be given as ./crystal)
    sub = {'crystal': crystal_main, 'crystal-input': crystal_input_main, 'extract': extract_main}
    if argv and argv[0] in sub:
        return sub[argv[0]](argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.library and not os.path.exists(args.library):
        parser.error('library file not found: %s' % args.library)
    failed = 0
    for path in args.cif:
        try:
            if not os.path.exists(path):
                raise ShadeError('File not found: %s' % path)
            if args.all_blocks:
                blocks = _blocks_with_atoms(path)
                if not blocks:
                    raise ShadeError('No data block with atoms in %s' % path)
                jobs = [(b, '_' + _safe(b) if len(blocks) > 1 else '') for b in blocks]
            else:
                jobs = [(args.block, '')]
                if args.block is None and not args.quiet:
                    others = _blocks_with_atoms(path)
                    if len(others) > 1:
                        print('Note: %s has %d data blocks with atoms; processing the first (%s). '
                              'Use --block or --all-blocks.' % (path, len(others), others[0]),
                              file=sys.stderr)
            for block, suffix in jobs:
                try:
                    process(path, block, suffix, args)
                except ShadeError as exc:
                    failed += 1
                    print('ERROR (%s%s): %s' % (path, ', block ' + block if block else '', exc),
                          file=sys.stderr)
        except ShadeError as exc:
            failed += 1
            print('ERROR (%s): %s' % (path, exc), file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
