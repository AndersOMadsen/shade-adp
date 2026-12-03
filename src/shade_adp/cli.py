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
              unit_weights=False if args.su_weights else None)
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


def main(argv=None):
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
