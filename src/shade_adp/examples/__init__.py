"""
Example structures.  The COD examples are unchanged CIFs from the Crystallography Open
Database (www.crystallography.net), whose data are in the public domain (CC0).  The HCN
example is a test structure (idealised positions, dummy ADPs) with a real CRYSTAL23
frequency calculation (B3LYP-D3/pob-TZVP-rev2) for SHADE3; 'crystal' names that output.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

EXAMPLES = {
    'cod_4118219': dict(
        file='cod_4118219.cif',
        title='C10H10F3NO, a trifluoromethyl carbinol (100 K)',
        description='One molecule with aromatic CH, CH2, CH3 and OH hydrogen atoms and a '
                    'librating CF3 group.',
        reference='J. Am. Chem. Soc. (2012) 134, 11196; COD 4118219'),
    'cod_2225587': dict(
        file='cod_2225587.cif',
        title='2-Amino-4-methylpyridinium trifluoroacetate (100 K)',
        description='A salt: two rigid bodies (cation and anion), with NH, NH2, CH and CH3 '
                    'hydrogen atoms.',
        reference='Acta Cryst. (2010) E66, o844; COD 2225587'),
    'hcn': dict(
        file='hcn.cif', crystal='hcn_crystal23.out',
        title='HCN with a CRYSTAL23 frequency calculation (SHADE3 test case)',
        description='A test structure (idealised positions, dummy ADPs) given in the '
                    'non-standard setting I m 2 m, with the output of a CRYSTAL23 '
                    'B3LYP-D3/pob-TZVP-rev2 frequency calculation of the input SHADE writes '
                    'for it. Too small for a TLS fit, so the H atom rides on C.',
        reference='made for shade-adp; CRYSTAL23 run 15 Dec 2026'),
}


def path(name):
    return os.path.join(HERE, EXAMPLES[name]['file'])


def text(name):
    with open(path(name), encoding='utf-8') as fh:
        return fh.read()


def crystal_text(name):
    """The CRYSTAL frequency output of an example, or None."""
    fn = EXAMPLES[name].get('crystal')
    if not fn:
        return None
    with open(os.path.join(HERE, fn), encoding='utf-8') as fh:
        return fh.read()
