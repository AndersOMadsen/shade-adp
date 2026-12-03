"""
Example structures from the Crystallography Open Database (COD, www.crystallography.net),
whose data are in the public domain (CC0).  Files are unchanged COD CIFs.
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
}


def path(name):
    return os.path.join(HERE, EXAMPLES[name]['file'])


def text(name):
    with open(path(name), encoding='utf-8') as fh:
        return fh.read()
