"""
shade-adp: anisotropic displacement parameters for hydrogen atoms (SHADE).

SHADE estimates H-atom ADPs from a rigid-body (TLS) analysis of the non-H atoms plus
internal H-atom vibrations from neutron diffraction statistics:
  Madsen (2006), J. Appl. Cryst. 39, 757;  Munshi et al. (2008), Acta Cryst. A64, 465.

    import shade_adp
    result = shade_adp.run('structure.cif')
    print(result.summary())
"""

from ._version import __version__
from .api import HAtom, RigidBody, ShadeResult, run
from .errors import ShadeError
from .library import SHADE2, load_library

__all__ = ['run', 'ShadeResult', 'HAtom', 'RigidBody', 'ShadeError', 'SHADE2', 'load_library',
           '__version__']
