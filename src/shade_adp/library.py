"""
Libraries of internal H-atom mean-square displacements (Å²).

Each library maps an H type to [bond direction, out-of-plane, in-plane].  H types are
'<element of bound atom>H<number of H on that atom><a for sp2 C>', e.g. CH1a, CH3, NH2, OH1.
"""

import json
from typing import Dict, List, Optional, Union

# SHADE2: Munshi, Madsen, Spackman, Larsen & Destro (2008), Acta Cryst. A64, 465, Table 4.
SHADE2: Dict[str, List[float]] = {
    'CH1':  [0.0048, 0.0148, 0.0148],
    'CH1a': [0.0047, 0.0232, 0.0146],
    'CH2':  [0.0058, 0.0153, 0.0238],
    'CH2a': [0.0058, 0.0153, 0.0238],
    'CH3':  [0.0057, 0.0367, 0.0182],
    'CH6':  [0.0057, 0.0367, 0.0182],
    'NH1':  [0.0052, 0.0235, 0.0122],
    'NH2':  [0.0051, 0.0200, 0.0138],
    'NH3':  [0.0034, 0.0172, 0.0135],
    'OH1':  [0.0055, 0.0165, 0.0108],
    'OH2':  [0.0054, 0.0174, 0.0157],
}

# used for H types that are not in the library
DEFAULT_MSDS = [0.005, 0.020, 0.020]


def load_library(library: Union[None, str, dict] = None) -> Dict[str, List[float]]:
    """None -> SHADE2.  A dict or a JSON file ({type: [b, o, i]}, optionally under 'msds')
    is merged on top of SHADE2, so types it does not define keep their SHADE2 values."""
    if library is None:
        return dict(SHADE2)
    if isinstance(library, str):
        with open(library, encoding='utf-8') as fh:
            library = json.load(fh)
    library = library.get('msds', library)
    merged = dict(SHADE2)
    merged.update({k: [float(x) for x in v] for k, v in library.items()})
    return merged


def msds_for(library: Dict[str, List[float]], htype: str) -> Optional[List[float]]:
    return library.get(htype)
