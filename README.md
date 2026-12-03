# shade-adp

<img src="https://raw.githubusercontent.com/AndersOMadsen/shade-adp/main/src/shade_adp/assets/shade.png" alt="SHADE" width="400" align="right">

SHADE estimates **anisotropic displacement parameters (ADPs) for hydrogen atoms** in
crystal structures determined by X-ray diffraction. It combines

1. the **rigid-body motion** at each H position, from a TLS analysis of the ADPs of the
   non-H atoms — one TLS model per molecule, with molecules on special positions
   completed by symmetry — and
2. **internal H-atom vibrations** (bond stretch, in-plane and out-of-plane bending) for
   each type of H atom, from neutron diffraction statistics (the SHADE2 library).

Molecules too small for a TLS fit (water, small ions) use the riding model.

This package is the stand-alone successor of the SHADE web server (shade.ki.ku.dk).

**Use it in your browser, no installation:** <https://andersomadsen.github.io/shade-adp/>
— everything runs inside your web browser; your CIF is not uploaded anywhere.

## Installation

```
pip install "shade-adp[gui]"
```

(`[gui]` adds the graphical interface; leave it out for the command line only.) The only
required dependency is numpy. Python ≥ 3.10.

## Command line

```
shade-adp structure.cif
```

writes, next to the input:

| File | Content |
|---|---|
| `structure_shade.cif` | your CIF with anisotropic H-atom ADPs (the main result) |
| `structure_shade_internal.cif` | the same with only the internal H-atom contributions |
| `structure_shade_mopro.txt` | MoPro `FIXUIJ` lines |
| `structure_shade_tls.txt` | summary and the TLS report for each rigid body |

Only the H-atom ADP entries of your CIF are changed (ADP type `Uani`, rows in the
`_atom_site_aniso` loop); everything else is kept as it was. The summary lists one rigid
body per molecule with its TLS R (a warning above 0.15: the molecule may not be rigid),
and the type and internal motion used for each H atom.

```
shade-adp *.cif -o shade_out           # several files, output in one directory
shade-adp structure.cif -b myblock     # choose the data block (or --all-blocks)
shade-adp structure.cif --single       # one TLS fit for the whole asymmetric unit
shade-adp structure.cif --riding       # riding model for all H atoms
shade-adp structure.cif --su-weights   # weight the TLS fit by the s.u. of the ADPs
shade-adp structure.cif --library lib.json
shade-adp --help
```

## Graphical interface

```
shade-adp-gui
```

opens the SHADE app in your web browser (running locally). Upload a CIF — or pick one of
the example structures — choose options in the sidebar, and download the results. It is
the same app as the in-browser version above.

## Use from Python

```python
import shade_adp

result = shade_adp.run("structure.cif")
print(result.summary())                      # rigid bodies, H types, warnings
open("structure_shade.cif", "w").write(result.total_cif)
```

`result` also holds `internal_cif`, `mopro`, `tls_report`, `h_atoms` (type, internal
MSDs, U for each H) and `bodies` (TLS R per rigid body). Options: `block=`,
`library=` (dict or JSON file), `rigid_bodies="single"`, `riding=True`,
`unit_weights=False`.

## Input and control items

The data block needs the cell, symmetry operators, fractional coordinates of all atoms
including H, and anisotropic ADPs of the non-H atoms. Items understood in the CIF:

- `_shade_rigid_body_model single` — one TLS fit for the whole asymmetric unit
- `_shade_use_riding_approximation yes` — riding model for all H atoms
- `_shade_tls_weights su` — weight the TLS fit by the s.u. of the ADPs
- attached rigid groups (e.g. a librating CF₃ or *t*-butyl group):

  ```
  loop_
  _segmented_tls_axis_defining_atoms
  _segmented_tls_atoms_in_segment
  'C2 C1' 'F1 F2 F3'
  ```

## How well does it work?

The H-atom ADPs were compared with **neutron diffraction** ADPs for 206 X-ray structures
that have a neutron structure of the same compound and phase (1 932 H atoms), as in
Munshi *et al.* (2008). Agreement is best at low temperature: for neutron data below
60 K the median similarity index S₁₂ is about 1, and below 130 K the H-atom Uiso agree on
average. Most of the remaining difference comes from the rigid-body (TLS) part, i.e. from
differences between the X-ray and neutron ADPs of the non-H atoms. Methyl H atoms are the
least reliable (methyl torsion is large and compound-specific). Results are most reliable
for data collected below about 150 K and for rigid molecules (TLS R below 0.15).

The TLS fit uses unit weights by default; in the neutron comparison these did as well as
s.u.-based weights overall and better for methyl groups, while statistical 1/σ² weights
did worse.

## Please cite

- A. Ø. Madsen (2006). SHADE web server for estimation of hydrogen anisotropic
  displacement parameters. *J. Appl. Cryst.* **39**, 757–758.
  doi:[10.1107/S0021889806026379](https://doi.org/10.1107/S0021889806026379)
- P. Munshi, A. Ø. Madsen, M. A. Spackman, S. Larsen & R. Destro (2008). Estimated H-atom
  anisotropic displacement parameters: a comparison between different methods and with
  neutron diffraction results. *Acta Cryst.* A**64**, 465–475.
  doi:[10.1107/S010876730801341X](https://doi.org/10.1107/S010876730801341X)

The TLS analysis is an independent implementation of the model published in

- V. Schomaker & K. N. Trueblood (1968). *Acta Cryst.* B**24**, 63–76.
  doi:[10.1107/S0567740868001718](https://doi.org/10.1107/S0567740868001718)
- J. D. Dunitz, V. Schomaker & K. N. Trueblood (1988). *J. Phys. Chem.* **92**, 856–867
  (attached rigid groups). doi:[10.1021/j100315a002](https://doi.org/10.1021/j100315a002)
- V. Schomaker & K. N. Trueblood (1998). *Acta Cryst.* B**54**, 507–514.
  doi:[10.1107/S0108768198003243](https://doi.org/10.1107/S0108768198003243)

## Example structures

`shade_adp/examples/` holds two structures from the
[Crystallography Open Database](https://www.crystallography.net) (public domain):
COD 4118219 (*J. Am. Chem. Soc.* (2012) **134**, 11196) and COD 2225587
(*Acta Cryst.* (2010) E**66**, o844).

## Development

```
git clone https://github.com/AndersOMadsen/shade-adp
cd shade-adp
pip install -e ".[test,gui]"
pytest
python web/build.py          # in-browser version -> web/dist/ (published by GitHub Pages)
```

## Licence

MIT — see [LICENSE](https://github.com/AndersOMadsen/shade-adp/blob/main/LICENSE).
