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

**SHADE3** replaces the library by the internal motion of your own compound: from a
periodic DFT frequency calculation with CRYSTAL, from a neutron structure of the same
compound, or from values you give in the CIF (see [SHADE3](#shade3-internal-motion-of-your-own-compound)).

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

Choose **SHADE3: CRYSTAL frequency calculation** at the top for the CRYSTAL route: upload
the CIF and the app offers the CRYSTAL input for it; upload the CRYSTAL output as well and
it computes the internal ADPs and runs SHADE3 in one go.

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
`unit_weights=False`, `internal="add"` (SHADE3 input: do not subtract the internal ADPs
from the non-H atoms).

```python
from shade_adp import crystal, crystal_input, extract

deck = crystal_input.crystal_input("structure.cif").text           # CRYSTAL input
internal = crystal.internal_from_crystal("structure.out", "structure.cif")
result = shade_adp.run(internal.cif)                                 # SHADE3
neutron = extract.extract("neutron.cif", target="structure.cif")     # neutron route
result = shade_adp.run(neutron.cif)
```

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

## SHADE3: internal motion of your own compound

SHADE3 (Madsen & Hoser 2014) keeps the TLS analysis but takes the internal motion from
your compound instead of the library. When internal ADPs are given for the non-H atoms,
they are subtracted from the observed ADPs before the TLS fit, so that the TLS model
describes only the rigid-body motion, and the internal motion of each H atom is added to
the TLS motion at its position. There are three routes.

### 1. Periodic DFT with CRYSTAL

```
shade-adp crystal-input structure.cif               # writes structure.d12
crystal < structure.d12 > structure.out             # CRYSTAL23 or CRYSTAL17
shade-adp crystal structure.out structure.cif --run
```

`crystal-input` writes a CRYSTAL input that optimises the atomic positions with the cell
fixed at the experimental one, then computes the frequencies at the Γ point
(B3LYP-D3 / pob-TZVP-rev2 by default; `--functional`, `--basis`, `--shrink`,
`--crystal 17`). CRYSTAL is given the space-group number, so a CIF in another setting
(P2₁/n, I2/a, Pna2₁ in another axis order, a shifted origin, R on rhombohedral axes, …)
is transformed to CRYSTAL's setting first; the report says how. Partial occupancy is
not supported.

`crystal` reads the frequencies and normal modes, removes the lowest modes as rigid-body
motion (6 per molecule in the cell, 5 for a linear molecule, 3 for a single-atom ion;
`--cut-modes N` or `--cutoff CM-1` to choose otherwise), and computes the internal ADP of
each atom at the temperature of the CIF (`-T` to change). The atoms of the calculation are
matched to those of your CIF whatever the setting, origin, atom order or labels. It writes
`structure_internal.cif` (your CIF plus `_atom_site_internal_U_ij` columns), and with
`--run` also runs SHADE on it.

The CRYSTAL keywords and the space-group convention were checked with CRYSTAL23 (all 230
space groups, and a complete run for HCN, which is included as an example with its
output). CRYSTAL17 has not been tested.

### 2. A neutron structure of the same compound

```
shade-adp extract neutron.cif --to structure.cif --run
```

A TLS fit to the neutron ADPs of the non-H atoms gives the rigid-body part of the
neutron H-atom ADPs; the rest is the internal motion. With `--to`, this is transferred
atom by atom to your X-ray structure (same compound and phase; matched by position, in
any setting) as internal mean-square displacements along the bond, out of plane and in
plane. Without `--to`, or in addition, the type averages are written as a library
(`--library-out lib.json`) that can be used for related compounds with
`shade-adp other.cif --library lib.json`. The temperatures of the two experiments should
be similar, in particular for methyl groups.

### 3. Values in the CIF

Internal mean-square displacements of single H atoms (Å², or wavenumbers with
`_shade_internal_msd_units cm-1`), replacing the library for those atoms:

```
loop_
_shade_internal_msd_label
_shade_internal_msd_bond
_shade_internal_msd_out_of_plane
_shade_internal_msd_in_plane
H1  0.0050 0.0150 0.0145
```

or full internal ADP tensors as extra columns of the `_atom_site_aniso` loop
(`_atom_site_internal_U_11` … `_U_23`, `?` for none), as `shade-adp crystal` writes them.
`_shade_no_int_non-H yes` (command line `--no-subtract`) fits the TLS model to the
observed non-H ADPs without subtracting the internal part. The CIF items of the old SHADE3
server are also read.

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
- for SHADE3: A. Ø. Madsen & A. A. Hoser (2014). SHADE3 server: a streamlined approach to
  estimate H-atom anisotropic displacement parameters using periodic *ab initio*
  calculations or experimental information. *J. Appl. Cryst.* **47**, 2100–2104.
  doi:[10.1107/S1600576714022973](https://doi.org/10.1107/S1600576714022973)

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
(*Acta Cryst.* (2010) E**66**, o844). For SHADE3, `hcn.cif` (a test structure with
idealised positions, given in the non-standard setting I m 2 m) comes with the output of
a CRYSTAL23 frequency calculation, `hcn_crystal23.out`.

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
