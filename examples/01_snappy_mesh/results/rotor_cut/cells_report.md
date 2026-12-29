# rotor_cut: OpenFOAM cells SU2 cannot use, and what of2su2 makes of them

OpenFOAM cells: 2,441. Native (written unchanged): 47 prism, 1,089 hex. Converted: 1,305.

Validity of the whole SU2 mesh: non-positive elements **0**, unmatched faces **0**, faces used more than twice **0**, element volume sum / domain volume **1.000000000000**.

| family | cells | shapes | SU2 elements produced | per cell | cells with an added point | max volume error per cell | SU2 orthogonality min / 1 % / median [deg] |
|---|---|---|---|---|---|---|---|
| hanging-node hex | 796 | 40 | 108 hex, 737 prism, 4,374 pyramid, 3,827 tet | 11.36 | 216 (216 points) | 1.2e-13 | 22.5 / 42.5 / 67.7 |
| polygonal prism | 318 | 4 | 1,082 prism | 3.4 | 0 (0 points) | 1.3e-13 | 42.0 / 50.5 / 72.4 |
| polyhedron | 191 | 34 | 862 pyramid, 1,654 tet | 13.17 | 191 (191 points) | 5.4e-13 | 11.9 / 22.8 / 62.3 |
| *native cells, for reference* | 1,136 | | unchanged | 1 | 0 | 0 | 8.8 / 50.1 / 79.1 |

Volume error per cell = |sum of the volumes of the SU2 elements made from the cell - cell volume| / cell volume, with the cell's polygon faces triangulated as of2su2 writes them: the elements fill every cell exactly (machine precision). Warped polygon faces have no unique surface; OpenFOAM uses a fan about the face centre, of2su2 one triangulation shared by both cells (conformal). Against OpenFOAM's surface the converted cells differ by hanging-node hex: median 1.6e-02, max 8.5e-02, polygonal prism: median 3.3e-06, max 5.8e-02, polyhedron: median 1.4e-02, max 1.1e-01. At an interior face this volume moves to the neighbour (both use the same triangles). At boundary polygon faces (2,003 here) the domain surface follows the triangulation: domain volume changes by 2.1e-03 relative to OpenFOAM's surface, and the SU2 elements fill the triangulated domain to 2e-15.

SU2 quality is computed exactly as SU2 does it (dual control volumes; see the of2su2 README), at the points the cells of a family use.

Families: **hanging-node hex** = hexahedron with hanging nodes on its faces (snappy 2:1 refinement transition); **polygonal prism** = prism with polygonal caps (wall layer grown over a split face); **polyhedron** = other polyhedron (snapped / layer-collapse cell, triangle or polygon faces).

## Effect of the conversion options on the whole SU2 mesh

The mixed-element hanging-node patterns avoid most added points; the optional point optimisation moves only added centre points and never makes the aspect ratio or volume ratio worse (optimised mesh still valid: non-positive elements 0, unmatched faces 0).

| | added points | SU2 elements | orthogonality min [deg] | points < 25 deg | aspect ratio max | volume ratio max |
|---|---|---|---|---|---|---|
| centre point only (`--no-patterns`) | 987 | 19,354 | 8.8 | 36 | 133 | 1490 |
| default (mixed-element patterns) | 407 | 13,780 | 8.8 | 35 | 133 | 1490 |
| default + `--opt-vr 1000 --opt-apex 40` | 407 | 13,780 | 8.8 | 30 | 133 | 1490 |
