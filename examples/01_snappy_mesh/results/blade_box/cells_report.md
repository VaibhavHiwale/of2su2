# blade_box: OpenFOAM cells SU2 cannot use, and what of2su2 makes of them

OpenFOAM cells: 43,062. Native (written unchanged): 516 prism, 37,176 hex. Converted: 5,370.

Validity of the whole SU2 mesh: non-positive elements **0**, unmatched faces **0**, faces used more than twice **0**, element volume sum / domain volume **1.000000000000**.

| family | cells | shapes | SU2 elements produced | per cell | cells with an added point | max volume error per cell | SU2 orthogonality min / 1 % / median [deg] |
|---|---|---|---|---|---|---|---|
| hanging-node hex | 4,932 | 8 | 1,676 prism, 24,468 pyramid, 14,652 tet | 8.27 | 127 (127 points) | 8.8e-15 | 15.0 / 68.4 / 81.5 |
| polygonal prism | 380 | 1 | 1,140 prism | 3.0 | 0 (0 points) | 1.1e-14 | 54.7 / 65.0 / 78.8 |
| polyhedron | 58 | 5 | 296 pyramid, 84 tet | 6.55 | 58 (58 points) | 2.3e-14 | 21.1 / 22.1 / 71.7 |
| *native cells, for reference* | 37,692 | | unchanged | 1 | 0 | 0 | 48.2 / 66.4 / 84.9 |

Volume error per cell = |sum of the volumes of the SU2 elements made from the cell - cell volume| / cell volume, with the cell's polygon faces triangulated as of2su2 writes them: the elements fill every cell exactly (machine precision). Warped polygon faces have no unique surface; OpenFOAM uses a fan about the face centre, of2su2 one triangulation shared by both cells (conformal). Against OpenFOAM's surface the converted cells differ by hanging-node hex: median 3.0e-04, max 1.1e-01, polygonal prism: median 4.2e-14, max 4.9e-06, polyhedron: median 5.2e-15, max 1.1e-01. At an interior face this volume moves to the neighbour (both use the same triangles). At boundary polygon faces (148 here) the domain surface follows the triangulation: domain volume changes by 3.0e-08 relative to OpenFOAM's surface, and the SU2 elements fill the triangulated domain to 1e-13.

SU2 quality is computed exactly as SU2 does it (dual control volumes; see the of2su2 README), at the points the cells of a family use.

Families: **hanging-node hex** = hexahedron with hanging nodes on its faces (snappy 2:1 refinement transition); **polygonal prism** = prism with polygonal caps (wall layer grown over a split face); **polyhedron** = other polyhedron (snapped / layer-collapse cell, triangle or polygon faces).

## Effect of the conversion options on the whole SU2 mesh

The mixed-element hanging-node patterns avoid most added points; the optional point optimisation moves only added centre points and never makes the aspect ratio or volume ratio worse (optimised mesh still valid: non-positive elements 0, unmatched faces 0).

| | added points | SU2 elements | orthogonality min [deg] | points < 25 deg | aspect ratio max | volume ratio max |
|---|---|---|---|---|---|---|
| centre point only (`--no-patterns`) | 4,990 | 118,068 | 15.0 | 54 | 173 | 357 |
| default (mixed-element patterns) | 185 | 80,008 | 15.0 | 35 | 173 | 357 |
| default + `--opt-vr 1000 --opt-apex 40` | 185 | 80,008 | 20.8 | 25 | 173 | 357 |
