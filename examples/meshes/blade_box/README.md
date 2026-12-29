# blade_box meshes (prebuilt, OpenFOAM v2606, binary polyMesh)

Built from `testcases/blade_box` (blockMesh + snappyHexMesh with 2:1 refinement, 3 wall layers on the blade, an MRF
cylinder as faceZone). Included so the examples run without OpenFOAM.

| folder | how | cells | zones |
|---|---|---|---|
| `conformal/` | `testcases/blade_box/Allrun` up to `snappyHexMesh` | 43,062 (37,176 hex, 516 prism, 5,370 polyhedra) | cellZone `rotating` inside the mesh (conformal faceZone) |
| `mrf2zone/` | same + `createBaffles` + `mergeOrSplitBaffles -split` | 43,062 | two separated regions joined by the cyclicAMI pair `AMI1`/`AMI2` |

`checkMesh -allTopology -allGeometry` reports 2 cells with a small determinant and 3,498 concave cells (typical for
snappyHexMesh meshes with wall layers); these cells are part of what the examples convert.
