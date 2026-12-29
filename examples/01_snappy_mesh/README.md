# Example 1 — convert a snappyHexMesh mesh

Mesh: [`../meshes/blade_box/conformal`](../meshes/blade_box/) — snappyHexMesh blade case, 43,062 cells. 5,370 of them
cannot be read by SU2 (hexahedra with hanging nodes, prisms with polygonal caps, other polyhedra).

## Try it

```bash
pip install of2su2
of2su2 ../meshes/blade_box/conformal blade_box.su2
```

Summary on screen (excerpt):

```text
  valid: YES (non-positive elements 0, unmatched faces 0)
  SU2 orthogonality min 15.0° (points < 20°: 8, < 25°: 35), CV face AR max 173, sub-volume ratio max 357
  SU2 orientation check (as SU2 v8.5.0 does it): flips 0, distorted 0; boundary quads flips 0, distorted 2; boundary triangles flips 0
```

Files: `blade_box.su2` (for SU2), `blade_box.su2.json` (full report), `blade_box.su2.info.json` (patches, zones).

## What changes

![blade section](results/section_blade.png)

Left: OpenFOAM mesh, pink = cells SU2 cannot read. Right: SU2 mesh. Readable cells are kept as they are.

| OpenFOAM cell (blade_box) | cells | becomes | added vertices |
|---|---|---|---|
| hexahedron with hanging nodes | 4,932 | pyramids, tetrahedra, prisms | 127 |
| prism with polygonal caps | 380 | prisms | 0 |
| other polyhedron | 58 | pyramids, tetrahedra | 58 |
| hexahedron, prism | 37,692 | unchanged | 0 |

The elements fill each cell exactly; no element is inverted.

![cell types](results/rotor_cut/gallery.png)

One cell of each type from a 13.7 M-cell snappyHexMesh rotor mesh, and the SU2 elements it becomes.

## Check with SU2 (optional)

```bash
cp blade_box.su2 mesh.su2
SU2_CFD ../../su2/su2_mesh_quality.cfg      # SU2 writes its mesh quality to flow.vtk
of2su2 --check mesh.su2 --vtk flow.vtk     # -> vs SU2 output: MATCH
```

![quality match](results/quality_match.png)

of2su2's quality numbers equal SU2's at every vertex.

Flow solution: copy `blade_box.su2` into `su2/` and run `SU2_CFD rotor_single_zone.cfg` there (Euler, rotating
frame, 300 iterations).

## More detail (optional)

`python3 cell_report.py ../meshes/blade_box/conformal results/blade_box` writes a table and figures for every converted
cell: [blade_box](results/blade_box/cells_report.md), [rotor_cut](results/rotor_cut/cells_report.md) (all 64 cell
shapes of the rotor mesh). `./run.sh` repeats all steps.
