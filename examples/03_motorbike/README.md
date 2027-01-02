# Example 3 — the OpenFOAM motorBike tutorial mesh

Mesh: OpenFOAM's own `incompressible/simpleFoam/motorBike` tutorial (ESI v2606), built with the tutorial's own mesh
steps and **not modified**: 353,830 cells, 37,913 of them not readable by SU2. The mesh is not stored here; `run.sh`
builds it from your OpenFOAM installation.

## Try it

```bash
source /usr/lib/openfoam/openfoam2606/etc/bashrc     # your OpenFOAM
pip install of2su2
./run.sh
```

`run.sh`: builds the mesh (`surfaceFeatureExtract`, `blockMesh`, `snappyHexMesh` on 6 cores, as the tutorial's
`Allrun`), converts it (`su2/motorBike.su2`), draws the sections below, and lets SU2 read the mesh (if `SU2_CFD` is
on PATH).

Summary on screen (excerpt, [full](results/of2su2_summary.txt)):

```text
  valid: YES (non-positive elements 0, unmatched faces 0, zero-thickness wall face pairs 2 (OpenFOAM mesh: 2; SU2 re-orients one face of each))
  SU2 orthogonality min -8.7° (points < 20°: 1776, < 25°: 3020), CV face AR max 10614, sub-volume ratio max 197614
  SU2 orientation check (as SU2 v8.5.0 does it): flips 0, distorted 56; boundary quads flips 1, distorted 331; boundary triangles flips 1
```

## What changes

![section y = 0](results/section_y0.png)

Left: OpenFOAM mesh, pink = cells SU2 cannot read. Right: SU2 mesh. Readable cells are kept as they are.

| OpenFOAM cell | cells | becomes |
|---|---|---|
| hexahedron with hanging nodes | 18,997 | pyramids, tetrahedra, prisms, hexahedra (transition patterns) |
| prism with polygonal caps | 4,111 | prisms |
| tet-wedge on a wall | 1,598 | one pyramid |
| other thin wall cell with a poor centre point | 1,121 | pyramids, tetrahedra from one of its own corners |
| other polyhedron, other tet-wedge | 12,086 | pyramids, tetrahedra around one added point |
| hexahedron, prism at a sharp wall edge or next to a split cell | 12 | pyramids, tetrahedra around one added point |
| hexahedron, prism, pyramid, tetrahedron | 315,905 | unchanged |

Result: 607,102 elements, 13,239 added points. No element is inverted.

![zoom](results/zoom_tet_hanging_nodes.png)

A cell from this mesh that has no valid centre point: a tetrahedron with two hanging nodes moved off its edges.
of2su2 splits its faces so that this cell and its neighbours stay valid.

## SU2 reads it

`su2/read_mesh.cfg` (1 iteration), SU2 v8.6.0 ([log excerpt](results/su2_read_mesh.txt)):

```text
There has been a re-orientation of 1 TRIANGLE surface elements.
There has been a re-orientation of 1 QUADRILATERAL surface elements.
```

These 2 are the mesh's zero-thickness walls (`fr-mud-guard` / `fr-mud-guard-shadow`, `rider-body`): two wall faces
with the same points. SU2 gives every wall face one element, so it turns one face of each pair. They exist in the
OpenFOAM mesh; nothing else is re-oriented.

## About this mesh

The tutorial mesh is made to run fast, not for quality: 15.6–31 mm cells on the bike, 1 wall layer, thin sheet
parts. OpenFOAM's `checkMesh` reports "Failed 1 mesh checks" (15 highly skewed faces). The lowest SU2 orthogonality
(−8.7°) is at points of unchanged OpenFOAM hexahedra.
