# Examples

| example | shows |
|---|---|
| [01_snappy_mesh](01_snappy_mesh/) | convert a snappyHexMesh mesh, check it with SU2 |
| [02_mrf_rotor](02_mrf_rotor/) | rotor in an MRF zone → two SU2 zones with an interface |
| [03_motorbike](03_motorbike/) | OpenFOAM's motorBike tutorial mesh, unchanged → SU2 (needs OpenFOAM to build it) |

Examples 1–2: meshes included ([meshes/blade_box](meshes/blade_box/)), no OpenFOAM needed. SU2 steps tested with SU2 v8.5.0.

![workflow](workflow.png)

## Use it on your own case

1. `pip install of2su2`
2. `of2su2 path/to/case mesh.su2` — the summary must say `valid: YES`. Check the `NOT carried over` lines.
3. Rotating zone (MRF): separate it in OpenFOAM first (`createBaffles` + `mergeOrSplitBaffles -split`, see
   [example 2](02_mrf_rotor/)). Each region becomes an SU2 zone.
4. Low orthogonality in the summary: add `--opt-apex 40 --opt-vr 1000`.
5. SU2 config: marker names are your OpenFOAM patch names (renames are listed in `mesh.su2.info.json`). Start from the
   example configs.
6. Optional: confirm the quality with SU2 (`su2/su2_mesh_quality.cfg`, then `of2su2 --check mesh.su2 --vtk flow.vtk`).
