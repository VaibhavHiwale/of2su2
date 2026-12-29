# Example 2 — rotor with an MRF zone

Mesh: [`../meshes/blade_box/mrf2zone`](../meshes/blade_box/) — the blade of example 1 inside a rotating cellZone.
SU2 needs the rotating zone as a separate zone. of2su2 writes one SU2 zone per region separated in OpenFOAM.

## 1. Separate the zone in OpenFOAM (already done for this mesh)

```bash
createBaffles -overwrite                  # faceZone -> cyclicAMI pair AMI1 / AMI2
mergeOrSplitBaffles -split -overwrite     # two separate regions
```

Dictionary: [`testcases/blade_box/system/createBafflesDict`](../../testcases/blade_box/system/createBafflesDict).

## 2. Convert

```bash
of2su2 ../meshes/blade_box/mrf2zone mrf.su2                        # interface faces kept
of2su2 ../meshes/blade_box/mrf2zone mrf_tri.su2 --tri-interface    # interface faces triangulated
```

Summary on screen (excerpt):

```text
zone rotating: 42,404 points, 61,106 elements, markers blade_wall, blade_root_cap, blade_tip_cap, AMI1
zone rest: 13,092 points, 18,902 elements, markers farfield, AMI2
interface rotating | rest: markers AMI1 / AMI2 (coupled patches (cyclicAMI))
```

![interface](results/interface.png)

Use `mrf.su2` with `KIND_INTERPOLATION= NEAREST_NEIGHBOR`, `mrf_tri.su2` with `WEIGHTED_AVERAGE` (SU2 needs
triangles on the interface for it).

## 3. Run SU2

```bash
cp mrf.su2 blade_box_mrf.su2 && SU2_CFD master_NN.cfg            # NEAREST_NEIGHBOR, 300 iterations
cp mrf_tri.su2 blade_box_mrf_tri.su2 && SU2_CFD master_WA.cfg    # WEIGHTED_AVERAGE
```

For your own case change:

| file | line | set to |
|---|---|---|
| `master_*.cfg` | `MESH_FILENAME` | your `.su2` file |
| `master_*.cfg` | `MARKER_EULER`, `MARKER_FAR` (or your boundary conditions) | your patch names |
| `master_*.cfg` | `MARKER_ZONE_INTERFACE`, `MARKER_FLUID_INTERFACE` | your interface patch pair |
| `zone_rotating.cfg` | `ROTATION_RATE`, `MOTION_ORIGIN` | rotation vector [rad/s] and axis point |

Settings follow SU2's test cases `rotating/caradonna_tung` and `sliding_interface/pipe`.
