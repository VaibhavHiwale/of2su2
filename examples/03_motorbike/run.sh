#!/bin/sh
# Example 3: the OpenFOAM motorBike tutorial mesh, unchanged -> SU2.
# Step 1 needs OpenFOAM (ESI; v2606 tested) sourced. python3 + numpy + matplotlib. SU2_CFD only for step 4.
cd "${0%/*}" || exit 1
PY=${PYTHON:-python3}
ROOT=../..
# 1. the tutorial mesh, built with the tutorial's own mesh steps (incompressible/simpleFoam/motorBike, Allrun)
if [ ! -f motorBike/constant/polyMesh/owner ]; then
    [ -n "$FOAM_TUTORIALS" ] || { echo "OpenFOAM not sourced (FOAM_TUTORIALS unset)"; exit 1; }
    cp -r "$FOAM_TUTORIALS"/incompressible/simpleFoam/motorBike motorBike || exit 1
    ( cd motorBike || exit 1
      mkdir -p constant/triSurface
      cp -f "$FOAM_TUTORIALS"/resources/geometry/motorBike.obj.gz constant/triSurface/
      surfaceFeatureExtract > log.surfaceFeatureExtract 2>&1 &&
      blockMesh > log.blockMesh 2>&1 &&
      decomposePar -decomposeParDict system/decomposeParDict.6 > log.decomposePar 2>&1 &&
      mpirun -np 6 snappyHexMesh -parallel -overwrite -decomposeParDict system/decomposeParDict.6 \
          > log.snappyHexMesh 2>&1 &&
      reconstructParMesh -constant > log.reconstructParMesh 2>&1 && rm -rf processor* ) || exit 1
    ( cd motorBike && checkMesh -constant > log.checkMesh 2>&1 )
fi
mkdir -p results
# 2. the SU2 mesh
$PY $ROOT/of2su2.py motorBike su2/motorBike.su2 | tee results/of2su2_summary.txt || exit 1
# 3. sections OpenFOAM | SU2
$PY ../plot_mesh_section.py planes motorBike results planes.json || exit 1
command -v SU2_CFD >/dev/null || { echo "SU2_CFD not found: step 4 skipped"; exit 0; }
# 4. SU2 reads the mesh (1 iteration): its orientation messages and mesh-quality table
( cd su2 && SU2_CFD read_mesh.cfg > log.read_mesh 2>&1 ) || exit 1
grep -E "re-orientation|distorted|Orthogonality|Aspect Ratio|Volume Ratio|Exit Success" su2/log.read_mesh \
    | tee results/su2_read_mesh.txt
