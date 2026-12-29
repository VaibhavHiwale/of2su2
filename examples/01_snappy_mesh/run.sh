#!/bin/sh
# Example 1: snappyHexMesh cells SU2 cannot read -> SU2 elements, checked cell by cell.
# Needs python3 + numpy + matplotlib. SU2 (SU2_CFD on PATH) only for steps 4-5.
cd "${0%/*}" || exit 1
PY=${PYTHON:-python3}
ROOT=../..
MESH=$ROOT/examples/meshes/blade_box/conformal
mkdir -p results su2
# 1. cell-by-cell reports and figures
$PY cell_report.py $MESH results/blade_box --title blade_box || exit 1
$PY cell_report.py $ROOT/testcases/rotor_cut results/rotor_cut --title rotor_cut || exit 1
# 2. section through the blade: OpenFOAM vs SU2
$PY ../plot_mesh_section.py blade $MESH results/section_blade.png || exit 1
# 3. the SU2 mesh
$PY $ROOT/of2su2.py $MESH su2/blade_box.su2 || exit 1
command -v SU2_CFD >/dev/null || { echo "SU2_CFD not found: steps 4-5 skipped"; exit 0; }
# 4. SU2's own mesh-quality output, compared vertex by vertex
( cd su2 && cp blade_box.su2 mesh.su2 && SU2_CFD ../../../su2/su2_mesh_quality.cfg > log.mesh_quality 2>&1 ) || exit 1
$PY $ROOT/of2su2.py --check su2/mesh.su2 --vtk su2/flow.vtk | tee results/su2_quality_check.txt
$PY plot_quality_match.py su2/mesh.su2 su2/flow.vtk results/quality_match.png
# 5. flow solution on the converted mesh (Euler, rotating frame; the reference run of example 2)
( cd su2 && SU2_CFD rotor_single_zone.cfg > log.rotor_single_zone 2>&1 ) && tail -n 1 su2/history.csv
