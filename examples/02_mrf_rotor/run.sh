#!/bin/sh
# Example 2: rotor in an MRF zone separated in OpenFOAM (cyclicAMI pair AMI1/AMI2) -> two SU2 zones.
# Needs python3 + numpy (+ matplotlib for the figure); SU2_CFD on PATH for the runs (300 iterations each).
cd "${0%/*}" || exit 1
PY=${PYTHON:-python3}
ROOT=../..
MESH=$ROOT/examples/meshes/blade_box/mrf2zone
mkdir -p results
$PY $ROOT/of2su2.py $MESH blade_box_mrf.su2 || exit 1                         # for NEAREST_NEIGHBOR
$PY $ROOT/of2su2.py $MESH blade_box_mrf_tri.su2 --tri-interface || exit 1     # for WEIGHTED_AVERAGE
$PY ../plot_mesh_section.py iface $MESH results/interface.png || exit 1
command -v SU2_CFD >/dev/null || { echo "SU2_CFD not found: runs skipped"; exit 0; }
mkdir -p NN WA
cp master_NN.cfg zone_*.cfg blade_box_mrf.su2 NN/ && ( cd NN && SU2_CFD master_NN.cfg > log.SU2_CFD 2>&1 ) || exit 1
cp master_WA.cfg zone_*.cfg blade_box_mrf_tri.su2 WA/ && ( cd WA && SU2_CFD master_WA.cfg > log.SU2_CFD 2>&1 ) || exit 1
tail -n 1 NN/history_0.csv WA/history_0.csv
