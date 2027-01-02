"""Regression tests for of2su2 (run: python3 -m pytest -q tests/).  Needs only numpy + pytest; uses the tracked rotor test cut."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import of2su2 as P  # noqa: E402

ROTOR = ROOT / "testcases" / "rotor_cut"
E2I = P._MOT_E2I
UNIT = np.array([[i % 3, i // 9, (i // 3) % 3] for i in E2I], float) / 2.0     # MixedOcTree 27 points on a unit cube


def test_pattern_table_complete_and_valid():
    """All 325 MixedOcTree patterns: every element strictly valid (VTK orientation), Σ volume = 1, conformal inside."""
    assert len(P.MOT_PATTERNS) == 325
    assert len(P._MOT_ROT) == 24
    for mask, els in P.MOT_PATTERNS.items():
        T = np.array([P._MOT_VTK[len(e)] for e in els])
        N = np.full((len(els), 8), -1, np.int64)
        for i, e in enumerate(els):
            N[i, :len(e)] = e
        assert P.element_min_subvol(UNIT, N, T).min() > 0, mask
        assert abs(P.element_volumes(UNIT, N, T).sum() - 1.0) < 1e-12, mask
        F, _ = P.element_faces(N, T)
        keys = [tuple(sorted(f[f >= 0])) for f in F]
        _, cnt = np.unique(np.array([k + (-1,) * (4 - len(k)) for k in keys]), axis=0, return_counts=True)
        assert cnt.max() <= 2, mask


def test_single_hex_unchanged(tmp_path):
    """A plain hex cell must come out as one native hex with the same 8 points."""
    pm = tmp_path / "constant" / "polyMesh"
    pm.mkdir(parents=True)
    pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    hdr = lambda cls, obj, note="": ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " + cls + ";\n"
                                     + (f'    note "{note}";\n' if note else "") + f"    object {obj};\n}}\n")
    (pm / "points").write_text(hdr("vectorField", "points") + "8\n(\n" + "".join(f"({x} {y} {z})\n" for x, y, z in pts) + ")\n")
    (pm / "faces").write_text(hdr("faceList", "faces") + "6\n(\n" + "".join(f"4({' '.join(map(str, f))})\n" for f in faces) + ")\n")
    (pm / "owner").write_text(hdr("labelList", "owner", "nPoints:8 nCells:1 nFaces:6 nInternalFaces:0") + "6\n(\n" + "0\n" * 6 + ")\n")
    (pm / "neighbour").write_text(hdr("labelList", "neighbour") + "0\n(\n)\n")
    (pm / "boundary").write_text(hdr("polyBoundaryMesh", "boundary") +
                                 "1\n(\n    walls\n    {\n        type wall;\n        nFaces 6;\n        startFace 0;\n    }\n)\n")
    rep = P.convert(tmp_path, tmp_path / "hex.su2", log=lambda *a: None)
    part = rep["parts"]["all"]
    assert rep["native"]["hex"] == 1 and rep["decomposed_cells"] == 0
    assert part["elements"] == 1 and part["points"] == 8 and part["n_nonpositive"] == 0
    assert abs(part["sum_volume"] - 1.0) < 1e-12
    assert part["su2_quality"]["orth_min_deg"] > 89.999


@pytest.fixture(scope="module")
def rotor(tmp_path_factory):
    out = tmp_path_factory.mktemp("rotor") / "rotor_cut.su2"
    return P.convert(ROTOR, out, log=lambda *a: None), out


def test_rotor_cut_valid_and_conformal(rotor):
    """Cut of a snappyHexMesh rotor mesh: no element with volume ≤ 0, every face matched, volume sum = domain volume."""
    rep, _ = rotor
    part = rep["parts"]["all"]
    assert part["n_nonpositive"] == 0
    assert part["faces_used_more_than_twice"] == 0 and part["faces_once_not_on_marker_or_reverse"] == 0
    assert abs(part["sum_volume"] - part["boundary_volume"]) < 1e-9 * abs(part["boundary_volume"])
    assert rep["mixedoctree_pattern_cells"] > 500 and rep["polygonal_prisms_split"] > 300


def test_rotor_cut_quality_not_worse_than_recorded(rotor):
    """Recorded reference quality: orth min 8.8°, ≤ 7 points < 20°, ≤ 35 < 25°, AR ≤ 133, VR ≤ 1490."""
    q = rotor[0]["parts"]["all"]["su2_quality"]
    assert q["orth_min_deg"] >= 8.8 - 0.05
    assert q["points_orth_lt_20"] <= 7 and q["points_orth_lt_25"] <= 35
    assert q["ar_max"] <= 133.5 and q["vr_max"] <= 1490.5


def test_check_reads_back_same_quality(rotor):
    """`--check` on the written .su2 file gives the same quality values as the conversion."""
    rep, out = rotor
    chk = P.check_su2(out)
    a, b = rep["parts"]["all"]["su2_quality"], chk["su2_quality"]
    assert chk["n_nonpositive"] == 0
    for k in ("orth_min_deg", "ar_max", "vr_max"):
        assert abs(a[k] - b[k]) <= 1e-6 * max(1.0, abs(a[k])), k


def _two_hex_case(tmp_path):
    """2 hexes along x; cellZone 'spin' = cell 0; internal faceZone 'iface' = the shared face; pointZone 'pz'; a set."""
    pm = tmp_path / "constant" / "polyMesh"; (pm / "sets").mkdir(parents=True)
    pid = lambda i, j, k: i * 4 + j * 2 + k
    pts = [(i, j, k) for i in range(3) for j in range(2) for k in range(2)]
    F = [[pid(1, 0, 0), pid(1, 1, 0), pid(1, 1, 1), pid(1, 0, 1)]]                       # internal, +x (owner 0)
    for i in (0, 1):
        side = [[pid(i, 0, 0), pid(i, 0, 1), pid(i, 1, 1), pid(i, 1, 0)]] if i == 0 else \
               [[pid(2, 0, 0), pid(2, 1, 0), pid(2, 1, 1), pid(2, 0, 1)]]
        F += side + [[pid(i, 0, 0), pid(i + 1, 0, 0), pid(i + 1, 0, 1), pid(i, 0, 1)],
                     [pid(i, 1, 0), pid(i, 1, 1), pid(i + 1, 1, 1), pid(i + 1, 1, 0)],
                     [pid(i, 0, 0), pid(i, 1, 0), pid(i + 1, 1, 0), pid(i + 1, 0, 0)],
                     [pid(i, 0, 1), pid(i + 1, 0, 1), pid(i + 1, 1, 1), pid(i, 1, 1)]]
    own = [0] + [0] * 5 + [1] * 5
    hdr = lambda cls, obj, note="": ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " + cls + ";\n"
                                     + (f'    note "{note}";\n' if note else "") + f"    object {obj};\n}}\n")
    (pm / "points").write_text(hdr("vectorField", "points") + f"{len(pts)}\n(\n" + "".join(f"({x} {y} {z})\n" for x, y, z in pts) + ")\n")
    (pm / "faces").write_text(hdr("faceList", "faces") + f"{len(F)}\n(\n" + "".join(f"4({' '.join(map(str, f))})\n" for f in F) + ")\n")
    (pm / "owner").write_text(hdr("labelList", "owner", "nPoints:12 nCells:2 nFaces:11 nInternalFaces:1") + "11\n(\n" + "".join(f"{o}\n" for o in own) + ")\n")
    (pm / "neighbour").write_text(hdr("labelList", "neighbour") + "1\n(\n1\n)\n")
    (pm / "boundary").write_text(hdr("polyBoundaryMesh", "boundary") + "2\n(\n"
                                 "    walls\n    {\n        type wall;\n        inGroups 1(wall);\n        nFaces 5;\n        startFace 1;\n    }\n"
                                 "    outer\n    {\n        type patch;\n        nFaces 5;\n        startFace 6;\n    }\n)\n")
    (pm / "cellZones").write_text(hdr("regIOobject", "cellZones") + "1\n(\nspin\n{\n    type cellZone;\n    cellLabels List<label> 1(0);\n}\n)\n")
    (pm / "faceZones").write_text(hdr("regIOobject", "faceZones") + "1\n(\niface\n{\n    type faceZone;\n    faceLabels List<label> 1(0);\n"
                                  "    flipMap List<bool> 1(0);\n}\n)\n")
    (pm / "pointZones").write_text(hdr("regIOobject", "pointZones") + "1\n(\npz\n{\n    type pointZone;\n    pointLabels List<label> 1(0);\n}\n)\n")
    (pm / "sets" / "someSet").write_text("dummy\n")
    return tmp_path


def test_conformal_zone_stays_one_zone(tmp_path):
    """Conformal cellZone boundary (internal faceZone, no baffles): of2su2 does NOT split the mesh
    → ONE SU2 zone; the cellZone is reported with the reason; every other polyMesh item written or listed."""
    case = _two_hex_case(tmp_path)
    out = tmp_path / "two.su2"
    rep = P.convert(case, out, log=lambda *a: None)
    txt = out.read_text()
    assert not txt.startswith("NZONE") and rep["parts"]["all"]["n_nonpositive"] == 0
    info = rep["info"]
    nc = " ".join(info["not_carried_over"])
    assert "cellZone 'spin'" in nc and "conformal in OpenFOAM" in nc and "createBaffles" in nc
    assert "pointZone 'pz'" in nc and "sets/someSet" in nc
    assert {m["openfoam_patch"]: m["type"] for m in info["markers"]} == {"walls": "wall", "outer": "patch"}
    assert info["markers"][0]["inGroups"] == ["wall"]
    assert (tmp_path / "two.su2.info.json").is_file()


def test_baffled_zones_become_su2_zones(tmp_path):
    """Baffled in OpenFOAM (cyclicAMI pair, duplicated points) → one SU2 zone per cellZone + rest, AMI patches as the
    interface markers, nothing added by of2su2."""
    case = _ami_two_hex_case(tmp_path)
    out = tmp_path / "ami.su2"
    rep = P.convert(case, out, log=lambda *a: None)
    txt = out.read_text()
    assert txt.startswith("NZONE= 2") and txt.count("IZONE=") == 2
    assert set(rep["parts_order"]) == {"spin", "rest"}
    it = rep["info"]["interfaces"]
    assert len(it) == 1 and it[0]["kind"].startswith("coupled patches") and set(it[0]["markers"]) == {"AMI1", "AMI2"}
    for z in rep["parts"].values():
        assert z["n_nonpositive"] == 0 and z["faces_once_not_on_marker_or_reverse"] == 0


def test_single_zone_lists_dropped_zones(tmp_path):
    """`--single-zone` writes one zone and lists the cellZone and faceZone it leaves out."""
    case = _two_hex_case(tmp_path)
    rep = P.convert(case, tmp_path / "one.su2", single_zone=True, log=lambda *a: None)
    nc = " ".join(rep["info"]["not_carried_over"])
    assert "cellZone 'spin'" in nc and "faceZone 'iface'" in nc
    assert not (tmp_path / "one.su2").read_text().startswith("NZONE")


def _hdr(cls, obj, note=""):
    return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " + cls + ";\n"
            + (f'    note "{note}";\n' if note else "") + f"    object {obj};\n}}\n")


def _ami_two_hex_case(tmp_path, stretch=1.0):
    """2 hexes along x, baffled at x = 1 (AMI1 on cell 0, AMI2 on cell 1, duplicated coincident points, as after
    createBaffles + mergeOrSplitBaffles -split); cellZone 'spin' = cell 0. stretch scales y (non-square interface)."""
    pm = tmp_path / "constant" / "polyMesh"; pm.mkdir(parents=True)
    pa = lambda i, j, k: i * 4 + j * 2 + k                      # cell 0 points, x in {0, 1}
    pb = lambda i, j, k: 8 + (i - 1) * 4 + j * 2 + k            # cell 1 points, x in {1, 2}
    pts = [(i, j * stretch, k) for i in (0, 1) for j in range(2) for k in range(2)] + \
          [(i, j * stretch, k) for i in (1, 2) for j in range(2) for k in range(2)]
    def sides(p, i):
        return [[p(i, 0, 0), p(i + 1, 0, 0), p(i + 1, 0, 1), p(i, 0, 1)], [p(i, 1, 0), p(i, 1, 1), p(i + 1, 1, 1), p(i + 1, 1, 0)],
                [p(i, 0, 0), p(i, 1, 0), p(i + 1, 1, 0), p(i + 1, 0, 0)], [p(i, 0, 1), p(i + 1, 0, 1), p(i + 1, 1, 1), p(i, 1, 1)]]
    walls = [[pa(0, 0, 0), pa(0, 0, 1), pa(0, 1, 1), pa(0, 1, 0)]] + sides(pa, 0) + \
            [[pb(2, 0, 0), pb(2, 1, 0), pb(2, 1, 1), pb(2, 0, 1)]] + sides(pb, 1)
    ami1 = [[pa(1, 0, 0), pa(1, 1, 0), pa(1, 1, 1), pa(1, 0, 1)]]
    ami2 = [[pb(1, 0, 0), pb(1, 0, 1), pb(1, 1, 1), pb(1, 1, 0)]]
    F = walls + ami1 + ami2
    own = [0] * 5 + [1] * 5 + [0, 1]
    (pm / "points").write_text(_hdr("vectorField", "points") + f"{len(pts)}\n(\n" + "".join(f"({x} {y} {z})\n" for x, y, z in pts) + ")\n")
    (pm / "faces").write_text(_hdr("faceList", "faces") + f"{len(F)}\n(\n" + "".join(f"4({' '.join(map(str, f))})\n" for f in F) + ")\n")
    (pm / "owner").write_text(_hdr("labelList", "owner", f"nPoints:16 nCells:2 nFaces:{len(F)} nInternalFaces:0") + f"{len(own)}\n(\n" + "".join(f"{o}\n" for o in own) + ")\n")
    (pm / "neighbour").write_text(_hdr("labelList", "neighbour") + "0\n(\n)\n")
    (pm / "boundary").write_text(_hdr("polyBoundaryMesh", "boundary") + "3\n(\n"
        "    walls\n    {\n        type wall;\n        nFaces 10;\n        startFace 0;\n    }\n"
        "    AMI1\n    {\n        type cyclicAMI;\n        nFaces 1;\n        startFace 10;\n        neighbourPatch AMI2;\n    }\n"
        "    AMI2\n    {\n        type cyclicAMI;\n        nFaces 1;\n        startFace 11;\n        neighbourPatch AMI1;\n    }\n)\n")
    (pm / "cellZones").write_text(_hdr("regIOobject", "cellZones") + "1\n(\nspin\n{\n    type cellZone;\n    cellLabels List<label> 1(0);\n}\n)\n")
    return tmp_path


def _marker_tris(path, zone_marker):
    """{marker: set of coordinate-triangles} from a multizone .su2 file."""
    txt = open(path).read().split("IZONE=")[1:]
    out = {}
    for z in txt:
        L = z.split("\n")
        i = next(k for k, l in enumerate(L) if l.startswith("NPOIN="))
        n = int(L[i].split("=")[1].split()[0]); X = [tuple(map(float, l.split()[:3])) for l in L[i + 1:i + 1 + n]]
        for k, l in enumerate(L):
            if l.startswith("MARKER_TAG=") and l.split("=")[1].strip() in zone_marker:
                m = int(L[k + 1].split("=")[1]); faces = [list(map(int, x.split()))[1:] for x in L[k + 2:k + 2 + m]]
                out[l.split("=")[1].strip()] = (len(faces), {frozenset(X[v] for v in f) for f in faces}, [len(f) for f in faces])
    return out


def test_tri_interface_ignores_conformal_facezone(tmp_path):
    """--tri-interface acts only on interfaces that come from OpenFOAM (coupled patches); a conformal faceZone mesh is
    left as one zone and untouched."""
    case = _two_hex_case(tmp_path)
    rep = P.convert(case, tmp_path / "tri.su2", tri_interface=True, log=lambda *a: None)
    assert rep["tri_interface_faces"] == 0 and rep["tri_interface_cells"] == 0
    assert rep["native"]["hex"] == 2 and "modified" not in rep["info"]


def test_tri_interface_ami_pair_same_diagonal(tmp_path):
    """cyclicAMI pair with duplicated points (baffled mesh): both sides get the SAME two triangles (by coordinates),
    for a square and a stretched interface."""
    for s in (1.0, 2.5):
        d = tmp_path / f"s{s}"
        case = _ami_two_hex_case(d, stretch=s)
        out = d / "ami.su2"
        rep = P.convert(case, out, tri_interface=True, log=lambda *a: None)
        assert rep["tri_interface_faces"] == 2 and rep["tri_interface_cells"] == 2
        for z in rep["parts"].values():
            assert z["n_nonpositive"] == 0 and z["faces_once_not_on_marker_or_reverse"] == 0
        m = _marker_tris(out, {"AMI1", "AMI2"})
        assert m["AMI1"][0] == m["AMI2"][0] == 2 and m["AMI1"][1] == m["AMI2"][1], s
        # without the option the AMI faces stay quads and the cells stay hexes
        rep0 = P.convert(case, d / "q.su2", log=lambda *a: None)
        m0 = _marker_tris(d / "q.su2", {"AMI1", "AMI2"})
        assert m0["AMI1"][2] == [4] and rep0["tri_interface_faces"] == 0


def _su2_zones(path, d):
    """split a (multizone) .su2 file into single-zone files"""
    txt = Path(path).read_text().split("\n")
    if not any(l.startswith("NZONE=") for l in txt):
        return [Path(path)]
    out, cur = [], None
    for l in txt:
        if l.startswith("IZONE="):
            cur = []; out.append(cur)
        elif cur is not None:
            cur.append(l)
    files = []
    for i, z in enumerate(out):
        f = d / f"zone{i + 1}.su2"; f.write_text("\n".join(z) + "\n"); files.append(f)
    return files


@pytest.mark.skipif(not (ROOT / "examples" / "meshes" / "blade_box" / "mrf2zone").exists(), reason="example mesh")
def test_written_boundary_faces_pass_su2_orientation_check(tmp_path):
    """SU2 tests a boundary face with the first node of its element that is not on the face; on the two-zone blade_box
    mesh two AMI2 triangles failed that test although they are correctly wound (SU2 then flipped them). Every written
    triangle and quad must pass SU2's test (re-read from the file, SU2 winding), and none may be wound against its
    element (centroid test)."""
    out = tmp_path / "mrf.su2"
    P.convert(ROOT / "examples" / "meshes" / "blade_box" / "mrf2zone", out, nproc=2, log=lambda *a: None)
    for zf in _su2_zones(out, tmp_path):
        X, types, nodes, bfaces, bpatch, names = P.read_su2(zf)
        bf_of = bfaces.copy(); tri = bf_of[:, 3] < 0
        bf_of[tri, :3] = bf_of[tri, :3][:, ::-1]; bf_of[~tri] = bf_of[~tri][:, ::-1]   # back to OpenFOAM order
        r = P.su2_boundary_flips(X, nodes, types, bf_of)
        assert r["tri_flip"] == 0 and r["flip"] == 0 and r["unmatched"] == 0, (zf.name, r["tri_flip"], r["flip"])
        so = P.check_su2(zf)["su2_orientation"]                                       # the --check path, same answer
        assert so["boundary_tris_flip"] == 0 and so["boundary_quads_flip"] == 0, (zf.name, so)
        F, fo = P.element_faces(nodes, types)
        own = {tuple(sorted(f[f >= 0].tolist())): e for f, e in zip(F, fo)}
        for f in bfaces[tri][:, :3]:
            e = own[tuple(sorted(f.tolist()))]; c = X[nodes[e][nodes[e] >= 0]].mean(0)
            a, b, d = X[f]
            assert np.dot(np.cross(b - a, d - a), c - a) > 0, zf.name               # SU2 winding: normal into the element


MB = ROOT / "testcases" / "motorbike_cells"      # cells cut from the OpenFOAM motorBike tutorial mesh (extract.py)


def _mb(name, tmp_path):
    rep = P.convert(MB / name, tmp_path / f"{name}.su2", nproc=1, log=lambda *a: None)
    return rep, rep["parts"]["all"], rep["parts"]["all"]["su2_orientation"]


def test_motorbike_tet_with_hanging_nodes_gets_valid_split(tmp_path):
    """Tet with 2 hanging nodes off its edges (tri + 2 quads + pentagon): no valid centre point while its quads stay
    quads → its quads and pentagon are split jointly, the 2 native hexes behind the quads are centre-split."""
    rep, part, o = _mb("tet_hanging_nodes", tmp_path)
    assert rep["kernel_repaired_by_quad_split"] == 1 and rep["native_cells_split_for_neighbour"] == 2
    assert part["n_nonpositive"] == 0 and o["flip"] == 0 and rep["apex_cells_outside_kernel"] == 0
    assert part["faces_once_not_on_marker_or_reverse"] == 0
    assert abs(part["sum_volume"] - part["boundary_volume"]) < 1e-12 * max(1.0, abs(part["sum_volume"]))


def test_motorbike_wall_polygons_do_not_share_a_triangle(tmp_path):
    """Two cells whose wall polygons share 3 points: of2su2 must not triangulate both into the same triangle
    (a zero-thickness wall that is not in the OpenFOAM mesh; SU2 would re-orient one side)."""
    rep, part, o = _mb("wall_pair_triangulated", tmp_path)
    assert rep["wall_polygons_refanned"] >= 1 and rep["wall_triangle_pairs_left"] == 0
    assert part["zero_thickness_wall_pairs"] == 0 and part["faces_once_not_on_marker_or_reverse"] == 0
    assert o["boundary_tris_flip"] == 0 and o["boundary_quads_flip"] == 0 and part["n_nonpositive"] == 0


def test_motorbike_zero_thickness_wall_reported_not_unmatched(tmp_path):
    """Two wall triangles with the same points in OpenFOAM (zero-thickness wall, shared points): kept, counted as a
    zero-thickness pair (not 'unmatched'); SU2 re-orients one of the two (one element per boundary face)."""
    rep, part, o = _mb("zero_thickness_wall", tmp_path)
    assert rep["openfoam_zero_thickness_wall_pairs"] == 1 and part["zero_thickness_wall_pairs"] == 1
    assert part["faces_once_not_on_marker_or_reverse"] == 0 and part["n_nonpositive"] == 0
    assert o["boundary_tris_flip"] == 1 and o["boundary_quads_flip"] == 0


@pytest.mark.parametrize("name", ["sharp_edge_hex", "sharp_edge_prism"])
def test_motorbike_sharp_edge_element_split_for_su2_wall_test(name, tmp_path):
    """Native element with 2-3 wall faces that SU2 re-orients for every relabelling → split by its own centre point
    (faces unchanged); SU2 then accepts all wall faces."""
    rep, part, o = _mb(name, tmp_path)
    assert rep["wall_elements_split_for_su2"] == 1
    assert o["boundary_quads_flip"] == 0 and o["boundary_tris_flip"] == 0 and o["flip"] == 0
    assert part["n_nonpositive"] == 0 and part["faces_once_not_on_marker_or_reverse"] == 0


def test_motorbike_wall_face_tested_against_other_element(tmp_path):
    """SU2 (SetBoundVolume) tests a wall face against the FIRST element in the file that holds all its points: here a
    hex (written before prisms) holds the 3 points of a prism's wall triangle. Re-read from the written file."""
    rep, part, o = _mb("wall_face_in_other_element", tmp_path)
    assert rep["wall_elements_split_for_su2"] == 1
    chk = P.check_su2(tmp_path / "wall_face_in_other_element.su2")["su2_orientation"]
    assert chk["boundary_tris_flip"] == 0 and chk["boundary_quads_flip"] == 0 and chk["flip"] == 0
    assert part["n_nonpositive"] == 0 and part["faces_once_not_on_marker_or_reverse"] == 0


def test_motorbike_joint_relabel_of_all_wall_faces(tmp_path):
    """Hex with several wall faces: relabelling for one face at a time leaves another flipped; one relabel for all
    wall faces fixes it without splitting."""
    rep, part, o = _mb("joint_relabel", tmp_path)
    assert rep["wall_elements_split_for_su2"] == 0
    chk = P.check_su2(tmp_path / "joint_relabel.su2")["su2_orientation"]
    assert chk["boundary_quads_flip"] == 0 and chk["boundary_tris_flip"] == 0 and chk["flip"] == 0


def _die_in_one_chunk(chunk):
    """worker function: the process holding item 0 dies (as a crashed worker would); others square their items"""
    import os
    if 0 in chunk and os.getpid() != _PARENT_PID[0]:
        os._exit(1)
    return [x * x for x in chunk]


_PARENT_PID = [None]


def test_pmap_worker_death_falls_back_to_serial_not_hang():
    """A worker process that dies must not hang the conversion: the step is redone serially, same result."""
    import os, threading
    _PARENT_PID[0] = os.getpid()
    items = list(range(2000))
    out, err = [], []

    def run():
        try:
            out.append([x for part in P._pmap(_die_in_one_chunk, items, 4) for x in part])
        except Exception as e:  # noqa: BLE001
            err.append(e)
    P.PMAP_FALLBACKS.clear()
    t = threading.Thread(target=run, daemon=True)
    t.start(); t.join(60)
    assert not t.is_alive(), "_pmap hung after a worker died"
    assert not err, err
    assert out[0] == [x * x for x in items]
    assert P.PMAP_FALLBACKS == ["_die_in_one_chunk"]


def test_parallel_and_serial_conversion_identical(tmp_path):
    """--nproc 4 and --nproc 1 write byte-identical SU2 files (rotor cut: large enough to use 4 workers)."""
    case = ROTOR
    a, b = tmp_path / "par.su2", tmp_path / "ser.su2"
    P.convert(case, a, nproc=4, log=lambda *x: None)
    P.convert(case, b, nproc=1, log=lambda *x: None)
    assert a.read_bytes() == b.read_bytes()


def test_motorbike_zero_thickness_wall_normals_as_su2(tmp_path):
    """SU2 re-orients one face of a zero-thickness wall pair (Check_BoundElem_Orientation); in SU2 the two faces then ADD
    in the vertex normal. su2_reoriented must reverse exactly that one face, so the area sums of the quality metrics see
    no cancelled boundary area (motorBike: CV face AR max was 7.5e14 instead of SU2's 37223)."""
    rep, part, o = _mb("zero_thickness_wall", tmp_path)
    res = rep["_res"]; X, bf = res["X"], res["bfaces"]
    bq = P.su2_boundary_flips(X, res["nodes"], res["types"], bf)
    key = [tuple(sorted(r[r >= 0].tolist())) for r in bf]
    pair = [i for i, k in enumerate(key) if key.count(k) == 2]
    assert len(pair) == 2
    bf2 = P.su2_reoriented(bf, bq)
    flipped = [i for i in pair if not np.array_equal(bf2[i], bf[i])]
    assert len(flipped) == 1
    nrm = lambda f: np.cross(X[f[1]] - X[f[0]], X[f[2]] - X[f[0]])
    a, b = (bf2[i][bf2[i] >= 0] for i in pair)
    assert np.dot(nrm(a), nrm(b)) > 0                                 # the pair's normals now add


def test_wall_neighbour_report_counts(tmp_path):
    """The SU2 wall-function report: every wall vertex counted once per wall marker, the counts within range, and a
    native hex with 3 wall faces (sharp edge) has wall vertices whose point off the wall is > 45 deg from the normal."""
    rep, part, o = _mb("sharp_edge_hex", tmp_path)
    t = part["su2_wall_neighbours"]["total"]
    assert t["vertices"] > 0
    for k in ("off_normal_gt45", "distance_gt2x", "neighbour_on_wall", "normal_cancelled"):
        assert 0 <= t[k] <= t["vertices"]
    assert t["off_normal_gt45"] > 0


def _volume_ok(part):
    return (part["n_nonpositive"] == 0 and part["faces_once_not_on_marker_or_reverse"] == 0
            and abs(part["sum_volume"] - part["boundary_volume"]) < 1e-12 * abs(part["boundary_volume"]))


def test_tet_wedge_on_wall_becomes_one_pyramid(tmp_path):
    """Thin tet wedge on a wall (motorBike): one pyramid, no added point; its wall quad is cut in 2 triangles and the
    neighbours keep their quads. The centre-point split (patterns=False) gives a point below 20 deg there."""
    rep, part, o = _mb("tet_wedge", tmp_path)
    old = P.convert(MB / "tet_wedge", tmp_path / "old.su2", nproc=1, patterns=False, log=lambda *a: None)["parts"]["all"]
    assert rep["tet_wedges_to_pyramid"] == 1 and rep["tet_wedges_rejected"] == 0
    assert _volume_ok(part) and _volume_ok(old) and o["flip"] == 0
    assert part["points"] == old["points"] - 1 and part["boundary_faces"] == old["boundary_faces"] + 1
    assert part["su2_quality"]["points_orth_lt_20"] < old["su2_quality"]["points_orth_lt_20"]
    assert part["su2_quality"]["vr_max"] <= old["su2_quality"]["vr_max"] * (1 + 1e-12)
    # the aspect ratio is not asserted: on these 4 cells it rises slightly (107 -> 112), on the whole motorBike mesh it drops


@pytest.mark.parametrize("how", ["not_a_wall", "merge"])
def test_tet_wedge_quad_not_cut_on_other_patches(how, tmp_path):
    """The boundary quad is cut only on a wall patch that is not glued to a partner: the partner keeps its quad."""
    mesh = P.read_polymesh(MB / "tet_wedge")
    keep = ()
    if how == "not_a_wall":
        mesh["patches"] = [(n, "cyclicAMI", st, k) for n, _t, st, k in mesh["patches"]]
    else:
        keep = tuple(p[0] for p in mesh["patches"])
    res = P.convert_mesh(mesh, nproc=1, log=lambda *a: None, keep_patches=keep)
    assert res["stats"]["tet_wedges_to_pyramid"] == 0
    assert P.convert_mesh(P.read_polymesh(MB / "tet_wedge"), nproc=1, log=lambda *a: None)["stats"]["tet_wedges_to_pyramid"] == 1


def test_tet_wedge_kept_when_centre_point_is_good(tmp_path, monkeypatch):
    """A wedge becomes a pyramid only if its centre point would be below 20 deg; the predicted value is SU2's own."""
    seen, real = [], P.centre_point_orth
    monkeypatch.setattr(P, "centre_point_orth", lambda c: seen.append(real(c)) or seen[-1])
    P.convert_mesh(P.read_polymesh(MB / "tet_wedge"), nproc=1, log=lambda *a: None)
    old = P.convert_mesh(P.read_polymesh(MB / "tet_wedge"), nproc=1, patterns=False, log=lambda *a: None)
    q = P.su2_quality(old["X"], old["nodes"], old["types"])["orth"]
    assert len(seen) == 1 and seen[0] < 20 and np.abs(q - seen[0]).min() < 1e-6
    monkeypatch.setattr(P, "POOR_ORTH", seen[0] - 0.01)              # the same wedge, now counted as good
    st = P.convert_mesh(P.read_polymesh(MB / "tet_wedge"), nproc=1, log=lambda *a: None)["stats"]
    assert st["tet_wedges_to_pyramid"] == 0 and st["tet_wedges_good_centre"] == 1


@pytest.mark.parametrize("name", ["thin_wall_hexlike", "thin_wall_pentagons"])
def test_thin_wall_cell_split_from_its_own_corner(name, tmp_path):
    """Thin wall cell with a poor centre point (motorBike: 2 triangles + 4 quads; 2 triangles + 1 quad + 2 pentagons): split
    from one of its own corners, no added point, valid mesh, and not more poor points than the centre-point split."""
    rep, part, o = _mb(name, tmp_path)
    old = P.convert(MB / name, tmp_path / "old.su2", nproc=1, patterns=False, log=lambda *a: None)["parts"]["all"]
    assert rep["thin_wall_cells_from_corner"] == 1
    assert _volume_ok(part) and _volume_ok(old) and o["flip"] == 0
    assert part["points"] < old["points"]
    assert part["su2_quality"]["points_orth_lt_20"] <= old["su2_quality"]["points_orth_lt_20"]


@pytest.mark.parametrize("name", ["thin_wall_hexlike", "thin_wall_pentagons"])
def test_thin_wall_cell_keeps_faces_of_usable_neighbours(name):
    """The corner split may not cut a quad of a neighbour SU2 can use as it is, and not the faces of a glued patch."""
    mesh = P.read_polymesh(MB / name)
    quiet = dict(nproc=1, log=lambda *a: None)
    new, old = P.convert_mesh(mesh, **quiet), P.convert_mesh(P.read_polymesh(MB / name), patterns=False, **quiet)
    for k in ("hex", "prism", "pyramid", "tet"):
        assert new["stats"]["native"][k] == old["stats"]["native"][k]
    assert new["stats"]["native_cells_split_for_neighbour"] == 0
    glued = P.convert_mesh(P.read_polymesh(MB / name), keep_patches=tuple(p[0] for p in mesh["patches"]), **quiet)
    assert glued["stats"]["thin_wall_cells_from_corner"] == 0
