"""Cut small regression meshes out of the OpenFOAM motorBike tutorial mesh (incompressible/simpleFoam/motorBike,
built with the tutorial's own steps). Each case = the named cells + their face neighbours; faces to the rest of the
mesh become the patch 'cut', original boundary faces keep their patch.

    python3 testcases/motorbike_cells/extract.py <motorBike case>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import of2su2 as P  # noqa: E402

CASES = {   # case → (cells, what it covers)
    "tet_hanging_nodes": ([90416], "tet with 2 hanging nodes off its edges: no valid centre point with the quads kept"),
    "wall_pair_triangulated": ([184297, 184301], "two cells whose wall polygons share 3 points"),
    "tet_wedge": ([111681], "thin tet wedge on a wall (2 triangles + 2 quads, 5 points): a centre point in it is poor"),
    "thin_wall_hexlike": ([56429], "thin wall cell with 2 triangles + 4 quads: a centre point in it is poor"),
    "thin_wall_pentagons": ([54518], "thin wall cell with 2 triangles + 1 quad + 2 pentagons: a centre point in it is poor"),
    "zero_thickness_wall": ([1412, 1428], "two wall triangles with the same points (zero-thickness wall in OpenFOAM)"),
    "sharp_edge_hex": ([None], "native hex with 3 wall faces SU2 re-orients for every relabelling"),
    "wall_face_in_other_element": ([None], "wall triangle of a prism whose 3 points a hex (written earlier) also holds: "
                                           "SU2 tests the face against the hex"),
    "joint_relabel": ([None], "hex with several wall faces: fixing them one at a time leaves one flipped"),
    "sharp_edge_prism": ([None], "native prism with a wall triangle and a wall quad SU2 re-orients for every "
                                 "relabelling"),
}


def hdr(cls, obj, note=""):
    return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " + cls + ";\n"
            + (f'    note "{note}";\n' if note else "") + f"    object {obj};\n}}\n")


def write_cut(mesh, cells, out):
    foff, flab, own, nei = mesh["foff"], mesh["flab"], mesh["owner"], mesh["neighbour"]
    nint = len(nei)
    nc, coff, cfid, _ = P.cell_faces(mesh)
    sel = set(cells)
    for c in cells:                                                  # + face neighbours
        for f in cfid[coff[c]:coff[c + 1]]:
            if f < nint:
                sel |= {int(own[f]), int(nei[f])}
    sel = sorted(sel); cid = {c: i for i, c in enumerate(sel)}
    pname = []
    for name, _t, st, n in mesh["patches"]:
        pname += [name] * n
    internal, bnd = [], {}
    fs = sorted({int(f) for c in sel for f in cfid[coff[c]:coff[c + 1]]})
    for f in fs:
        v = flab[foff[f]:foff[f + 1]].tolist()
        o = int(own[f]); n_ = int(nei[f]) if f < nint else None
        if o in cid and n_ in cid:
            internal.append((cid[o], cid[n_], v))
        elif o in cid:
            bnd.setdefault(pname[f - nint] if f >= nint else "cut", []).append((cid[o], v))
        else:                                                        # only the neighbour is kept → reverse the face
            bnd.setdefault("cut", []).append((cid[n_], v[::-1]))
    internal.sort(key=lambda t: (t[0], t[1]))
    pts = sorted({p for _, _, v in internal for p in v} | {p for L in bnd.values() for _, v in L for p in v})
    pid = {p: i for i, p in enumerate(pts)}
    order = sorted(bnd, key=lambda n: (n == "cut", n))
    faces = [v for _, _, v in internal] + [v for n in order for _, v in bnd[n]]
    owner = [o for o, _, _ in internal] + [o for n in order for o, _ in bnd[n]]
    pm = Path(out) / "constant" / "polyMesh"; pm.mkdir(parents=True, exist_ok=True)
    X = mesh["points"][pts]
    (pm / "points").write_text(hdr("vectorField", "points") + f"{len(X)}\n(\n" +
                               "".join(f"({x!r} {y!r} {z!r})\n" for x, y, z in X.tolist()) + ")\n")
    (pm / "faces").write_text(hdr("faceList", "faces") + f"{len(faces)}\n(\n" +
                              "".join(f"{len(v)}({' '.join(str(pid[p]) for p in v)})\n" for v in faces) + ")\n")
    note = f"nPoints:{len(X)} nCells:{len(sel)} nFaces:{len(faces)} nInternalFaces:{len(internal)}"
    (pm / "owner").write_text(hdr("labelList", "owner", note) + f"{len(owner)}\n(\n" + "".join(f"{o}\n" for o in owner) + ")\n")
    (pm / "neighbour").write_text(hdr("labelList", "neighbour") + f"{len(internal)}\n(\n" +
                                  "".join(f"{n}\n" for _, n, _ in internal) + ")\n")
    st, ent = len(internal), []
    for n in order:
        typ = "patch" if n == "cut" else "wall"
        ent.append(f"    {n}\n    {{\n        type {typ};\n        nFaces {len(bnd[n])};\n        startFace {st};\n    }}\n")
        st += len(bnd[n])
    (pm / "boundary").write_text(hdr("polyBoundaryMesh", "boundary") + f"{len(order)}\n(\n" + "".join(ent) + ")\n")
    return len(sel)


def _per_face_relabel(X, nodes, types, r):
    """the earlier fixer: one face at a time (can flip another wall face of the same element)"""
    for f, e, acc in [(f, e, 2) for f, e in zip(r["_faces"], r["_elems"])] + \
                     [(f, e, 0) for f, e in zip(r["_tri_faces"], r["_tri_elems"])]:
        t = int(types[e]); k = P.NODES[t]; cur = nodes[e, :k].copy(); fs = set(f.tolist())
        base = P.su2_neg_tests(X, cur[None], t)[0]; best = None
        for p in P.SU2_RELABELS[t]:
            cand = cur[list(p)]
            if P.su2_neg_tests(X, cand[None], t)[0] > base:
                continue
            fail = P._face_fail(X, f, next(v for v in cand if v not in fs))
            if fail <= acc and (best is None or fail < best[0]):
                best = (fail, cand)
        if best is not None:
            nodes[e, :k] = best[1]


def find_cells(mesh):
    """Whole motorBike conversion → source cells of: elements split for SU2's wall test; faces SU2 tests against
    another element (written earlier, holds all face points); elements only a joint relabel of all wall faces fixes."""
    from collections import Counter
    res = P.convert_mesh(mesh, nproc=1, log=lambda *a: None)
    P.su2_relabel(res["X"], res["nodes"], res["types"])
    P.written_order(res)
    X, N, T, bf = res["X"], res["nodes"], res["types"], res["bfaces"]
    r = P.su2_boundary_flips(X, N, T, bf)
    foreign = [(int(res["cell"][o]), int(res["cell"][e])) for e, o in zip(r["_tri_elems"], r["_tri_owners"]) if e != o]
    N1 = N.copy(); _per_face_relabel(X, N1, T, r); r1 = P.su2_boundary_flips(X, N1, T, bf)
    N2 = N.copy(); P.su2_fix_boundary_flips(X, N2, T, bf); r2 = P.su2_boundary_flips(X, N2, T, bf)
    left2 = set(r2["_elems"].tolist()) | set(r2["_tri_elems"].tolist())
    joint = sorted({int(res["cell"][e]) for e in set(r1["_elems"].tolist()) | set(r1["_tri_elems"].tolist())
                    if e not in left2 and int(T[e]) == P.VTK_HEX})
    before = Counter(res["cell"].tolist())
    P.su2_split_wall_elements(res)
    after = Counter(res["cell"].tolist())
    split = sorted(c for c in after if after[c] != before[c])
    return split, foreign, joint


if __name__ == "__main__":
    mesh = P.read_polymesh(sys.argv[1])
    here = Path(__file__).resolve().parent
    split, foreign, joint = find_cells(mesh)
    ctype = P.classify(mesh, *P.cell_faces(mesh))[0]
    print("split for SU2's wall test:", split, "| face tested against another element (owner, other):", foreign,
          "| fixed only by a joint relabel:", joint[:5], len(joint))
    for name, (cells, why) in CASES.items():
        if cells == [None]:
            if name == "sharp_edge_hex":
                cells = [c for c in split if ctype[c] == P.VTK_HEX][:1]
            elif name == "sharp_edge_prism":
                cells = [c for c in split if ctype[c] == P.VTK_PRISM and (c, ) not in [(o,) for o, _ in foreign]][:1]
            elif name == "wall_face_in_other_element":
                cells = list(foreign[0])
            elif name == "joint_relabel":
                cells = joint[:1]
        n = write_cut(mesh, cells, here / name)
        print(f"{name}: cells {cells} + neighbours → {n} cells  ({why})")
