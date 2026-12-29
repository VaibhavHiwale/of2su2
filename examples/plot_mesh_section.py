#!/usr/bin/env python3
"""Plane section through an OpenFOAM mesh and through the SU2 mesh of2su2 writes for it.

usage:
  python3 plot_mesh_section.py blade   <case> <out.png>     section y = 0.50 m through the blade (cells near the blade)
  python3 plot_mesh_section.py planes  <case> <outdir> <planes.json>   any planes, OpenFOAM | SU2 (see planes())
  python3 plot_mesh_section.py iface   <case> <out.png>     MRF interface surface (patch AMI1, two-zone mesh), unrolled:
                                                            OpenFOAM | SU2 | SU2 --tri-interface
Each cell / element is cut by the plane and drawn as its intersection polygon. Needs numpy + matplotlib.
"""
import os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import of2su2 as o2s  # noqa: E402

INK, INK2 = "#191919", "#666666"
COLOR = {o2s.VTK_HEX: "#257de0", o2s.VTK_PRISM: "#00b894", o2s.VTK_PYR: "#f47230", o2s.VTK_TET: "#6a4ce2"}
NAME = {o2s.VTK_HEX: "hexahedron", o2s.VTK_PRISM: "prism", o2s.VTK_PYR: "pyramid", o2s.VTK_TET: "tetrahedron"}
NOT_SU2 = "#ee7fac"            # OpenFOAM cells SU2 cannot read (a hue not used for any SU2 element type)
ZONE_TINT = {"rotating": "#e8e8e8", "rest": "#ffffff"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2})


def cut_polygon(P, edges, axis, val, other):
    """intersection polygon (2D, in the 'other' axes) of a convex-enough cell with the plane x[axis] = val"""
    d = P[:, axis] - val
    pts = []
    for a, b in edges:
        if (d[a] < 0) != (d[b] < 0):
            t = d[a] / (d[a] - d[b]); pts.append(P[a] + t * (P[b] - P[a]))
    if len(pts) < 3:
        return None
    Q = np.array(pts)[:, other]
    c = Q.mean(0); ang = np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0])
    return Q[np.argsort(ang)]


def openfoam_polys(mesh, axis, val, other, box):
    X = mesh["points"]; foff, flab = mesh["foff"], mesh["flab"]
    nc, coff, cfid, csgn = o2s.cell_faces(mesh)
    types, _ = o2s.classify(mesh, nc, coff, cfid, csgn)
    zid = np.full(nc, -1)
    for k, (name, cells) in enumerate(mesh["zones"].items()):
        zid[cells] = k
    out = []
    for c in range(nc):
        F = [flab[foff[cfid[k]]:foff[cfid[k] + 1]] for k in range(coff[c], coff[c + 1])]
        nodes = np.unique(np.concatenate(F)); P = X[nodes]
        if not (P[:, axis].min() < val < P[:, axis].max()):
            continue
        if not inside(P[:, other], box):
            continue
        loc = {n: i for i, n in enumerate(nodes)}
        edges = {tuple(sorted((loc[f[i]], loc[f[(i + 1) % len(f)]]))) for f in F for i in range(len(f))}
        poly = cut_polygon(P, edges, axis, val, other)
        if poly is not None:
            out.append((poly, int(types[c]), c))
    return out


def su2_polys(res, axis, val, other, box, sel=None):
    X, T, N = res["X"], res["types"], res["nodes"]
    out = []
    idx = np.arange(len(T)) if sel is None else np.flatnonzero(sel)
    for e in idx:
        t = int(T[e]); nd = N[e, :o2s.NODES[t]]; P = X[nd]
        if not (P[:, axis].min() < val < P[:, axis].max()) or not inside(P[:, other], box):
            continue
        edges = {(min(a, b), max(a, b)) for f in o2s.FACES[t] for k_, a in enumerate([i for i in f if i >= 0])
                 for b in [[i for i in f if i >= 0][(k_ + 1) % len([i for i in f if i >= 0])]]}
        poly = cut_polygon(P, edges, axis, val, other)
        if poly is not None:
            out.append((poly, t, int(res["cell"][e])))
    return out


def inside(Q, box):
    (x0, x1), (y0, y1) = box
    return Q[:, 0].max() > x0 and Q[:, 0].min() < x1 and Q[:, 1].max() > y0 and Q[:, 1].min() < y1


def draw(ax, polys, colors, lw=0.35):
    ax.add_collection(PolyCollection([p for p, *_ in polys], facecolors=colors, edgecolors=INK, linewidths=lw))


def frame(ax, box, labels):
    ax.set_xlim(*box[0]); ax.set_ylim(*box[1]); ax.set_aspect("equal")
    ax.set_xlabel(f"{labels[0]} [m]"); ax.set_ylabel(f"{labels[1]} [m]")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def element_legend(fig, extra=(), y=0.005, ncol=None):
    h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=0.4) for c in COLOR.values()] + [e[0] for e in extra]
    fig.legend(h, list(NAME.values()) + [e[1] for e in extra], loc="lower center", ncol=ncol or len(h), frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, y))


def read_set(path):
    """labels of an OpenFOAM cellSet/faceSet as checkMesh writes it (header may say binary, labels are text)"""
    import re
    txt = open(path, "rb").read().decode("latin-1")
    body = txt[txt.index("}", txt.index("FoamFile")) + 1:]
    m = re.search(r"(\d+)\s*\(([\d\s]*)\)", body)
    return np.array(m.group(2).split(), dtype=np.int64) if m else np.zeros(0, np.int64)


def checkmesh_cells(mesh, names):
    """cells in checkMesh sets (faceSets → owner and neighbour cells)"""
    own, nei = mesh["owner"], mesh["neighbour"]
    cells = set()
    for n in names:
        path = os.path.join(mesh["path"], "sets", n)
        if not os.path.exists(path):
            continue
        ids = read_set(path)
        import re
        if re.search(r"class\s+faceSet", open(path, "rb").read(2000).decode("latin-1")):
            cells |= set(own[ids].tolist()) | set(nei[ids[ids < len(nei)]].tolist())
        else:
            cells |= set(ids.tolist())
    return cells


def planes(mesh, outdir, spec, nproc):
    """spec: JSON list of {"name", "axis": "x|y|z", "at", "box": [[u0, u1], [v0, v1]], "title"} → one figure per plane,
    OpenFOAM | SU2; SU2 elements at points with SU2 orthogonality < 20° outlined red."""
    import json
    res = o2s.convert_mesh(mesh, nproc=nproc, log=lambda *_: None)
    o2s.su2_relabel(res["X"], res["nodes"], res["types"]); o2s.su2_split_wall_elements(res)
    q = o2s.su2_quality(res["X"], res["nodes"], res["types"], res["bfaces"], res["bpatch"])
    badp = np.flatnonzero(q["orth"] < 20.0)
    bad_el = np.zeros(len(res["types"]), bool)
    bad_el[np.flatnonzero(np.isin(res["nodes"], badp).any(1))] = True
    print(f"converted: {len(res['types']):,} elements; points with SU2 orthogonality < 20°: {len(badp):,}", flush=True)
    cm_sets = [n for n in ("skewFaces", "lowQualityTetFaces", "concaveCells", "wrongOrientedFaces", "nonOrthoFaces")
               if os.path.exists(os.path.join(mesh["path"], "sets", n))]
    cm_bad = checkmesh_cells(mesh, [n for n in cm_sets if n != "concaveCells"])   # concave: too common to outline
    print(f"checkMesh-flagged cells outlined: {len(cm_bad):,} (sets {', '.join(n for n in cm_sets if n != 'concaveCells')})", flush=True)
    for s in json.load(open(spec)):
        axis = "xyz".index(s["axis"]); other = [i for i in range(3) if i != axis]; box = tuple(map(tuple, s["box"]))
        lab = tuple("xyz"[i] for i in other)
        pf = openfoam_polys(mesh, axis, s["at"], other, box)
        ps = su2_polys(res, axis, s["at"], other, box)
        X, T, N = res["X"], res["types"], res["nodes"]
        badpolys = []
        for e in np.flatnonzero(bad_el):
            t = int(T[e]); P = X[N[e, :o2s.NODES[t]]]
            if not (P[:, axis].min() < s["at"] < P[:, axis].max()) or not inside(P[:, other], box):
                continue
            fl = [[i for i in f if i >= 0] for f in o2s.FACES[t]]
            edges = {(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) for f in fl for k in range(len(f))}
            poly = cut_polygon(P, edges, axis, s["at"], other)
            if poly is not None:
                badpolys.append(poly)
        w = box[0][1] - box[0][0]; h = box[1][1] - box[1][0]
        fig, axs = plt.subplots(1, 2, figsize=(12.5, max(3.2, 6.0 * h / w + 1.3)), facecolor="white")
        lw = 0.3 if len(ps) < 4000 else 0.15
        draw(axs[0], pf, ["white" if t > 0 else NOT_SU2 for _, t, _ in pf], lw=lw)
        flagged = [p for p, t, c in pf if c in cm_bad]
        if flagged:
            axs[0].add_collection(PolyCollection(flagged, facecolors="none", edgecolors="#e00000", linewidths=1.0))
        draw(axs[1], ps, [COLOR[t] for _, t, _ in ps], lw=lw)
        if badpolys:
            axs[1].add_collection(PolyCollection(badpolys, facecolors="none", edgecolors="#e00000", linewidths=1.0))
        n_not = sum(1 for _, t, _ in pf if t == 0)
        axs[0].set_title(f"OpenFOAM: {n_not:,} of {len(pf):,} cells in view not readable by SU2"
                         + (f"\nred: checkMesh-flagged cells ({len(flagged)})" if cm_bad else ""), loc="left", fontsize=9)
        axs[1].set_title(f"SU2 (of2su2): {len(ps):,} elements in view\nred: SU2 orthogonality < 20° ({len(badpolys)})",
                         loc="left", fontsize=9)
        for ax in axs:
            frame(ax, box, lab)
        element_legend(fig, extra=((plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.4), "OpenFOAM cell readable by SU2"),
                                   (plt.Rectangle((0, 0), 1, 1, fc=NOT_SU2, ec=INK, lw=0.4), "OpenFOAM cell not readable by SU2"),
                                   (plt.Rectangle((0, 0), 1, 1, fc="none", ec="#e00000", lw=1.0),
                                    "red outline: flagged (see titles)")), ncol=4, y=0.0)
        fig.suptitle(f"{s['title']}  —  OpenFOAM {mesh['ncells_total']:,} cells → SU2 {len(T):,} elements",
                     fontsize=10, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.11, 1, 0.94))
        p = os.path.join(outdir, s["name"] + ".png"); fig.savefig(p, dpi=140); plt.close(fig)
        print("written", p, flush=True)


def main():
    mode, case, out = sys.argv[1:4]
    mesh = o2s.read_polymesh(case); mesh["path"] = os.path.join(case, "constant", "polyMesh")
    nproc = int(os.environ.get("OF2SU2_NPROC", "8"))
    if mode == "planes":
        mesh["ncells_total"] = int(max(mesh["owner"].max(), mesh["neighbour"].max()) + 1)
        return planes(mesh, out, sys.argv[4], nproc)
    if mode == "blade":
        axis, val, other, box, lab = 1, 0.50, [0, 2], ((-0.16, 0.16), (-0.075, 0.075)), ("x", "z")
        res = o2s.convert_mesh(mesh, nproc=nproc, log=lambda *_: None)
        pf, ps = openfoam_polys(mesh, axis, val, other, box), su2_polys(res, axis, val, other, box)
        fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9), facecolor="white")
        draw(axs[0], pf, ["white" if t > 0 else NOT_SU2 for _, t, _ in pf])
        draw(axs[1], ps, [COLOR[t] for _, t, _ in ps])
        n_not = sum(1 for _, t, _ in pf if t == 0)
        axs[0].set_title(f"OpenFOAM (snappyHexMesh): {n_not:,} of {len(pf):,} cells not readable by SU2", loc="left", fontsize=9.5)
        axs[1].set_title(f"SU2 (of2su2): {len(ps):,} elements", loc="left", fontsize=9.5)
        for ax in axs:
            frame(ax, box, lab)
        element_legend(fig, extra=((plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.4), "OpenFOAM cell readable by SU2"),
                                   (plt.Rectangle((0, 0), 1, 1, fc=NOT_SU2, ec=INK, lw=0.4), "OpenFOAM cell not readable by SU2")))
        fig.suptitle("Blade section y = 0.50 m", fontsize=10, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    else:
        # interface surface (cylinder r = 0.8 m) unrolled: arc length r*theta vs z
        res = o2s.convert_mesh(mesh, nproc=nproc, log=lambda *_: None)
        rest = o2s.convert_mesh(mesh, nproc=nproc, tri_interface=True, log=lambda *_: None)
        X0 = mesh["points"]; foff, flab = mesh["foff"], mesh["flab"]
        win = 0.30                                                    # arc length window [m]

        def unroll(P):
            th = np.arctan2(P[:, 1], P[:, 0]); r = np.hypot(P[:, 0], P[:, 1])
            return np.column_stack([r.mean() * th, P[:, 2]])

        def keep(Q, P=None):
            if P is not None:                                         # side faces only (cylinder wall, not the caps)
                c = P.mean(0); nrm = np.cross(P[1] - P[0], P[2] - P[0]); rad = np.array([c[0], c[1], 0.0])
                if abs(np.dot(nrm, rad)) < 0.9 * np.linalg.norm(nrm) * np.linalg.norm(rad):
                    return False
            return np.abs(Q[:, 0]).max() < win

        st, n = next((st, n) for name, _, st, n in mesh["patches"] if name == "AMI1")
        of_faces = [flab[foff[f]:foff[f + 1]] for f in range(st, st + n)]
        of_polys = [(unroll(X0[f]), len(f), X0[f]) for f in of_faces]
        of_polys = [(Q, k) for Q, k, P in of_polys if keep(Q, P)]

        def su2_faces(r):
            k = r["names"].index("AMI1"); F = r["bfaces"][r["bpatch"] == k]
            out = []
            for f in F:
                f = f[f >= 0]; Q = unroll(r["X"][f])
                if keep(Q, r["X"][f]):
                    out.append((Q, len(f)))
            return out

        pn, pt = su2_faces(res), su2_faces(rest)
        FC = {3: "#6a4ce2", 4: "#257de0"}
        fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor="white", sharey=True)
        draw(axs[0], of_polys, ["white" if k == 4 else NOT_SU2 for _, k in of_polys], lw=0.5)
        draw(axs[1], pn, [FC.get(k, "white") for _, k in pn], lw=0.5)
        draw(axs[2], pt, [FC.get(k, "white") for _, k in pt], lw=0.5)
        npoly = sum(1 for _, k in of_polys if k > 4)
        axs[0].set_title("OpenFOAM: interface faces (patch AMI1)" + (f", {npoly} polygons" if npoly else ""), loc="left", fontsize=9)
        axs[1].set_title("SU2, 2 zones: quadrilaterals kept, polygons\nsplit into triangles (for NEAREST_NEIGHBOR)",
                         loc="left", fontsize=9)
        axs[2].set_title("SU2, 2 zones, --tri-interface: all faces triangles,\nthe same on AMI1 and AMI2 (for WEIGHTED_AVERAGE)",
                         loc="left", fontsize=9)
        for ax in axs:
            ax.set_xlim(-win, win); ax.set_ylim(-0.16, 0.16); ax.set_aspect("equal")
            ax.set_xlabel("arc length r·θ [m]")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axs[0].set_ylabel("z [m]")
        h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=0.4) for c in ("white", NOT_SU2, FC[4], FC[3])]
        fig.legend(h, ["OpenFOAM quadrilateral face", "OpenFOAM polygon face", "SU2 quadrilateral", "SU2 triangle"],
                   loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
        fig.suptitle("MRF interface: cylinder wall r = 0.8 m, unrolled", fontsize=10, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(out, dpi=140)
    print("written", out)


if __name__ == "__main__":
    main()
