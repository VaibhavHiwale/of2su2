#!/usr/bin/env python3
"""Follow every OpenFOAM cell that SU2 cannot use through the of2su2 conversion and score it.

usage: python3 cell_report.py <case or polyMesh dir> <out dir> [--title NAME] [--nproc N]

Writes to <out dir>:
  cells_report.md      table per cell family: shapes, SU2 elements produced, added points, volume check, SU2 quality
  cells_report.json    the same numbers
  shapes.md            every distinct OpenFOAM cell shape (face-size signature) and what it became
  gallery.png          most frequent cell shape of each family: OpenFOAM cell -> SU2 elements
  cells_<family>.png   per family: most frequent shape and the shape with the lowest SU2 orthogonality
  quality.png          SU2 orthogonality / aspect ratio / volume ratio: points of native cells vs converted cells
Needs numpy and matplotlib; of2su2.py is imported from the repository root (no OpenFOAM or SU2 needed).
"""
import argparse, json, os, sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import of2su2 as o2s  # noqa: E402

VTK = {o2s.VTK_TET: "tet", o2s.VTK_PYR: "pyramid", o2s.VTK_PRISM: "prism", o2s.VTK_HEX: "hex"}
# element colours: categorical slots of a colour-vision-checked palette; identity is also given in text
COLOR = {"hex": "#257de0", "prism": "#00b894", "pyramid": "#f47230", "tet": "#6a4ce2"}
SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK2 = "#191919", "#666666"
FAMILY_TEXT = {
    "hanging-node hex": "hexahedron with hanging nodes on its faces (snappy 2:1 refinement transition)",
    "polygonal prism": "prism with polygonal caps (wall layer grown over a split face)",
    "polyhedron": "other polyhedron (snapped / layer-collapse cell, triangle or polygon faces)",
}


def cell_volume_and_centre(X, faces):
    """Volume and centroid of a closed polyhedron given its outward faces (fan triangulation about the face centre)."""
    c0 = np.mean([X[f].mean(0) for f in faces], axis=0)
    vol, mom = 0.0, np.zeros(3)
    for f in faces:
        P = X[f]; fc = P.mean(0)
        for a, b in zip(P, np.roll(P, -1, 0)):
            v = np.dot(np.cross(a - c0, b - c0), fc - c0) / 6.0
            vol += v; mom += v * (c0 + a + b + fc) / 4.0
    return vol, (mom / vol if vol else c0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("out"); ap.add_argument("--title", default=None)
    ap.add_argument("--nproc", type=int, default=None, help="worker processes for the conversion (default: all CPUs)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    title = a.title or os.path.basename(os.path.abspath(a.case))

    mesh = o2s.read_polymesh(a.case)
    X0 = mesh["points"]; n_orig = len(X0)
    foff, flab = mesh["foff"], mesh["flab"]
    nc, coff, cfid, csgn = o2s.cell_faces(mesh)
    types0, _ = o2s.classify(mesh, nc, coff, cfid, csgn)
    fsize = np.diff(foff)

    def faces_of(c, outward=True):
        F = []
        for k in range(coff[c], coff[c + 1]):
            f = flab[foff[cfid[k]]:foff[cfid[k] + 1]]
            F.append(f if (csgn[k] > 0 or not outward) else f[::-1])
        return F

    def is_polygonal_prism(c):
        """n-gon caps (n >= 5) without a common point + n side quads joining them: the test of of2su2._w_pprism."""
        fids = cfid[coff[c]:coff[c + 1]]; sz = fsize[fids]; n = len(fids) - 2
        if n < 5 or (sz == n).sum() != 2 or (sz == 4).sum() != n:
            return False
        caps = fids[sz == n]
        sA = set(flab[foff[caps[0]]:foff[caps[0] + 1]].tolist()); sB = set(flab[foff[caps[1]]:foff[caps[1] + 1]].tolist())
        if sA & sB:
            return False
        mp = {}
        for f in fids[sz == 4]:
            qd = flab[foff[f]:foff[f + 1]].tolist()
            for k in range(4):
                u, w = qd[k], qd[(k + 1) % 4]
                if u in sB and w in sA:
                    u, w = w, u
                if u in sA and w in sB and mp.setdefault(u, w) != w:
                    return False
        return len(mp) == n and set(mp.values()) == sB

    # ---- OpenFOAM cell families (topology only, before any conversion)
    other = np.flatnonzero(types0 == 0)
    family, signature = {}, {}
    for c in other:
        c = int(c)
        sizes = sorted(int(fsize[cfid[k]]) for k in range(coff[c], coff[c + 1]))
        cnt = Counter(sizes)
        name = {3: "tri", 4: "quad"}
        signature[c] = f"{len(sizes)} faces: " + " + ".join(f"{n} {name.get(s, f'{s}-gon')}" for s, n in sorted(cnt.items()))
        if is_polygonal_prism(c):
            family[c] = "polygonal prism"
        elif o2s.hex_with_hanging_nodes(mesh, c, coff, cfid) is not None:
            family[c] = "hanging-node hex"
        else:
            family[c] = "polyhedron"

    # ---- convert (the same call the of2su2 command uses) and its centre-point-only variant for comparison
    res = o2s.convert_mesh(mesh, nproc=a.nproc, log=lambda *_: None)
    res_c = o2s.convert_mesh(mesh, patterns=False, nproc=a.nproc, log=lambda *_: None)
    res_o = o2s.convert_mesh(mesh, nproc=a.nproc, log=lambda *_: None)            # + point optimisation, as `--opt-vr 1000 --opt-apex 40`
    q0 = o2s.su2_quality(res_o["X"], res_o["nodes"], res_o["types"], res_o["bfaces"], res_o["bpatch"])
    o2s.optimise_apex(res_o, n_orig, thr=1000.0, target="vr", q=q0, log=lambda *_: None)
    o2s.optimise_apex(res_o, n_orig, thr=40.0, target="orth", q=None, log=lambda *_: None)
    qo = o2s.su2_quality(res_o["X"], res_o["nodes"], res_o["types"], res_o["bfaces"], res_o["bpatch"])
    chk_o = o2s.check(res_o)
    X, T, N, EC = res["X"], res["types"], res["nodes"], res["cell"]
    chk = o2s.check(res)
    q = o2s.su2_quality(X, N, T, res["bfaces"], res["bpatch"])
    qc = o2s.su2_quality(res_c["X"], res_c["nodes"], res_c["types"], res_c["bfaces"], res_c["bpatch"])
    vol = o2s.element_volumes(X, N, T)

    fp = res["fpieces"]

    def cell_volume_triangulated(c):
        """Cell volume with its polygon faces split exactly as of2su2 does (the pieces both neighbours use); triangles
        exact, quads (whole faces or pieces) as a fan about their centre, as in the SU2 element volumes."""
        c0 = np.mean([X0[flab[foff[cfid[k]]:foff[cfid[k] + 1]]].mean(0) for k in range(coff[c], coff[c + 1])], 0)
        V = 0.0
        for k in range(coff[c], coff[c + 1]):
            f = int(cfid[k]); s_ = 1.0 if csgn[k] > 0 else -1.0
            pieces = [list(t) for t in fp[f]] if f in fp else [flab[foff[f]:foff[f + 1]].tolist()]
            for t in pieces:                                   # triangle exact; quad / polygon: fan about its centre
                P = X0[t]; fc = P.mean(0)
                for a_, b_ in zip(P, np.roll(P, -1, 0)):
                    V += s_ * np.dot(np.cross(a_ - c0, b_ - c0), fc - c0) / 6.0
        return V

    # elements and points per source cell
    els_of = defaultdict(list)
    for e, c in enumerate(EC):
        els_of[int(c)].append(e)
    native_pts = np.unique(np.concatenate([N[els_of[int(c)][0], :{o2s.VTK_HEX: 8, o2s.VTK_PRISM: 6, o2s.VTK_PYR: 5,
                                           o2s.VTK_TET: 4}[types0[c]]] for c in np.flatnonzero(types0 > 0)]))
    conv_pts_all = set()

    fam_rows, per_cell = {}, {}
    for c, fam in family.items():
        E = els_of[c]
        P = np.unique(N[E][N[E] >= 0])
        conv_pts_all.update(P.tolist())
        v_of, _ = cell_volume_and_centre(X0, faces_of(c))
        v_tri = cell_volume_triangulated(c)
        v_su2 = float(vol[E].sum())
        per_cell[c] = dict(family=fam, signature=signature[c], elements=Counter(VTK[int(T[e])] for e in E),
                           added_points=int((P >= n_orig).sum()), vol_rel_err=abs(v_su2 - v_tri) / abs(v_tri),
                           vol_diff_of=(v_su2 - v_of) / abs(v_of), v_of=v_of,
                           min_el_vol=float(vol[E].min()), orth_min=float(np.nanmin(q["orth"][P])), points=P)
    conv_pts = np.array(sorted(conv_pts_all - set(native_pts.tolist())), int)   # points only converted cells use

    def stats(arr):
        arr = arr[np.isfinite(arr)]
        return dict(min=float(arr.min()), p1=float(np.percentile(arr, 1)), median=float(np.median(arr)), n=int(len(arr)))

    for fam in FAMILY_TEXT:
        cells = [c for c, f in family.items() if f == fam]
        if not cells:
            continue
        el = Counter(); add = 0
        for c in cells:
            el.update(per_cell[c]["elements"]); add += per_cell[c]["added_points"]
        P = np.unique(np.concatenate([per_cell[c]["points"] for c in cells]))
        fam_rows[fam] = dict(cells=len(cells), shapes=len({signature[c] for c in cells}),
                             elements={k: el[k] for k in ("hex", "prism", "pyramid", "tet") if el[k]},
                             elements_per_cell=round(sum(el.values()) / len(cells), 2),
                             cells_with_added_point=sum(1 for c in cells if per_cell[c]["added_points"]),
                             added_points=add,
                             vol_rel_err_max=max(per_cell[c]["vol_rel_err"] for c in cells),
                             vol_diff_vs_openfoam_median=float(np.median([abs(per_cell[c]["vol_diff_of"]) for c in cells])),
                             vol_diff_vs_openfoam_max=float(max(abs(per_cell[c]["vol_diff_of"]) for c in cells)),
                             min_element_volume_positive=all(per_cell[c]["min_el_vol"] > 0 for c in cells),
                             su2_orth=stats(q["orth"][P]), su2_ar=stats(q["ar"][P]), su2_vr=stats(q["vr"][P]))

    native_cnt = {VTK[t]: int((types0 == t).sum()) for t in VTK if (types0 == t).any()}

    def surface_volume(pieces):              # domain volume from its boundary (signed tets origin-centre-edge)
        V = 0.0
        for P in pieces:
            fc = P.mean(0)
            for a_, b_ in zip(P, np.roll(P, -1, 0)):
                V += np.dot(fc, np.cross(a_, b_)) / 6.0
        return V
    nint = len(mesh["neighbour"]); bf = range(nint, len(foff) - 1)
    V_of = surface_volume([X0[flab[foff[f]:foff[f + 1]]] for f in bf])
    V_o2 = surface_volume([X0[list(t)] for f in bf for t in (fp[f] if f in fp else [flab[foff[f]:foff[f + 1]].tolist()])])
    n_bpoly = sum(1 for f in bf if f in fp)
    domain = dict(boundary_polygon_faces=n_bpoly, volume_openfoam_surface=V_of, volume_of2su2_surface=V_o2,
                  rel_change=(V_o2 - V_of) / V_of, su2_elements_vs_of2su2_surface=(float(vol.sum()) - V_o2) / V_o2)
    summary = dict(case=title, openfoam_cells=int(nc), native_cells=native_cnt, converted_cells=len(family),
                   valid=chk, families=fam_rows, domain_volume=domain,
                   su2_quality_native_points=dict(orth=stats(q["orth"][native_pts]), ar=stats(q["ar"][native_pts]),
                                                  vr=stats(q["vr"][native_pts])),
                   su2_quality_all=o2s.su2_quality_summary(q),
                   centre_point_only=dict(added_points=int(len(res_c["X"]) - n_orig),
                                          elements=int(len(res_c["types"])), su2_quality=o2s.su2_quality_summary(qc)),
                   patterns=dict(added_points=int(len(X) - n_orig), elements=int(len(T))),
                   optimised=dict(added_points=int(len(res_o["X"]) - n_orig), elements=int(len(res_o["types"])),
                                  su2_quality=o2s.su2_quality_summary(qo), valid=chk_o))
    json.dump(summary, open(os.path.join(a.out, "cells_report.json"), "w"), indent=1, default=str)

    # ---- markdown report
    L = [f"# {title}: OpenFOAM cells SU2 cannot use, and what of2su2 makes of them", "",
         f"OpenFOAM cells: {nc:,}. Native (written unchanged): " +
         ", ".join(f"{v:,} {k}" for k, v in native_cnt.items()) + f". Converted: {len(family):,}.", "",
         f"Validity of the whole SU2 mesh: non-positive elements **{chk['n_nonpositive']}**, unmatched faces "
         f"**{chk['faces_once_not_on_marker_or_reverse']}**, faces used more than twice "
         f"**{chk['faces_used_more_than_twice']}**, element volume sum / domain volume "
         f"**{chk['sum_volume'] / chk['boundary_volume']:.12f}**.", "",
         "| family | cells | shapes | SU2 elements produced | per cell | cells with an added point | "
         "max volume error per cell | SU2 orthogonality min / 1 % / median [deg] |", "|---|---|---|---|---|---|---|---|"]
    for fam, r in fam_rows.items():
        o = r["su2_orth"]
        L.append(f"| {fam} | {r['cells']:,} | {r['shapes']} | " + ", ".join(f"{v:,} {k}" for k, v in r["elements"].items()) +
                 f" | {r['elements_per_cell']} | {r['cells_with_added_point']:,} ({r['added_points']:,} points) | "
                 f"{r['vol_rel_err_max']:.1e} | {o['min']:.1f} / {o['p1']:.1f} / {o['median']:.1f} |")
    o = summary["su2_quality_native_points"]["orth"]
    L += [f"| *native cells, for reference* | {sum(native_cnt.values()):,} | | unchanged | 1 | 0 | 0 | "
          f"{o['min']:.1f} / {o['p1']:.1f} / {o['median']:.1f} |", "",
          "Volume error per cell = |sum of the volumes of the SU2 elements made from the cell - cell volume| / cell "
          "volume, with the cell's polygon faces triangulated as of2su2 writes them: the elements fill every cell "
          "exactly (machine precision). Warped polygon faces have no unique surface; OpenFOAM uses a fan about the face "
          "centre, of2su2 one triangulation shared by both cells (conformal). Against OpenFOAM's surface the converted "
          "cells differ by " + ", ".join(f"{k}: median {r['vol_diff_vs_openfoam_median']:.1e}, max "
          f"{r['vol_diff_vs_openfoam_max']:.1e}" for k, r in fam_rows.items()) +
          ". At an interior face this volume moves to the neighbour (both use the same triangles). At boundary polygon "
          f"faces ({n_bpoly:,} here) the domain surface follows the triangulation: domain volume changes by "
          f"{domain['rel_change']:.1e} relative to OpenFOAM's surface, and the SU2 elements fill the triangulated domain "
          f"to {abs(domain['su2_elements_vs_of2su2_surface']):.0e}.", "",
          "SU2 quality is computed exactly as SU2 does it (dual control volumes; see the of2su2 README), at the points "
          "the cells of a family use.", "",
          "Families: " + "; ".join(f"**{k}** = {v}" for k, v in FAMILY_TEXT.items() if k in fam_rows) + ".", "",
          "## Effect of the conversion options on the whole SU2 mesh", "",
          "The mixed-element hanging-node patterns avoid most added points; the optional point optimisation moves only "
          "added centre points and never makes the aspect ratio or volume ratio worse "
          f"(optimised mesh still valid: non-positive elements {chk_o['n_nonpositive']}, unmatched faces "
          f"{chk_o['faces_once_not_on_marker_or_reverse']}).", "",
          "| | added points | SU2 elements | orthogonality min [deg] | points < 25 deg | aspect ratio max | volume ratio max |",
          "|---|---|---|---|---|---|---|"]
    for lab, rr in (("centre point only (`--no-patterns`)", summary["centre_point_only"]),
                    ("default (mixed-element patterns)", summary["patterns"] | {"su2_quality": summary["su2_quality_all"]}),
                    ("default + `--opt-vr 1000 --opt-apex 40`", summary["optimised"])):
        s = rr["su2_quality"]
        L.append(f"| {lab} | {rr['added_points']:,} | {rr['elements']:,} | {s['orth_min_deg']:.1f} | "
                 f"{s['points_orth_lt_25']} | {s['ar_max']:.0f} | {s['vr_max']:.0f} |")
    open(os.path.join(a.out, "cells_report.md"), "w").write("\n".join(L) + "\n")

    # every shape
    by_sig = defaultdict(list)
    for c in family:
        by_sig[signature[c]].append(c)
    S = [f"# {title}: every distinct converted cell shape ({len(by_sig)})", "",
         "| OpenFOAM cell (face sizes) | family | cells | SU2 elements per cell (typical) | added points | "
         "max volume error | min SU2 orthogonality at its points [deg] |", "|---|---|---|---|---|---|---|"]
    for sig, cells in sorted(by_sig.items(), key=lambda kv: -len(kv[1])):
        typ = Counter(tuple(sorted(per_cell[c]["elements"].items())) for c in cells).most_common(1)[0][0]
        S.append(f"| {sig} | {family[cells[0]]} | {len(cells):,} | " + ", ".join(f"{n} {k}" for k, n in typ) +
                 f" | {max(per_cell[c]['added_points'] for c in cells)} | "
                 f"{max(per_cell[c]['vol_rel_err'] for c in cells):.1e} | "
                 f"{min(per_cell[c]['orth_min'] for c in cells):.1f} |")
    open(os.path.join(a.out, "shapes.md"), "w").write("\n".join(S) + "\n")

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2})
    NAME = {"hex": "hexahedron", "prism": "prism", "pyramid": "pyramid", "tet": "tetrahedron"}
    PLURAL = {"hex": "hexahedra", "prism": "prisms", "pyramid": "pyramids", "tet": "tetrahedra"}
    NGON = {3: "triangle", 4: "quadrilateral", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon"}

    def faces_text(c):
        cnt = Counter(int(fsize[cfid[k]]) for k in range(coff[c], coff[c + 1]))
        parts = [f"{n} {NGON.get(sz, f'{sz}-gon')}{'s' if n > 1 else ''}" for sz, n in sorted(cnt.items())]
        return f"{sum(cnt.values())} faces: {', '.join(parts)}"

    def elements_text(r):
        parts = [f"{n} {(PLURAL if n > 1 else NAME)[k]}" for k, n in sorted(r["elements"].items(),
                 key=lambda kv: ("hex", "prism", "pyramid", "tet").index(kv[0]))]
        add = r["added_points"]
        return " + ".join(parts) + (", no vertex added" if not add else ", 1 vertex added")

    def view(ax, P):
        lo, hi = P.min(0), P.max(0); m = 0.5 * (lo + hi); r = 0.56 * (hi - lo).max()
        ax.set_xlim(m[0] - r, m[0] + r); ax.set_ylim(m[1] - r, m[1] + r); ax.set_zlim(m[2] - r, m[2] + r)
        ax.set_box_aspect((1, 1, 1), zoom=1.15); ax.set_proj_type("ortho"); ax.view_init(elev=22, azim=-60)
        ax.set_axis_off(); ax.computed_zorder = False

    def draw_cell(ax, c):
        F = faces_of(c)
        ax.add_collection3d(Poly3DCollection([X0[f] for f in F], facecolor="#d9d9d9", edgecolor=INK, lw=0.7, alpha=0.30))
        P = np.array(sorted({int(p) for f in F for p in f}))
        hmap = o2s.hex_with_hanging_nodes(mesh, c, coff, cfid) or {}
        hang = [p for p, k in hmap.items() if k >= 8]
        reg = [p for p in P if p not in set(hang)]
        ax.scatter(*X0[reg].T, s=9, c=INK, depthshade=False, zorder=4)
        if hang:
            ax.scatter(*X0[hang].T, s=46, facecolors="white", edgecolors=INK, linewidths=1.2, depthshade=False, zorder=5)
        return X0[P]

    def draw_su2(ax, c, shrink=0.72, spread=0.18):
        E = els_of[c]; pts = []
        cc = X[np.unique(N[E][N[E] >= 0])].mean(0)
        for e in E:
            t = int(T[e]); nd = N[e, :o2s.NODES[t]]
            P = X[nd]; cg = P.mean(0)
            Ps = cg + shrink * (P - cg) + spread * (cg - cc)                 # shrunk about its centroid, moved outward
            faces = [[i for i in f if i >= 0] for f in o2s.FACES[t]]
            ax.add_collection3d(Poly3DCollection([Ps[f] for f in faces], facecolor=COLOR[VTK[t]], edgecolor=INK,
                                                 lw=0.45, alpha=0.62))
            pts.append(P)
        add = [p for p in np.unique(N[E][N[E] >= 0]) if p >= n_orig]
        if add:
            ax.scatter(*X[add].T, s=130, c=INK, marker="*", depthshade=False, zorder=10)
        return np.vstack(pts)

    def legend(fig, y=0.005):
        h = [plt.Rectangle((0, 0), 1, 1, fc=COLOR[k], ec=INK, lw=0.4, alpha=0.75) for k in COLOR]
        h += [plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=3.5),
              plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.2, ms=7),
              plt.Line2D([], [], marker="*", ls="", c=INK, ms=10)]
        fig.legend(h, [NAME[k] for k in COLOR] + ["vertex", "hanging node", "added vertex (cell centroid)"],
                   loc="lower center", ncol=7, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, y), handlelength=1.4)

    FAM_TITLE = {"hanging-node hex": "Hexahedron with hanging nodes", "polygonal prism": "Prism with polygonal caps",
                 "polyhedron": "Other polyhedron"}
    picks_all = {}
    for fam in FAMILY_TEXT:
        cells = [c for c, f in family.items() if f == fam]
        if not cells:
            continue
        common = Counter(signature[c] for c in cells).most_common(1)[0][0]
        frequent = max((c for c in cells if signature[c] == common), key=lambda c: per_cell[c]["orth_min"])
        lowest = min(cells, key=lambda c: per_cell[c]["orth_min"])
        picks_all[fam] = [("most frequent shape", frequent)] + ([("lowest SU2 orthogonality", lowest)] if lowest != frequent else [])

    def cell_rows(fig, gs_rows, rows):
        for i, (fam, kind, c) in enumerate(rows):
            r = per_cell[c]
            ax1 = fig.add_subplot(gs_rows[i, 0], projection="3d"); P = draw_cell(ax1, c)
            ax2 = fig.add_subplot(gs_rows[i, 1], projection="3d"); draw_su2(ax2, c)
            view(ax1, P); view(ax2, P)
            ax1.set_title(f"OpenFOAM: {FAM_TITLE[fam].lower()}\n{faces_text(c)}", fontsize=9, pad=-2)
            ax2.set_title(f"SU2: {elements_text(r)}\nvolume error {r['vol_rel_err']:.0e} · min. orthogonality "
                          f"{r['orth_min']:.1f}°", fontsize=9, pad=-2)

    # one figure per family + an overview with the most frequent shape of each family
    for fam, picks in picks_all.items():
        rows = [(fam, k, c) for k, c in picks]
        fig = plt.figure(figsize=(9.2, 3.55 * len(rows) + 0.45), facecolor="white")
        gs = fig.add_gridspec(len(rows), 2, left=0.0, right=1.0, top=0.95, bottom=0.07, hspace=0.12, wspace=0.0)
        cell_rows(fig, gs, rows); legend(fig)
        fig.savefig(os.path.join(a.out, f"cells_{fam.replace(' ', '_').replace('-', '_')}.png"), dpi=130)
        plt.close(fig)
    rows = [(fam, picks[0][0], picks[0][1]) for fam, picks in picks_all.items()]
    fig = plt.figure(figsize=(9.2, 3.55 * len(rows) + 0.45), facecolor="white")
    gs = fig.add_gridspec(len(rows), 2, left=0.0, right=1.0, top=0.95, bottom=0.07, hspace=0.12, wspace=0.0)
    cell_rows(fig, gs, rows); legend(fig)
    fig.savefig(os.path.join(a.out, "gallery.png"), dpi=130); plt.close(fig)

    # quality distributions
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), facecolor="white")
    for ax, key, lab, logx in ((axs[0], "orth", "SU2 orthogonality angle [°]", False),
                               (axs[1], "ar", "SU2 CV face area aspect ratio", True),
                               (axs[2], "vr", "SU2 CV sub-volume ratio", True)):
        for qq, pts, col, name, ls in ((q, native_pts, SERIES[0], f"vertices of cells written unchanged ({len(native_pts):,})", "-"),
                                      (q, conv_pts, SERIES[1], f"vertices used only by converted cells ({len(conv_pts):,})", "-"),
                                      (qo, conv_pts, SERIES[2], "same vertices, --opt-vr 1000 --opt-apex 40", "--")):
            v = qq[key][pts]; v = v[np.isfinite(v)]
            bins = np.logspace(0, np.log10(max(v.max(), 10)), 50) if logx else np.linspace(0, 90, 46)
            ax.hist(v, bins=bins, histtype="step", lw=1.6, color=col, label=name, density=True, ls=ls)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(lab); ax.set_yscale("log"); ax.grid(alpha=0.25, color=INK2, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("probability density")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(a.out, "quality.png"), dpi=130); plt.close(fig)
    print(open(os.path.join(a.out, "cells_report.md")).read())


if __name__ == "__main__":
    main()
