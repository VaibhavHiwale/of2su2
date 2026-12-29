#!/usr/bin/env python3
"""of2su2's mesh quality vs SU2's own MESH_QUALITY output, vertex by vertex.

usage: python3 plot_quality_match.py <mesh.su2> <flow.vtk from SU2 (PARAVIEW_ASCII, MESH_QUALITY)> <out.png>
"""
import os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import of2su2 as o2s  # noqa: E402

INK, INK2, C = "#191919", "#666666", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2})


def main():
    su2, vtk, out = sys.argv[1:4]
    X, T, N, B, P, names = o2s.read_su2(su2)
    q = o2s.su2_quality(X, N, T, B, P)
    _, ref = o2s.read_su2_vtk(vtk, len(X))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), facecolor="white")
    for ax, key, rk, lab, log in ((axs[0], "orth", "orthogonality", "orthogonality angle [°]", False),
                                  (axs[1], "ar", "aspectratio", "CV face area aspect ratio", True),
                                  (axs[2], "vr", "volumeratio", "CV sub-volume ratio", True)):
        a, b = ref[rk], q[key]; ok = np.isfinite(a) & np.isfinite(b)
        err = np.abs(b[ok] - a[ok]) / np.maximum(np.abs(a[ok]), 1e-30)
        lo, hi = min(a[ok].min(), b[ok].min()), max(a[ok].max(), b[ok].max())
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, zorder=1)
        ax.scatter(a[ok], b[ok], s=4, color=C, alpha=0.5, lw=0, zorder=2)
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(f"SU2: {lab}"); ax.set_ylabel(f"of2su2: {lab}")
        ax.set_title(f"{ok.sum():,} vertices, max. relative difference {err.max():.0e}", loc="left", fontsize=9)
        ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=0.25, color=INK2, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Mesh quality per vertex: of2su2 report vs SU2 MESH_QUALITY output (SU2 v8.5.0)", fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out, dpi=130)
    print("written", out)


if __name__ == "__main__":
    main()
