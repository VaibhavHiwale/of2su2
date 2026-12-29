#!/usr/bin/env python3
"""Workflow diagram for the README: OpenFOAM mesh -> of2su2 -> SU2.  usage: python3 plot_workflow.py <out.png>"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, EDGE, FILL, ACC = "#191919", "#666666", "#9c9c9c", "#f5f5f5", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})

BOXES = [
    ("OpenFOAM mesh", ["constant/polyMesh", "(snappyHexMesh, other", "OpenFOAM meshers)", "ASCII or binary"], FILL, EDGE),
    ("of2su2", ["hex, prism, pyramid, tet: kept", "hanging-node hex → patterns",
                "polygonal prism → prisms", "polyhedron → pyramids + tets",
                "cellZones → SU2 zones"], "#e8f1fc", ACC),
    ("checks", ["no inverted element", "every face matched", "volume conserved",
                "SU2 orientation + quality", "(as SU2 computes them)"], FILL, EDGE),
    ("SU2", ["mesh.su2 (NZONE= if zoned)", "mesh.su2.json: report", "mesh.su2.info.json:", "patches, zones, interfaces"], FILL, EDGE),
]


def main():
    fig, ax = plt.subplots(figsize=(12, 2.9), facecolor="white")
    ax.set_xlim(0, 12); ax.set_ylim(0, 2.9); ax.axis("off")
    w, h, gap, x = 2.6, 2.3, 0.45, 0.15
    for i, (title, lines, fc, ec) in enumerate(BOXES):
        ax.add_patch(FancyBboxPatch((x, 0.3), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, 0.3 + h - 0.3, title, ha="center", va="center", fontsize=11, weight="bold")
        for k, t in enumerate(lines):
            ax.text(x + w / 2, 0.3 + h - 0.72 - 0.32 * k, t, ha="center", va="center", fontsize=8.6, color=INK)
        if i < len(BOXES) - 1:
            ax.annotate("", xy=(x + w + gap - 0.06, 0.3 + h / 2), xytext=(x + w + 0.06, 0.3 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))
        x += w + gap
    fig.savefig(sys.argv[1], dpi=140, bbox_inches="tight", pad_inches=0.05)
    print("written", sys.argv[1])


if __name__ == "__main__":
    main()
