"""Text-free vector graphic for ScanRefer Multiple IR@0.50 ablation (labels placed in LaTeX/TikZ)."""

import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    plt.rcParams.update({
        "pdf.compression": 9,
    })

    x = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    y = np.array([24.8, 21.6, 18.5, 12.6], dtype=float)

    navy = "#1F4E79"
    teal = "#0F766E"
    slate = "#334155"
    grid_c = "#D8DEE9"
    ref_c = "#94A3B8"

    fig, ax = plt.subplots(figsize=(5.6, 3.15), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.97, bottom=0.05)

    # Horizontal grid
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, color=grid_c, zorder=0)
    ax.set_axisbelow(True)

    # Soft fill under curve
    ax.fill_between(x, y, 9.0, color=navy, alpha=0.07, zorder=1)

    # Baseline and final dashed reference lines extending to total-drop arrow
    arrow_x = 3.22
    ax.plot(
        [0.0, arrow_x + 0.06], [y[0], y[0]],
        linestyle=(0, (4, 3)), linewidth=1.1, color=ref_c, zorder=1,
    )
    ax.plot(
        [3.0, arrow_x + 0.06], [y[-1], y[-1]],
        linestyle=(0, (4, 3)), linewidth=1.1, color=ref_c, zorder=1,
    )

    # Main curve
    ax.plot(x, y, color=navy, linewidth=2.6, zorder=3)

    # Markers (highlight final point in teal)
    ax.scatter(
        x[:-1], y[:-1], s=84, color=navy, edgecolor="white",
        linewidth=1.8, zorder=4,
    )
    ax.scatter(
        x[-1:], y[-1:], s=112, color=teal, edgecolor="white",
        linewidth=1.9, zorder=5,
    )

    # Vertical double-headed arrow for total drop
    ax.annotate(
        "",
        xy=(arrow_x, y[-1]),
        xytext=(arrow_x, y[0]),
        arrowprops=dict(
            arrowstyle="<->",
            color=teal,
            linewidth=1.6,
            shrinkA=1.5,
            shrinkB=1.5,
            mutation_scale=11,
        ),
        zorder=4,
    )

    # Pure ticks without text labels
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_yticks([10, 15, 20, 25])
    ax.set_yticklabels([])
    ax.set_xlim(-0.34, 3.40)
    ax.set_ylim(9.0, 28.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(slate)
    ax.spines["bottom"].set_color(slate)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(axis="both", colors=slate, width=0.95, length=4.5)

    fig.canvas.draw()

    def to_fig(dx, dy):
        fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((dx, dy)))
        return round(float(fx), 4), round(float(fy), 4)

    print("Normalized [0,1] figure coordinates for TikZ overlay:")
    print("  origin (xmin, ymin):", to_fig(-0.34, 9.0))
    print("  y_ticks:", {yv: to_fig(-0.34, yv) for yv in [10, 15, 20, 25]})
    print("  y_mid (18.75):", to_fig(-0.34, 18.75))
    print("  x_ticks:", {int(xv): to_fig(xv, 9.0) for xv in x})
    print("  points:", [(to_fig(xv, yv)) for xv, yv in zip(x, y)])
    print("  seg_midpoints:", [to_fig(0.46, 21.85), to_fig(1.48, 18.70), to_fig(2.44, 14.10)])
    print("  arrow_mid:", to_fig(3.26, 18.70))
    print("  top_right_badge:", to_fig(3.36, 27.90))

    out_dir = "/work/imc_lab/c_zhang/3D_grounding/reports"
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "ir_ablation_curve.png")
    pdf_path = os.path.join(out_dir, "ir_ablation_curve.pdf")
    art_path = "/home/c_zhang/.gemini/antigravity/brain/97174270-d998-41e3-9fe4-e90acb2dd18b/ir_ablation_curve.png"

    # Fixed canvas (no bbox_inches='tight') so PDF/PNG coordinates match fig.transFigure 1:1
    fig.savefig(png_path, dpi=200, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    img = Image.open(png_path).convert("RGB")
    q_img = img.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q_img.save(png_path, optimize=True)

    shutil.copy2(png_path, art_path)
    print(f"Saved: {png_path} ({os.path.getsize(png_path)/1024:.1f} KB)")
    print(f"Saved: {pdf_path} ({os.path.getsize(pdf_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
