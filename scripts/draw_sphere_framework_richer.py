from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT_SVG = ROOT / "figures" / "figure2_sphere_phasewarp_richer.svg"
OUT_PNG = ROOT / "figures" / "figure2_sphere_phasewarp_richer.png"


def add_round_box(ax, xy, width, height, facecolor, edgecolor="#d5dde6", lw=2.2, radius=0.03, alpha=1.0):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
        alpha=alpha,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(ax, start, end, color="#3f4b59", lw=2.5, mutation=18, alpha=1.0, connectionstyle="arc3"):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="->",
        mutation_scale=mutation,
        linewidth=lw,
        color=color,
        alpha=alpha,
        connectionstyle=connectionstyle,
        transform=ax.transAxes,
    )
    ax.add_patch(arrow)
    return arrow


def add_text(ax, x, y, text, size=18, weight="regular", color="#24313d", style="normal", ha="center", va="center"):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=size,
        fontweight=weight,
        color=color,
        style=style,
        ha=ha,
        va=va,
        family="DejaVu Sans",
    )


def heatmap_data(seed=0, scale=1.0, phase=0.0):
    xs = np.linspace(-1.1, 1.1, 54)
    ys = np.linspace(-0.8, 0.8, 28)
    xx, yy = np.meshgrid(xs, ys)
    field = (
        0.65 * np.sin(2.6 * xx + phase)
        + 0.45 * np.cos(3.2 * yy - 0.7 * phase)
        + 0.32 * np.sin(2.5 * xx * yy + phase)
        + 0.22 * xx
        - 0.15 * yy
    )
    rng = np.random.default_rng(seed)
    field += 0.04 * rng.normal(size=field.shape)
    return scale * field


def add_heatmap(fig, bbox, data, cmap, title=None, vmin=None, vmax=None, title_color="#40505f", border="#d1d9e2"):
    ax = fig.add_axes(bbox)
    ax.imshow(data, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(border)
        spine.set_linewidth(1.8)
    if title:
        ax.set_title(title, fontsize=9.5, color=title_color, pad=4, family="DejaVu Sans")
    return ax


def add_linepanel(fig, bbox):
    ax = fig.add_axes(bbox)
    t = np.linspace(0, 1, 180)
    ozone = 0.58 + 0.23 * np.sin(2.6 * np.pi * t + 0.35) + 0.07 * np.sin(9.5 * np.pi * t)
    baseline = 0.56 + 0.18 * np.sin(2.4 * np.pi * t - 0.15)
    corrected = ozone - 0.72 * (baseline - baseline.mean()) + 0.02
    ax.plot(t, ozone, color="#eb7c3f", lw=2.7, label="raw O3")
    ax.plot(t, baseline, color="#59b07d", lw=2.3, ls="--", label="seasonal baseline")
    ax.plot(t, corrected, color="#2f4f6f", lw=2.5, label=r"$\tilde O_\tau$")
    ax.fill_between(t, baseline, corrected, color="#59b07d", alpha=0.12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#d1d9e2")
        spine.set_linewidth(1.8)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_title("O3 history decomposed into baseline + residual", fontsize=9.5, color="#40505f", pad=4, family="DejaVu Sans")
    return ax


def add_stack_icon(ax, origin, width, height, colors, labels):
    x0, y0 = origin
    dy = height / max(len(colors), 1)
    for idx, (color, label) in enumerate(zip(colors, labels)):
        y = y0 + idx * dy
        rect = Rectangle(
            (x0 + 0.008 * idx, y),
            width,
            dy * 0.82,
            transform=ax.transAxes,
            facecolor=color,
            edgecolor="#ffffff",
            linewidth=1.4,
        )
        ax.add_patch(rect)
        add_text(ax, x0 + width + 0.03, y + dy * 0.40, label, size=10.8, ha="left", color="#485867")


def add_input_cube(ax):
    layers = [
        (0.074, 0.586, "#f7f9fc"),
        (0.088, 0.600, "#eef3f8"),
        (0.102, 0.614, "#e6eef9"),
    ]
    for x, y, fill in layers:
        rect = Rectangle((x, y), 0.092, 0.104, transform=ax.transAxes, facecolor=fill, edgecolor="#5a6775", linewidth=1.5)
        ax.add_patch(rect)
        for gx in np.linspace(x + 0.015, x + 0.077, 4):
            ax.plot([gx, gx], [y, y + 0.104], transform=ax.transAxes, color="#909dab", lw=0.7)
        for gy in np.linspace(y + 0.018, y + 0.086, 4):
            ax.plot([x, x + 0.092], [gy, gy], transform=ax.transAxes, color="#909dab", lw=0.7)
    add_arrow(ax, (0.075, 0.545), (0.075, 0.67), color="#556372", lw=2.2, mutation=14)
    add_arrow(ax, (0.072, 0.525), (0.13, 0.525), color="#556372", lw=2.2, mutation=14)
    add_arrow(ax, (0.132, 0.527), (0.172, 0.575), color="#556372", lw=2.2, mutation=14)


def add_orbit(ax):
    orbit = Ellipse((0.148, 0.235), 0.15, 0.084, facecolor="none", edgecolor="#2d3843", linewidth=2.3, transform=ax.transAxes)
    ax.add_patch(orbit)
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        x = 0.148 + 0.075 * np.cos(angle)
        y = 0.235 + 0.042 * np.sin(angle)
        ax.plot([0.148, x], [0.235, y], transform=ax.transAxes, color="#c6ced8", lw=0.7)
    sun = Circle((0.123, 0.235), 0.011, transform=ax.transAxes, facecolor="#f0cc1d", edgecolor="#b28a00", linewidth=1.4)
    mars = Circle((0.195, 0.274), 0.0085, transform=ax.transAxes, facecolor="#e65e4f", edgecolor="#9b2f22", linewidth=1.2)
    ax.add_patch(sun)
    ax.add_patch(mars)
    add_text(ax, 0.245, 0.288, r"$Ls$", size=14, weight="bold", color="#1f7a5a")
    for text, px, py in [("0°", 0.222, 0.235), ("90°", 0.148, 0.288), ("180°", 0.074, 0.235), ("270°", 0.148, 0.182)]:
        add_text(ax, px, py, text, size=9.2, color="#6a7685")


def add_theta_box(ax):
    add_round_box(ax, (0.455, 0.15), 0.07, 0.09, "#eff8f3", edgecolor="#8bc4a7", lw=2.2, radius=0.02)
    add_text(ax, 0.49, 0.196, r"$\theta_\tau$", size=22, weight="bold", color="#136c49")
    add_text(ax, 0.49, 0.148, "seasonal phase", size=9.5, color="#4f6a5c")


def add_wave_icon(fig, bbox):
    ax = fig.add_axes(bbox)
    t = np.linspace(0, 2 * np.pi, 300)
    ax.plot(t, np.sin(t), color="#1f9d70", lw=2.2)
    ax.plot(t, np.cos(t), color="#6e89d8", lw=2.2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("none")
    return ax


def build_figure():
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    inputs_panel = (0.03, 0.10, 0.21, 0.75)
    sphere_panel = (0.26, 0.10, 0.54, 0.75)
    forecast_panel = (0.82, 0.10, 0.15, 0.75)

    add_round_box(ax, inputs_panel[:2], inputs_panel[2], inputs_panel[3], "#eef5ff", edgecolor="#dae5f3", lw=2.0, radius=0.03)
    add_round_box(ax, sphere_panel[:2], sphere_panel[2], sphere_panel[3], "#eef4fb", edgecolor="#d8e1ec", lw=2.0, radius=0.03)
    add_round_box(ax, forecast_panel[:2], forecast_panel[2], forecast_panel[3], "#f3f6fb", edgecolor="#dbe2eb", lw=2.0, radius=0.03)

    add_text(ax, 0.135, 0.91, "Inputs", size=22, weight="bold", style="italic")
    add_text(ax, 0.53, 0.91, "SPHERE front-end", size=22, weight="bold", style="italic")
    add_text(ax, 0.895, 0.91, "Forecasting", size=22, weight="bold", style="italic")

    add_input_cube(ax)
    add_text(ax, 0.11, 0.47, "History fields", size=16, weight="bold", style="italic")
    add_text(ax, 0.11, 0.43, r"O$_3$, U, V, S, T", size=15, style="italic", color="#3b4958")
    add_text(ax, 0.11, 0.395, "spatiotemporal tensors", size=10.5, color="#6a7685")
    add_orbit(ax)
    add_text(ax, 0.10, 0.135, "Solar longitude of Mars", size=15, weight="bold", style="italic")
    add_text(ax, 0.10, 0.100, "physical seasonal coordinate", size=10.5, color="#6a7685")

    add_arrow(ax, (0.197, 0.62), (0.34, 0.62), lw=2.7, mutation=18)
    add_arrow(ax, (0.197, 0.235), (0.455, 0.235), color="#1f7a5a", lw=2.7, mutation=18)

    driver_box = add_round_box(ax, (0.335, 0.56), 0.285, 0.12, "#ffffff", edgecolor="#b9c7d6", lw=2.1, radius=0.02)
    ozone_box = add_round_box(ax, (0.335, 0.33), 0.205, 0.13, "#ffffff", edgecolor="#b9c7d6", lw=2.1, radius=0.02)
    add_text(ax, 0.477, 0.647, "Spatial seasonal modulation of drivers", size=16, weight="bold", style="italic")
    add_text(ax, 0.438, 0.302, "Ozone baseline correction", size=16, weight="bold", style="italic")

    add_theta_box(ax)
    add_wave_icon(fig, [0.445, 0.112, 0.09, 0.04])
    add_arrow(ax, (0.49, 0.24), (0.49, 0.56), color="#1f7a5a", lw=2.5, mutation=18)
    add_arrow(ax, (0.49, 0.24), (0.44, 0.33), color="#1f7a5a", lw=2.5, mutation=18)

    add_heatmap(fig, [0.35, 0.585, 0.07, 0.065], heatmap_data(seed=2, scale=1.0, phase=0.2), "coolwarm", title=r"raw $E_\tau$")
    add_heatmap(fig, [0.447, 0.585, 0.07, 0.065], heatmap_data(seed=2, scale=0.9, phase=1.1), "coolwarm", title=r"$E_{\sin}$")
    add_heatmap(fig, [0.53, 0.585, 0.07, 0.065], heatmap_data(seed=2, scale=0.85, phase=-0.8), "coolwarm", title=r"$E_{\cos}$")
    add_arrow(ax, (0.42, 0.617), (0.445, 0.617), color="#6681c4", lw=1.9, mutation=14)
    add_arrow(ax, (0.52, 0.617), (0.53, 0.617), color="#6681c4", lw=1.9, mutation=14)
    add_text(ax, 0.556, 0.535, "same driver field + different phase-conditioned branches", size=9.8, color="#6a7685")

    add_linepanel(fig, [0.35, 0.355, 0.16, 0.075])
    add_round_box(ax, (0.57, 0.335), 0.07, 0.10, "#fff3ec", edgecolor="#efb08b", lw=2.0, radius=0.02)
    add_text(ax, 0.605, 0.39, r"$\tilde O_\tau$", size=24, weight="bold", color="#b75625")
    add_text(ax, 0.605, 0.345, "baseline-corrected O3", size=9.3, color="#72584a")

    add_round_box(ax, (0.66, 0.385), 0.09, 0.10, "#ffffff", edgecolor="#b9c7d6", lw=2.0, radius=0.02)
    add_text(ax, 0.705, 0.433, "Concatenate", size=15, weight="bold")
    add_text(ax, 0.705, 0.397, "stack conditioned channels", size=9.3, color="#6a7685")

    add_arrow(ax, (0.62, 0.617), (0.705, 0.485), lw=2.5, mutation=18)
    add_arrow(ax, (0.64, 0.385), (0.66, 0.435), lw=2.5, mutation=18)
    add_arrow(ax, (0.54, 0.395), (0.57, 0.395), color="#cc6d3a", lw=2.5, mutation=18)

    add_round_box(ax, (0.675, 0.215), 0.08, 0.10, "#eef2ff", edgecolor="#c5d0ef", lw=2.0, radius=0.02)
    add_text(ax, 0.715, 0.266, r"$Z$", size=28, weight="bold", color="#2d4684")
    add_text(ax, 0.715, 0.220, "enhanced feature tensor", size=9.3, color="#5d6f98")
    add_stack_icon(
        ax,
        origin=(0.64, 0.215),
        width=0.025,
        height=0.10,
        colors=["#f2a36d", "#7fa0f6", "#b1c3ff", "#7393e0", "#93b1ff"],
        labels=[r"$\tilde O$", r"$U_{\sin}, U_{\cos}$", r"$V_{\sin}, V_{\cos}$", r"$S_{\sin}, S_{\cos}$", r"$T_{\sin}, T_{\cos}$"],
    )
    add_arrow(ax, (0.705, 0.385), (0.715, 0.315), lw=2.5, mutation=18)

    add_round_box(ax, (0.845, 0.26), 0.10, 0.12, "#ffffff", edgecolor="#b9c7d6", lw=2.1, radius=0.02)
    add_text(ax, 0.895, 0.33, "Forecasting\nbackbone", size=18, weight="bold", style="italic")
    add_text(ax, 0.895, 0.245, "PredRNNv2\nConvLSTM\nTransformer", size=11.5, color="#556372")
    add_arrow(ax, (0.755, 0.265), (0.845, 0.32), lw=2.7, mutation=18)

    pred_a = heatmap_data(seed=4, scale=1.0, phase=0.45)
    pred_b = heatmap_data(seed=4, scale=1.0, phase=0.95)
    pred_c = heatmap_data(seed=4, scale=1.0, phase=1.35)
    add_heatmap(fig, [0.845, 0.545, 0.035, 0.09], pred_a, "magma", title=r"$t{+}1$")
    add_heatmap(fig, [0.888, 0.545, 0.035, 0.09], pred_b, "magma", title=r"$t{+}2$")
    add_heatmap(fig, [0.931, 0.545, 0.035, 0.09], pred_c, "magma", title=r"$t{+}3$")
    add_round_box(ax, (0.845, 0.66), 0.12, 0.06, "#ffffff", edgecolor="#b9c7d6", lw=2.0, radius=0.02)
    add_text(ax, 0.905, 0.69, "Predicted ozone fields", size=15, weight="bold", style="italic")
    add_arrow(ax, (0.895, 0.38), (0.895, 0.66), lw=2.7, mutation=18)

    add_text(ax, 0.49, 0.83, "Convert scalar seasonal phase into spatially heterogeneous conditioned features", size=12.5, color="#607080")
    add_text(ax, 0.895, 0.47, "multi-step ozone rollout", size=11.5, color="#6a7685")

    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    build_figure()
    print(f"Wrote {OUT_SVG}")
    print(f"Wrote {OUT_PNG}")
