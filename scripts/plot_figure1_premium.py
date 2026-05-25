from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / "figures" / "figure1_motivation_nonstationarity_premium_dense_clean"


spec = importlib.util.spec_from_file_location("figure1_base", ROOT / "scripts" / "plot_figure1_sci.py")
base = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(base)


BRANCHES = (
    ("Ls 0-90", 0.0, 90.0, "#4C78A8"),
    ("Ls 90-180", 90.0, 180.0, "#D0833F"),
    ("Ls 180-270", 180.0, 270.0, "#4A9D88"),
    ("Ls 270-360", 270.0, 360.0, "#B77AA4"),
)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#44505c",
            "axes.labelcolor": "#26323d",
            "xtick.color": "#44505c",
            "ytick.color": "#44505c",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.labelsize": 7.7,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 180,
            "savefig.dpi": 600,
        }
    )


def style_axes(ax: mpl.axes.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_color("#44505c")
    ax.tick_params(direction="out", length=2.8, width=0.6, pad=2.2)
    ax.grid(True, axis=grid_axis, color="#dfe4ea", lw=0.42, alpha=0.65)
    ax.set_facecolor("white")


def add_panel_label(ax: mpl.axes.Axes, label: str, title: str) -> None:
    ax.text(
        0.0,
        1.055,
        f"{label} {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#17212b",
    )


def median_by_branch(x: np.ndarray, y: np.ndarray, ls_mod: np.ndarray, edges: np.ndarray):
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    ls_mod = ls_mod[finite]
    for label, start, end, color in BRANCHES:
        branch = (ls_mod >= start) & (ls_mod < end)
        bx, by = base.median_by_bins(x[branch], y[branch], edges)
        yield label, bx, by, color


def plot_branch_response(ax, x, y, ls_mod, edges, xlabel, ylabel=True) -> None:
    last_points = []
    for label, bx, by, color in median_by_branch(x, y, ls_mod, edges):
        mask = np.isfinite(by)
        bx = bx[mask]
        by = by[mask]
        ax.plot(
            bx,
            by,
            color=color,
            lw=1.55,
            alpha=0.98,
            solid_capstyle="round",
            label=label.replace("-", "–") + "$^\\circ$",
            zorder=3,
        )
        ax.scatter(
            bx,
            by,
            s=12,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        if len(bx):
            last_points.append((bx[-1], by[-1], label, color))
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel("Median O$_3$")
    else:
        ax.set_ylabel("")
    style_axes(ax)
    return last_points


def annotate_last_points(ax, points, x_offset=0.012) -> None:
    x0, x1 = ax.get_xlim()
    dx = (x1 - x0) * x_offset
    for x, y, label, color in points:
        if not np.isfinite(y):
            continue
        short = label.replace("Ls ", "")
        txt = ax.text(
            x + dx,
            y,
            short + "$^\\circ$",
            fontsize=5.5,
            color=color,
            va="center",
            ha="left",
            clip_on=False,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])


def conditional_ls_curve_dense(
    o3: np.ndarray,
    temp: np.ndarray,
    solar: np.ndarray,
    wind_speed: np.ndarray,
    ls_mod: np.ndarray,
    ls_step: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, int, dict[str, tuple[float, float]]]:
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)
    flat_wind = wind_speed.reshape(-1)
    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)

    valid = np.isfinite(flat_o3) & np.isfinite(flat_temp) & np.isfinite(flat_solar) & np.isfinite(flat_wind)
    ranges = {
        "T": (165.0, 178.0),
        "S": (510.0, 715.0),
        "W": (19.0, 41.0),
    }
    mask = (
        valid
        & (flat_temp >= ranges["T"][0])
        & (flat_temp <= ranges["T"][1])
        & (flat_solar >= ranges["S"][0])
        & (flat_solar <= ranges["S"][1])
        & (flat_wind >= ranges["W"][0])
        & (flat_wind <= ranges["W"][1])
    )

    edges = np.arange(0.0, 360.0 + ls_step, ls_step, dtype=np.float32)
    centers, med = base.median_by_bins(flat_ls[mask], flat_o3[mask], edges, min_count=50)
    return centers, med, int(np.count_nonzero(mask)), ranges


def main() -> None:
    configure_style()

    print("Loading OpenMars...")
    o3, ls_cont, lat, ls_mod = base.load_openmars()
    print(f"OpenMars: o3={o3.shape}, Ls={float(np.nanmin(ls_mod)):.2f}-{float(np.nanmax(ls_mod)):.2f}")

    print("Loading and aligning MCD variables...")
    mcd_ls = base.load_mcd_time_axis()
    temp = base.load_aligned_mcd_variable("Temperature", ls_cont, mcd_ls)
    solar = base.load_aligned_mcd_variable("Solar_Flux_DN", ls_cont, mcd_ls)
    u_wind = base.load_aligned_mcd_variable("U_Wind", ls_cont, mcd_ls)
    v_wind = base.load_aligned_mcd_variable("V_Wind", ls_cont, mcd_ls)
    wind_speed = np.sqrt(u_wind * u_wind + v_wind * v_wind).astype(np.float32)
    del u_wind, v_wind

    print("Computing summaries...")
    ls_edges, _, heat = base.binned_zonal_mean(o3, ls_mod, lat)
    lat_edges = base.centers_to_edges(lat)

    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)

    # Denser binning than the earlier figure: every plotted point is still a bin median,
    # not an interpolated or smoothed value.
    temp_edges = np.linspace(*np.nanpercentile(flat_temp[np.isfinite(flat_temp)], [1, 99]), 27)
    solar_edges = np.linspace(*np.nanpercentile(flat_solar[np.isfinite(flat_solar)], [1, 99]), 27)
    cond_x, cond_y, cond_n, cond_ranges = conditional_ls_curve_dense(o3, temp, solar, wind_speed, ls_mod, ls_step=15.0)

    fig = plt.figure(figsize=(7.35, 5.1), facecolor="white")
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.28, 1.0],
        left=0.072,
        right=0.982,
        bottom=0.08,
        top=0.965,
        wspace=0.28,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(3, 1, hspace=0.45)
    ax_b = fig.add_subplot(right[0, 0])
    ax_c = fig.add_subplot(right[1, 0])
    ax_d = fig.add_subplot(right[2, 0])

    # Panel A: make the heatmap high-contrast but not harsh.
    vmin, vmax = np.nanpercentile(heat, [2.5, 99.3])
    mesh = ax_a.pcolormesh(
        ls_edges,
        lat_edges,
        heat,
        cmap="magma",
        shading="auto",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    for xpos, text in ((0, "0"), (90, "90"), (180, "180"), (270, "270")):
        ax_a.axvline(xpos, color="white", lw=0.7, ls=(0, (3, 3)), alpha=0.72)
        ax_a.text(
            xpos + 4,
            80,
            f"Ls={text}$^\\circ$",
            color="white",
            fontsize=7.0,
            va="top",
            path_effects=[pe.withStroke(linewidth=1.4, foreground="black", alpha=0.35)],
        )
    ax_a.set_xlim(0, 360)
    ax_a.set_ylim(-90, 90)
    ax_a.set_xlabel("Solar longitude, Ls (deg)")
    ax_a.set_ylabel("Latitude (deg)")
    ax_a.set_xticks([0, 90, 180, 270, 360])
    ax_a.set_yticks([-80, -40, 0, 40, 80])
    add_panel_label(ax_a, "(a)", "Seasonal migration of zonal-mean O$_3$")
    style_axes(ax_a, grid_axis="y")
    ax_a.grid(False, axis="x")

    # Keep the colorbar inside panel A to avoid the central gutter becoming a stack
    # of vertical labels between the large heatmap and the right-column panels.
    cax = inset_axes(ax_a, width="2.2%", height="32%", loc="lower right", borderpad=0.95)
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label("O$_3$", labelpad=3, fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.6, length=2.0, width=0.45, color="#44505c")
    cbar.outline.set_linewidth(0.45)
    cbar.outline.set_edgecolor("#44505c")

    # Panels B-C: branch curves with restrained colors and direct labels.
    pts_b = plot_branch_response(ax_b, flat_temp, flat_o3, flat_ls, temp_edges, "Temperature (K)")
    add_panel_label(ax_b, "(b)", "Temperature-conditioned branching")
    ax_b.set_xlim(temp_edges[0], temp_edges[-1] + 4.5)
    ax_b.legend(
        frameon=False,
        loc="upper right",
        ncol=2,
        handlelength=1.5,
        columnspacing=0.9,
        labelspacing=0.25,
        borderaxespad=0.15,
        fontsize=5.7,
    )

    pts_c = plot_branch_response(ax_c, flat_solar, flat_o3, flat_ls, solar_edges, "Downward solar flux")
    add_panel_label(ax_c, "(c)", "Solar-flux-conditioned branching")
    ax_c.set_xlim(solar_edges[0], solar_edges[-1] + 28.0)

    # Panel D: residual signal with very light seasonal background bands.
    season_spans = (
        (0, 90, "#edf4f8"),
        (90, 180, "#f7efe7"),
        (180, 270, "#ecf5f1"),
        (270, 360, "#f7eef4"),
    )
    for start, end, color in season_spans:
        ax_d.axvspan(start, end, color=color, alpha=0.72, lw=0, zorder=0)
    mask = np.isfinite(cond_y)
    ax_d.plot(cond_x[mask], cond_y[mask], color="#3d4650", lw=1.6, solid_capstyle="round", zorder=3)
    ax_d.scatter(cond_x[mask], cond_y[mask], s=14, color="#3d4650", edgecolor="white", linewidth=0.45, zorder=4)
    for xpos in (90, 180, 270):
        ax_d.axvline(xpos, color="#9aa5b1", lw=0.7, ls=(0, (3, 3)), alpha=0.8, zorder=1)
    ax_d.set_xlim(0, 360)
    ax_d.set_xlabel("Solar longitude, Ls (deg)")
    ax_d.set_ylabel("Conditional median O$_3$")
    ax_d.set_xticks([0, 90, 180, 270, 360])
    style_axes(ax_d, grid_axis="y")
    add_panel_label(ax_d, "(d)", "Residual phase signal after conditioning")
    range_text = (
        f"n={cond_n:,}; T {cond_ranges['T'][0]:.0f}-{cond_ranges['T'][1]:.0f} K; "
        f"S {cond_ranges['S'][0]:.0f}-{cond_ranges['S'][1]:.0f}; "
        f"|V| {cond_ranges['W'][0]:.0f}-{cond_ranges['W'][1]:.0f}"
    )
    ax_d.text(
        0.02,
        0.94,
        range_text,
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=5.8,
        color="#596575",
    )

    OUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        out_path = OUT_BASE.with_suffix(suffix)
        fig.savefig(out_path, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
