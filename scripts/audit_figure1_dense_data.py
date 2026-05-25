from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "audit_dense"
OUT_DIR.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("figure1_base", ROOT / "scripts" / "plot_figure1_sci.py")
base = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(base)


BRANCHES = (
    ("Ls 0-90", 0.0, 90.0),
    ("Ls 90-180", 90.0, 180.0),
    ("Ls 180-270", 180.0, 270.0),
    ("Ls 270-360", 270.0, 360.0),
)


def write_rows(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def branch_medians(x: np.ndarray, y: np.ndarray, ls: np.ndarray, edges: np.ndarray, min_count: int = 300):
    rows = []
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(ls)
    x = x[finite]
    y = y[finite]
    ls = ls[finite]
    centers = 0.5 * (edges[:-1] + edges[1:])
    for label, start, end in BRANCHES:
        branch = (ls >= start) & (ls < end)
        for i, center in enumerate(centers):
            mask = branch & (x >= edges[i]) & (x < edges[i + 1]) & np.isfinite(y)
            count = int(np.count_nonzero(mask))
            median = ""
            if count >= min_count:
                median = float(np.nanmedian(y[mask]))
            rows.append([label, float(edges[i]), float(edges[i + 1]), float(center), count, median])
    return rows


def conditional_ls_dense(o3, temp, solar, wind_speed, ls_mod, ls_step=15.0):
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)
    flat_wind = wind_speed.reshape(-1)
    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)
    valid = np.isfinite(flat_o3) & np.isfinite(flat_temp) & np.isfinite(flat_solar) & np.isfinite(flat_wind)
    ranges = {"T": (165.0, 178.0), "S": (510.0, 715.0), "W": (19.0, 41.0)}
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
    return edges, centers, med, int(np.count_nonzero(mask)), ranges


def main() -> None:
    print("Loading OpenMars/MCD for dense audit...")
    o3, ls_cont, lat, ls_mod = base.load_openmars()
    mcd_ls = base.load_mcd_time_axis()
    temp = base.load_aligned_mcd_variable("Temperature", ls_cont, mcd_ls)
    solar = base.load_aligned_mcd_variable("Solar_Flux_DN", ls_cont, mcd_ls)
    u_wind = base.load_aligned_mcd_variable("U_Wind", ls_cont, mcd_ls)
    v_wind = base.load_aligned_mcd_variable("V_Wind", ls_cont, mcd_ls)
    wind_speed = np.sqrt(u_wind * u_wind + v_wind * v_wind).astype(np.float32)

    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)
    temp_edges = np.linspace(*np.nanpercentile(flat_temp[np.isfinite(flat_temp)], [1, 99]), 27)
    solar_edges = np.linspace(*np.nanpercentile(flat_solar[np.isfinite(flat_solar)], [1, 99]), 27)

    b_rows = branch_medians(flat_temp, flat_o3, flat_ls, temp_edges, min_count=300)
    c_rows = branch_medians(flat_solar, flat_o3, flat_ls, solar_edges, min_count=300)
    write_rows(
        OUT_DIR / "figure1b_temperature_branch_medians_dense.csv",
        ["branch", "temp_bin_start", "temp_bin_end", "temp_bin_center", "count", "median_o3"],
        b_rows,
    )
    write_rows(
        OUT_DIR / "figure1c_solar_flux_branch_medians_dense.csv",
        ["branch", "solar_bin_start", "solar_bin_end", "solar_bin_center", "count", "median_o3"],
        c_rows,
    )

    d_edges, cond_x, cond_y, cond_n, cond_ranges = conditional_ls_dense(o3, temp, solar, wind_speed, ls_mod, 15.0)
    d_rows = []
    for i, center in enumerate(cond_x):
        value = cond_y[i]
        d_rows.append([float(d_edges[i]), float(d_edges[i + 1]), float(center), "" if not np.isfinite(value) else float(value)])
    write_rows(
        OUT_DIR / "figure1d_conditional_ls_medians_dense.csv",
        ["ls_bin_start", "ls_bin_end", "ls_bin_center", "conditional_median_o3"],
        d_rows,
    )

    valid_b = sum(1 for r in b_rows if r[-1] != "")
    valid_c = sum(1 for r in c_rows if r[-1] != "")
    valid_d = int(np.count_nonzero(np.isfinite(cond_y)))
    summary = [
        ["B_temperature_bins_per_branch", len(temp_edges) - 1],
        ["B_valid_points_total", valid_b],
        ["C_solar_bins_per_branch", len(solar_edges) - 1],
        ["C_valid_points_total", valid_c],
        ["D_ls_bin_width_deg", 15.0],
        ["D_valid_points", valid_d],
        ["conditional_sample_count", cond_n],
        ["conditional_T_range", f"{cond_ranges['T'][0]}-{cond_ranges['T'][1]}"],
        ["conditional_S_range", f"{cond_ranges['S'][0]}-{cond_ranges['S'][1]}"],
        ["conditional_W_range", f"{cond_ranges['W'][0]}-{cond_ranges['W'][1]}"],
        ["note", "All plotted points are bin medians from original data; no interpolation or smoothing."],
    ]
    write_rows(OUT_DIR / "figure1_dense_audit_summary.csv", ["item", "value"], summary)
    print(f"Wrote dense audit files to {OUT_DIR}")
    for key, value in summary:
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
