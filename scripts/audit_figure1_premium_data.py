from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "audit"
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
    for label, start, end in BRANCHES:
        branch = (ls >= start) & (ls < end)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for i, center in enumerate(centers):
            mask = branch & (x >= edges[i]) & (x < edges[i + 1]) & np.isfinite(y)
            count = int(np.count_nonzero(mask))
            median = np.nan
            if count >= min_count:
                median = float(np.nanmedian(y[mask]))
            rows.append([label, float(edges[i]), float(edges[i + 1]), float(center), count, median])
    return rows


def main() -> None:
    print("Loading OpenMars...")
    o3, ls_cont, lat, ls_mod = base.load_openmars()
    print(f"OpenMars o3 shape: {o3.shape}")
    print(f"Ls mod range: {float(np.nanmin(ls_mod)):.6f} to {float(np.nanmax(ls_mod)):.6f}")
    print(f"O3 finite range: {float(np.nanmin(o3)):.6f} to {float(np.nanmax(o3)):.6f}")

    print("Loading MCD variables...")
    mcd_ls = base.load_mcd_time_axis()
    temp = base.load_aligned_mcd_variable("Temperature", ls_cont, mcd_ls)
    solar = base.load_aligned_mcd_variable("Solar_Flux_DN", ls_cont, mcd_ls)
    u_wind = base.load_aligned_mcd_variable("U_Wind", ls_cont, mcd_ls)
    v_wind = base.load_aligned_mcd_variable("V_Wind", ls_cont, mcd_ls)
    wind_speed = np.sqrt(u_wind * u_wind + v_wind * v_wind).astype(np.float32)

    ls_edges, ls_centers, heat = base.binned_zonal_mean(o3, ls_mod, lat)
    heat_rows = []
    for li, lat_value in enumerate(lat):
        for xi, center in enumerate(ls_centers):
            value = heat[li, xi]
            if np.isfinite(value):
                heat_rows.append([float(lat_value), float(ls_edges[xi]), float(ls_edges[xi + 1]), float(center), float(value)])
    write_rows(
        OUT_DIR / "figure1a_zonal_o3_by_lat_ls.csv",
        ["latitude", "ls_bin_start", "ls_bin_end", "ls_bin_center", "zonal_mean_o3"],
        heat_rows,
    )

    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)

    temp_edges = np.linspace(*np.nanpercentile(flat_temp[np.isfinite(flat_temp)], [1, 99]), 18)
    solar_edges = np.linspace(*np.nanpercentile(flat_solar[np.isfinite(flat_solar)], [1, 99]), 18)

    b_rows = branch_medians(flat_temp, flat_o3, flat_ls, temp_edges, min_count=300)
    c_rows = branch_medians(flat_solar, flat_o3, flat_ls, solar_edges, min_count=300)
    write_rows(
        OUT_DIR / "figure1b_temperature_branch_medians.csv",
        ["branch", "temp_bin_start", "temp_bin_end", "temp_bin_center", "count", "median_o3"],
        b_rows,
    )
    write_rows(
        OUT_DIR / "figure1c_solar_flux_branch_medians.csv",
        ["branch", "solar_bin_start", "solar_bin_end", "solar_bin_center", "count", "median_o3"],
        c_rows,
    )

    cond_x, cond_y, cond_n, cond_ranges = base.conditional_ls_curve(o3, temp, solar, wind_speed, ls_mod)
    d_rows = []
    d_edges = np.arange(0.0, 361.0, 20.0, dtype=np.float32)
    for i, center in enumerate(cond_x):
        value = cond_y[i]
        d_rows.append([float(d_edges[i]), float(d_edges[i + 1]), float(center), "" if not np.isfinite(value) else float(value)])
    write_rows(
        OUT_DIR / "figure1d_conditional_ls_medians.csv",
        ["ls_bin_start", "ls_bin_end", "ls_bin_center", "conditional_median_o3"],
        d_rows,
    )

    summary_rows = [
        ["o3_shape", str(o3.shape)],
        ["lat_count", len(lat)],
        ["time_count", len(ls_mod)],
        ["ls_min", float(np.nanmin(ls_mod))],
        ["ls_max", float(np.nanmax(ls_mod))],
        ["o3_min", float(np.nanmin(o3))],
        ["o3_max", float(np.nanmax(o3))],
        ["temperature_percentile_1", float(temp_edges[0])],
        ["temperature_percentile_99", float(temp_edges[-1])],
        ["solar_percentile_1", float(solar_edges[0])],
        ["solar_percentile_99", float(solar_edges[-1])],
        ["conditional_sample_count", cond_n],
        ["conditional_T_range", f"{cond_ranges['T'][0]}-{cond_ranges['T'][1]}"],
        ["conditional_S_range", f"{cond_ranges['S'][0]}-{cond_ranges['S'][1]}"],
        ["conditional_W_range", f"{cond_ranges['W'][0]}-{cond_ranges['W'][1]}"],
    ]
    write_rows(OUT_DIR / "figure1_premium_audit_summary.csv", ["item", "value"], summary_rows)

    print(f"Wrote audit files to {OUT_DIR}")
    print("Summary:")
    for key, value in summary_rows:
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
