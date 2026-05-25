import glob
import os
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import seaborn as sns
from scipy.interpolate import interp1d


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPENMARS_DIR = os.path.join(BASE_DIR, "Dataset", "OpenMars")
MCD_DIR = os.path.join(BASE_DIR, "Dataset", "MCDALL")
OUT_DIR = os.path.join(BASE_DIR, "模型消融实验", "训练过程")
OUT_PNG = os.path.join(OUT_DIR, "correlation_O3_U_V_temp_dust_ssrd.png")
OUT_CSV = os.path.join(OUT_DIR, "correlation_O3_U_V_temp_dust_ssrd.csv")


def natural_sort_key(path):
    name = os.path.basename(path)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"([0-9]+)", name)]


def merge_sol_hour(x):
    sol, hour, lat, lon = x.shape
    return x.reshape(sol * hour, lat, lon)


def clean_invalid(x, name):
    x = np.array(x, dtype=np.float32)
    bad = ~np.isfinite(x) | (np.abs(x) > 1e10)
    if np.any(bad):
        print(f"{name}: cleaned {int(bad.sum())} invalid values")
        x[bad] = np.nan
    return np.nan_to_num(x, nan=0.0)


def unwrap_ls(ls_array):
    ls_array = np.asarray(ls_array, dtype=np.float64)
    ls_unwrapped = np.copy(ls_array)
    year_offset = 0.0
    for i in range(1, len(ls_unwrapped)):
        if ls_array[i] < ls_array[i - 1] - 180:
            year_offset += 360.0
        ls_unwrapped[i] += year_offset
    return ls_unwrapped


def expand_sol_ls_to_hourly(ls_tmp, hours):
    ls_tmp = np.asarray(ls_tmp, dtype=np.float64)
    expanded = np.zeros(len(ls_tmp) * hours, dtype=np.float64)
    for i, ls_start in enumerate(ls_tmp):
        if i < len(ls_tmp) - 1:
            ls_end = ls_tmp[i + 1]
            if ls_end < ls_start:
                ls_end += 360.0
        else:
            ls_end = ls_start + (ls_tmp[1] - ls_tmp[0] if len(ls_tmp) > 1 else 0.5)
        expanded[i * hours : (i + 1) * hours] = np.linspace(ls_start, ls_end, hours, endpoint=False)
    return expanded % 360.0


def load_openmars_o3():
    files = sorted(glob.glob(os.path.join(OPENMARS_DIR, "*.nc")), key=natural_sort_key)
    if not files:
        raise FileNotFoundError(f"No OpenMars nc files found in {OPENMARS_DIR}")

    o3_list = []
    ls_list = []
    for path in files:
        with nc.Dataset(path) as ds:
            o3_list.append(ds.variables["o3col"][:])
            if "Ls" in ds.variables:
                ls_list.append(ds.variables["Ls"][:])
            elif "ls" in ds.variables:
                ls_list.append(ds.variables["ls"][:])
            else:
                raise ValueError(f"No Ls variable in {path}")

    o3 = np.concatenate(o3_list, axis=0)
    ls = np.concatenate(ls_list, axis=0)
    return clean_invalid(o3, "OpenMars O3"), ls


def load_mcd_fields():
    source_to_short = {
        "U_Wind": "U",
        "V_Wind": "V",
        "Temperature": "temp",
        "Dust_Optical_Depth": "dust",
        "Solar_Flux_DN": "ssrd",
    }
    data_lists = {short: [] for short in source_to_short.values()}
    ls_list = []
    target_files = [
        os.path.join(MCD_DIR, "MCD_MY27_Lat-90-90_real.nc"),
        os.path.join(MCD_DIR, "MCD_MY28_Lat-90-90_real.nc"),
    ]

    for path in target_files:
        if not os.path.exists(path):
            print(f"Skipping missing MCD file: {path}")
            continue
        print(f"Reading MCD: {os.path.basename(path)}")
        with nc.Dataset(path) as ds:
            for source, short in source_to_short.items():
                if source not in ds.variables:
                    raise KeyError(f"Missing variable {source} in {path}")
                data_lists[short].append(merge_sol_hour(ds.variables[source][:]))

            if "Ls" in ds.variables:
                ls_tmp = ds.variables["Ls"][:]
            elif "ls" in ds.variables:
                ls_tmp = ds.variables["ls"][:]
            else:
                raise ValueError(f"No Ls variable in {path}")

            sample = ds.variables["U_Wind"]
            sol_dim, hour_dim = sample.shape[0], sample.shape[1]
            if ls_tmp.ndim == 1 and len(ls_tmp) == sol_dim:
                ls_list.append(expand_sol_ls_to_hourly(ls_tmp, hour_dim))
            else:
                ls_list.append(np.asarray(ls_tmp).reshape(-1))

    fields = {}
    for short, chunks in data_lists.items():
        if not chunks:
            raise FileNotFoundError(f"No data loaded for {short}")
        fields[short] = clean_invalid(np.concatenate(chunks, axis=0), short)

    # Same harmless positive rescaling used in the old script for solar flux.
    fields["ssrd"] = fields["ssrd"] / (np.max(fields["ssrd"]) + 1e-6)
    mcd_ls = np.concatenate(ls_list, axis=0)
    return fields, mcd_ls


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    y_raw, om_ls_raw = load_openmars_o3()
    fields, mcd_ls_raw = load_mcd_fields()

    om_ls_continuous = unwrap_ls(om_ls_raw)
    mcd_ls_continuous = unwrap_ls(mcd_ls_raw)

    print(f"OpenMars O3 shape: {y_raw.shape}")
    print(f"MCD time-alignment source length: {len(mcd_ls_continuous)}")
    print(f"OpenMars Ls range: {om_ls_continuous.min():.2f} ~ {om_ls_continuous.max():.2f}")
    print(f"MCD Ls range: {mcd_ls_continuous.min():.2f} ~ {mcd_ls_continuous.max():.2f}")

    for key in list(fields.keys()):
        interpolator = interp1d(
            mcd_ls_continuous,
            fields[key],
            axis=0,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
        )
        fields[key] = interpolator(om_ls_continuous)
        print(f"Aligned {key}: {fields[key].shape}")

    var_names = ["O3", "U", "V", "temp", "dust", "ssrd"]
    series = {
        "O3": y_raw.mean(axis=(1, 2)),
        "U": fields["U"].mean(axis=(1, 2)),
        "V": fields["V"].mean(axis=(1, 2)),
        "temp": fields["temp"].mean(axis=(1, 2)),
        "dust": fields["dust"].mean(axis=(1, 2)),
        "ssrd": fields["ssrd"].mean(axis=(1, 2)),
    }

    data_corr = np.stack([series[name] for name in var_names], axis=1)
    corr = np.corrcoef(data_corr, rowvar=False)

    np.savetxt(
        OUT_CSV,
        corr,
        delimiter=",",
        fmt="%.8f",
        header=",".join(var_names),
        comments="",
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        corr,
        xticklabels=var_names,
        yticklabels=var_names,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.85},
    )
    plt.title("Variable-O3 Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close()

    print(f"Saved PNG: {OUT_PNG}")
    print(f"Saved CSV: {OUT_CSV}")
    print("Correlation matrix:")
    for name, row in zip(var_names, corr):
        print(name, " ".join(f"{v: .4f}" for v in row))


if __name__ == "__main__":
    main()
