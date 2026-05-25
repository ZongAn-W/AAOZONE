"""
Download lightweight ERA5 monthly means for Arctic sea-ice diagnostics.

This uses the precomputed ERA5 monthly-means dataset rather than the CDS
"daily statistics" post-processing service, which can stay queued for hours.

Run in PowerShell:
  $env:PYTHONPATH='E:\\AAOzone\\.tmp\\pydeps_cdsapi'
  & 'C:\\Users\\29737\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe' 'E:\\AAOzone\\scripts\\download_era5_arctic_monthly_t2m_ssrd_2021_2023.py'
"""

from pathlib import Path

import cdsapi


OUT = Path(r"E:\AAOzone\Dataset\ERA5\arctic_monthly_t2m_ssrd_2021_2023")
OUT.mkdir(parents=True, exist_ok=True)

DATASET = "reanalysis-era5-single-levels-monthly-means"
TARGET = OUT / "era5_arctic_60N_t2m_ssrd_monthly_2021_2023.zip"

REQUEST = {
    "product_type": ["monthly_averaged_reanalysis"],
    "variable": [
        "2m_temperature",
        "surface_solar_radiation_downwards",
    ],
    "year": ["2021", "2022", "2023"],
    "month": [f"{m:02d}" for m in range(1, 13)],
    "time": ["00:00"],
    "area": [90, -180, 60, 180],
    "data_format": "netcdf",
    "download_format": "zip",
}


def main():
    if TARGET.exists() and TARGET.stat().st_size > 0:
        print(f"skip existing: {TARGET}")
        return
    client = cdsapi.Client()
    print(f"requesting monthly ERA5 -> {TARGET}")
    client.retrieve(DATASET, REQUEST, str(TARGET))
    print(f"saved={TARGET}")


if __name__ == "__main__":
    main()
