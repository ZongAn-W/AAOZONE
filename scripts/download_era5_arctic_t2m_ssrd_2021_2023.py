"""
Download ERA5 daily statistics for Arctic sea-ice experiments.

Required one-time setup:
1. Register/login at https://cds.climate.copernicus.eu/
2. Create a Personal Access Token and save it to %USERPROFILE%\\.cdsapirc:
      url: https://cds.climate.copernicus.eu/api
      key: <PERSONAL-ACCESS-TOKEN>
3. Accept the terms of use on the dataset page:
      https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics
4. Install cdsapi into the Python environment:
      python -m pip install "cdsapi>=0.7.7"
"""

from pathlib import Path

import cdsapi


OUT = Path(r"E:\AAOzone\Dataset\ERA5\arctic_daily_t2m_ssrd_2021_2023")
OUT.mkdir(parents=True, exist_ok=True)

YEARS = ["2021", "2022", "2023"]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]

# North, West, South, East. 50N keeps the file smaller while covering the
# Arctic marginal ice zone relevant to the downloaded NSIDC north grid.
AREA = [90, -180, 50, 180]

DATASET = "derived-era5-single-levels-daily-statistics"


def retrieve(client, variable, statistic, year, target):
    request = {
        "product_type": "reanalysis",
        "variable": [variable],
        "year": [year],
        "month": MONTHS,
        "day": DAYS,
        "daily_statistic": statistic,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "zip",
    }
    path = OUT / target
    if path.exists() and path.stat().st_size > 0:
        print(f"skip existing: {path}")
        return
    print(f"requesting {variable} -> {path}")
    client.retrieve(DATASET, request, str(path))


def main():
    client = cdsapi.Client()
    for year in YEARS:
        retrieve(client, "2m_temperature", "daily_mean", year, f"era5_arctic_50N_t2m_daily_mean_{year}.zip")
        retrieve(
            client,
            "surface_solar_radiation_downwards",
            "daily_sum",
            year,
            f"era5_arctic_50N_ssrd_daily_sum_{year}.zip",
        )
    print(f"saved_dir={OUT}")


if __name__ == "__main__":
    main()
