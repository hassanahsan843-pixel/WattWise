"""
prepare_real_data.py - Build the project's raw data from the real Kaggle download.

Source: "Smart meters in London" (Kaggle, jeanmidev), derived from the Low Carbon
London trial run by UK Power Networks.

Expects in data/raw/kaggle/:
    halfhourly_dataset.zip
    weather_hourly_darksky.csv.zip

Selection rule (decided before any modelling): from blocks 0-2, keep the 50
households with the most complete half-hourly readings in calendar year 2013.

Run with: python -m src.prepare_real_data
"""

import zipfile
from pathlib import Path

import pandas as pd

SOURCE = Path("data/raw/kaggle")
OUTPUT = Path("data/raw")
BLOCKS = [0, 1, 2]
YEAR = 2013
N_HOUSEHOLDS = 50
ENERGY = "energy(kWh/hh)"


def prepare() -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(SOURCE / "halfhourly_dataset.zip") as archive:
        for block in BLOCKS:
            with archive.open(f"halfhourly_dataset/block_{block}.csv") as handle:
                frame = pd.read_csv(handle, skipinitialspace=True)
            frame[ENERGY] = pd.to_numeric(frame[ENERGY], errors="coerce")
            stamps = pd.to_datetime(frame["tstp"])
            frames.append(frame[stamps.dt.year == YEAR])
    data = pd.concat(frames, ignore_index=True).drop_duplicates(["LCLid", "tstp"])

    # Keep only exact half-hour stamps (the source has a few off-grid rows)
    data = data[pd.to_datetime(data["tstp"]).dt.minute.isin([0, 30])]

    valid = data.dropna(subset=[ENERGY]).groupby("LCLid").size()
    ranked = valid.reset_index(name="n").sort_values(["n", "LCLid"], ascending=[False, True])
    chosen = ranked.head(N_HOUSEHOLDS)["LCLid"]
    subset = data[data["LCLid"].isin(chosen)].sort_values(["LCLid", "tstp"])
    subset.to_csv(OUTPUT / "london_smart_meters_2013.csv", index=False)

    with zipfile.ZipFile(SOURCE / "weather_hourly_darksky.csv.zip") as archive:
        with archive.open("weather_hourly_darksky.csv") as handle:
            weather = pd.read_csv(handle)
    weather = weather[pd.to_datetime(weather["time"]).dt.year == YEAR].sort_values("time")
    weather.to_csv(OUTPUT / "weather_hourly_darksky.csv", index=False)

    share = valid.loc[chosen] / (365 * 48)
    print(f"{len(subset):,} readings, {len(chosen)} households, completeness "
          f"{share.min():.2%} to {share.max():.2%}; {len(weather):,} weather rows")
    return subset


if __name__ == "__main__":
    prepare()
