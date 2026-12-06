"""
generate_test_fixtures.py - Build the representative and boundary test CSV files.

The representative files are 30 real days from one London household. The
anomalous copy has hand-injected faults, so its anomalies are artificial.

Run with: python -m src.generate_test_fixtures
"""

from pathlib import Path

import numpy as np
import pandas as pd

ENERGY = "energy(kWh/hh)"


def pick_month(raw: pd.DataFrame) -> pd.DataFrame:
    """First household (by ID) with a complete May 2013 and no zero readings."""
    raw = raw.assign(stamp=pd.to_datetime(raw["tstp"]))
    may = raw[(raw["stamp"] >= "2013-05-01") & (raw["stamp"] < "2013-05-31")]
    for _, group in may.groupby("LCLid"):
        if len(group) == 30 * 48 and (group[ENERGY] > 0).all():
            return group.sort_values("stamp")[["LCLid", "tstp", ENERGY]].reset_index(drop=True)
    raise ValueError("No household has a complete, non-zero May 2013.")


def generate_fixtures():
    out_dir = Path("data/sample_test_files")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valid representative input: 30 real days
    valid = pick_month(pd.read_csv("data/raw/london_smart_meters_2013.csv"))
    valid.to_csv(out_dir / "representative_valid_household_30d.csv", index=False)

    # 2. Same days with injected faults (after the 7-day warm-up)
    stamps = pd.to_datetime(valid["tstp"])
    faulty = valid.copy()
    faulty.loc[(stamps.dt.day == 19) & (stamps.dt.hour == 18), ENERGY] = 3.0  # spike
    overnight = stamps.dt.day.isin([22, 23]) & stamps.dt.hour.isin([1, 2, 3, 4])
    faulty.loc[overnight, ENERGY] = 1.65  # high overnight usage
    faulty.to_csv(out_dir / "representative_anomalous_household.csv", index=False)

    rng = np.random.default_rng(42)
    dates_30d = pd.date_range("2013-05-01", periods=30 * 48, freq="30min")
    dates_5d = pd.date_range("2013-06-01", periods=5 * 48, freq="30min")

    # 3. Boundary: too short (< 14 days)
    pd.DataFrame({
        "timestamp": dates_5d.strftime("%Y-%m-%d %H:%M:%S"),
        "kwh": rng.uniform(0.1, 0.4, len(dates_5d)).round(3),
    }).to_csv(out_dir / "boundary_invalid_too_short_5d.csv", index=False)

    # 4. Boundary: no energy column
    pd.DataFrame({
        "timestamp": dates_30d.strftime("%Y-%m-%d %H:%M:%S"),
        "temperature": rng.uniform(10, 20, len(dates_30d)).round(1),
    }).to_csv(out_dir / "boundary_invalid_missing_columns.csv", index=False)

    # 5. Boundary: empty file
    pd.DataFrame(columns=["timestamp", "kwh"]).to_csv(out_dir / "boundary_invalid_empty.csv", index=False)

    print(f"Generated 5 test files in {out_dir} (household {valid['LCLid'].iat[0]})")


if __name__ == "__main__":
    generate_fixtures()
