"""Summarise the simulated FY-1C magnitude deficits supplied beside this script."""
from pathlib import Path

import numpy as np


def main():
    path = Path(__file__).with_name("fy1c_exposures.csv")
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    quantiles = np.quantile(rows["delta_mag"], [0.05, 0.50, 0.95])
    print(f"{len(rows)} exposures from {len(np.unique(rows['object_index']))} virtual fragments")
    for percentile, value in zip((5, 50, 95), quantiles):
        print(f"P{percentile:02d} {value:+.6f} mag")
    faint = int(np.sum(rows["delta_mag"] >= 2.5))
    print(f"{faint} of {len(rows)} deficits are at least 2.5 mag ({100 * faint / len(rows):.1f}%)")


if __name__ == "__main__":
    main()
