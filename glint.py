"""One 4 s exposure versus eight 0.5 s frames for gray and aluminum plates over 100 rotation states (Fig. S10)."""

import argparse
import csv

import numpy as np
from scipy.constants import astronomical_unit
from fragment import setup, PAPER_SPEED as OMEGA, NATIVE_PIXELS as NPIX
from fragment_math import attitudes, factor, render_fft, threshold
import coadd
import sky

BAND, TOTAL, READS, PERIOD = "E12", 4.0, 8, 10.0
SKIES = {"faint": "weak", "bright": "strong"}
NAMES = {"grey": "Gray plate", "alum": "Aluminum plate"}
REFERENCE = {
    "grey": {"half_second_states": 0, "faint": (4.190, 11.428, 6.476, 1.142, 0), "bright": (4.951, 13.336, 7.552, 1.333, 6)},
    "alum": {"half_second_states": 35, "faint": (4.235, 11.407, 7.828, 1.139, 20), "bright": (4.990, 13.271, 9.093, 1.326, 38)},
}


def lightcurves(state, material):
    """Target rate (e-/s at 100 km) for the 100 initial states under the August illumination."""
    light = sky.sightlines()["weak"]
    t, q = attitudes(state, "plate", PERIOD, refine=1)
    flux = factor(state, np.asarray(q), "plate", material, light["target_phase_far_sun_deg"])
    return t, np.asarray(flux, dtype=float) * (astronomical_unit / 1e3 / light["sun_distance_km"]) ** 2


def own_ranges(state, t, flux, rate):
    """Distance (km) at which each state's single 4 s exposure has an expected SNR of 10 (Eq. 5a)."""
    image = render_fft(state, flux, t, TOTAL, OMEGA)
    return threshold([np.sum(image**k, axis=1) for k in range(1, 5)], 100.0, TOTAL, rate, NPIX)[0]


def templates(state, t, flux, reads, distance):
    """Expected target charge per pixel in each of `reads` equal frames at `distance` km."""
    dt, exposure = TOTAL / len(t), TOTAL / reads
    lo, hi = np.arange(reads) * exposure, (np.arange(reads) + 1) * exposure
    weights = np.maximum(0.0, np.minimum(hi[:, None], t + dt / 2) - np.maximum(lo[:, None], t - dt / 2))
    padded = TOTAL + 1 / (OMEGA / (206265 * 2.8e-6 / state.focal_m))
    return render_fft(state, flux[None, :] * weights * len(t) / padded, t, padded, OMEGA) * (100.0 / distance) ** 2


def largest_fraction(rates, dt, width):
    """Largest share of the exposure's charge received within any contiguous interval of `width` s."""
    edges = np.arange(len(rates) + 1) * dt
    charge = np.concatenate([[0.0], np.cumsum(rates)])
    starts = np.concatenate([edges, edges - width])
    starts = np.clip(starts[(starts >= -1e-12) & (starts <= edges[-1] - width + 1e-12)], 0.0, edges[-1] - width)
    return np.max(np.interp(starts + width, edges, charge) - np.interp(starts, edges, charge)) / charge[-1]


def states(state, material, t, flux):
    """Per-state rows for both skies, each state at its own single-exposure SNR-10 range."""
    dt = TOTAL / len(t)
    rows = []
    for label, scene in SKIES.items():
        rate = float(sum(sky.background(sky.sightlines()[scene], BAND).values()))
        distances = own_ranges(state, t, flux, rate)
        for i, distance in enumerate(distances):
            single = coadd.statistics(templates(state, t, flux[i], 1, distance), rate, TOTAL)
            frames = templates(state, t, flux[i], READS, distance)
            short = coadd.statistics(frames, rate, TOTAL / READS)
            alone = [coadd.statistics(frames[k : k + 1], rate, TOTAL / READS)["snr_sum_fixed"] for k in range(READS)]
            rows.append(
                {
                    "material": material,
                    "sky": label,
                    "state": i,
                    "range_km": float(distance),
                    "largest_half_second_fraction": float(largest_fraction(flux[i], dt, 0.5)),
                    "snr_single": single["snr_sum_fixed"],
                    "snr_single_optimal": single["snr_sum_optimal"],
                    "snr_sum_of_frames": short["snr_sum_fixed"],
                    "snr_frames_weighted": short["snr_frames_optimal"],
                    "snr_best_frame": float(max(alone)),
                    "best_frame": int(np.argmax(alone)),
                }
            )
    return rows


def summarize(rows, material):
    half = sum(r["largest_half_second_fraction"] >= 0.5 for r in rows if r["sky"] == "faint")
    assert half == REFERENCE[material]["half_second_states"]
    print(f"{NAMES[material]}: at least half of the 4 s charge within 0.5 s in {half} of 100 states")
    for label in SKIES:
        sel = [r for r in rows if r["sky"] == label]
        np.testing.assert_allclose([r["snr_single"] for r in sel], 10.0, rtol=1e-6)
        gain = np.array([r["snr_frames_weighted"] / r["snr_single_optimal"] for r in sel])
        best = np.array([r["snr_best_frame"] for r in sel])
        values = (
            np.median([r["snr_sum_of_frames"] for r in sel]),
            np.median([r["snr_frames_weighted"] for r in sel]),
            np.median(best),
            np.median(gain),
            int(np.sum(best >= 10)),
        )
        np.testing.assert_allclose(values, REFERENCE[material][label], atol=6e-4)
        print(
            f"  {label:6} sky: median SNR {values[0]:.2f} summed, {values[1]:.2f} weighted separately, "
            f"{values[2]:.2f} best frame alone; gain {values[3]:.3f} ({gain.min():.3f}-{gain.max():.3f}); "
            f"best frame reaches SNR 10 in {values[4]} states"
        )


def run(output=None):
    state = setup(BAND)
    curves = {material: lightcurves(state, material) for material in NAMES}
    rows = []
    for material, (t, flux) in curves.items():
        part = states(state, material, t, flux)
        summarize(part, material)
        rows += part
    if output:
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write the per-state table as CSV")
    run(**vars(parser.parse_args()))
