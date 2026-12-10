"""One 4 s exposure versus eight 0.5 s frames for gray and aluminum plates over 100 rotation states (Fig. S10)."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.constants import astronomical_unit
from scipy.optimize import brentq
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
FIGURE_REFERENCE = ((278.788, 1615.99), (176.824, 1742.37), (1465.105, 1050.54))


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


def figure(state, curves, path, snr):
    """Draw three single 4 s reads at the same expected SNR under the faint sky."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure32 as F

    rate = float(sum(sky.background(sky.sightlines()["weak"], BAND).values()))
    t, alum = curves["alum"]
    dt = TOTAL / len(t)
    fractions = [largest_fraction(row, dt, 0.5) for row in alum]
    order = sorted(range(len(fractions)), key=lambda i: (fractions[i], i))
    with np.load(F.CASE, allow_pickle=False) as paper:
        height, width = paper["target_e"].shape
        offsets = paper["crop_x"]
    crop = np.s_[:, int(offsets[0]) : int(offsets[0]) + width]
    sens, dark_rate, bias, mdark, mflat = F.detector_and_masters((height, int(offsets[-1]) + width))

    cases = []
    for material, i in (("grey", 0), ("alum", order[49]), ("alum", order[89])):
        t, flux = curves[material]
        d10 = float(own_ranges(state, t, flux[i : i + 1], rate)[0])
        expected = lambda d: coadd.statistics(templates(state, t, flux[i], 1, d), rate, TOTAL)
        distance = brentq(lambda d: expected(d)["snr_sum_fixed"] - snr, 0.2 * d10, 1.2 * d10, xtol=1e-6)
        target = templates(state, t, flux[i], 1, distance).reshape(height, width)
        mean = sens[crop] * (target + rate * F.EXPOSURE_S) + dark_rate[crop] * F.EXPOSURE_S
        raw = F.read_detector(np.random.default_rng(88331), mean, bias[crop])
        read = (raw * F.GAIN_E_PER_DN - mdark[crop]) / (mflat[crop] / F.FLAT_E) - rate * F.EXPOSURE_S
        cases.append((material, i, distance, target, read))
        fraction = "" if material == "grey" else f", largest 0.5 s fraction {fractions[i]:.2f}"
        print(f"  {NAMES[material]}, state {i}: SNR {snr:g} at {distance:.2f} km, {target.sum():.1f} e-{fraction}")
    if snr == 15:
        np.testing.assert_allclose([(c[2], c[3].sum()) for c in cases], FIGURE_REFERENCE, rtol=1e-5)

    mm = 1 / 25.4
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "DejaVu Sans"})
    speed = OMEGA / (206265 * 2.8e-6 / state.focal_m)
    rows = slice(height // 2 - 10, height // 2 + 11)
    strip = 0.89 * 175 * 21 / width
    tall = 19 + len(cases) * (2 * strip + 1.4 * strip + 9)
    fig = plt.figure(figsize=(175 * mm, tall * mm))
    outer = fig.add_gridspec(len(cases), 1, hspace=0.28)
    sigma = float(np.std(cases[0][4][:6]))
    peak = max(c[3].max() for c in cases)
    limits = ((-0.5, np.arcsinh(peak / 2)), (np.arcsinh(-sigma), np.arcsinh(max(3 * sigma, peak + 2 * sigma) / 2)))
    for k, (material, i, distance, target, read) in enumerate(cases):
        grid = outer[k].subgridspec(3, 1, height_ratios=[1, 1, 1.5], hspace=0.1)
        for j, (pixels, label) in enumerate(((target, "Expected"), (read, "Read"))):
            ax = fig.add_subplot(grid[j])
            ax.imshow(np.arcsinh(pixels[rows] / 2), cmap="gray", vmin=limits[j][0], vmax=limits[j][1], aspect="auto", interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
            if j == 0:
                title = f"({'ABC'[k]}) {NAMES[material]} at {round(distance):,} km, expected SNR {snr:g}"
                ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=2)
        ax = fig.add_subplot(grid[2])
        ax.plot(np.arange(width), target.sum(axis=0), color="#1f4e79", lw=1.0)
        for b in range(1, READS):
            ax.axvline(32.25 + b * TOTAL / READS * speed, color="0.6", lw=0.5, ls=":")
        ax.set_xlim(0, width - 1)
        ax.set_ylim(0, None)
        ax.set_ylabel("e⁻/col.", fontsize=9)
        ax.tick_params(length=2)
        if k == len(cases) - 1:
            ax.set_xlabel("Column (native pixels)")
        else:
            ax.set_xticklabels([])
    fig.subplots_adjust(left=0.1, right=0.99, top=1 - 6 / tall, bottom=13 / tall)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run(output=None, figure_path=None, snr=15.0):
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
    if figure_path:
        figure(state, curves, figure_path, snr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write the per-state table as CSV")
    parser.add_argument("--figure", dest="figure_path", help="draw Fig. S10 as PNG")
    parser.add_argument("--snr", type=float, default=15.0, help="expected single-exposure SNR of the figure panels")
    run(**vars(parser.parse_args()))
