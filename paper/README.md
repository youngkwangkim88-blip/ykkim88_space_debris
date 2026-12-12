# Supplementary calculations and figure data

From the repository root, install the [pinned requirements](../requirements.txt) and run the commands below. [Model and observation examples](../README.md) · [Sources and attribution](../SOURCES.md) · [Supplementary Materials (Word)](SupplementaryMaterials.docx).

## Supplementary calculations

- `python paper/sources/read_noise_sensitivity.py` recalculates both skies, two responses and all ten shape–surface pairs at 0.5 and 4 s (Discussion, “Exposure and sky background” and “Limitations”). At 4 s and 11.96 e⁻ RMS, the gray-plate E12 medians are 183.27 and 180.42 km.
- `python paper/sources/check_native_variance.py` redraws detector noise 16,384 times for the native 4 s streak.
- `python paper/supplement/validation/S7/streak_noise_limits.py --output streak_noise.csv` compares analytical variances with Monte Carlo draws for moving sources; the directory name predates the current exhibit numbering.
- `python paper/supplement/fy1c/quantiles.py` reduces the supplied virtual-fragment magnitude differences (Fig. S8).
- `python factors.py` reads the speed and phase total effects of Table S5 from `sources/factor_speed_phase.csv`.

## Data behind the figures

The numbers shown in these figures can be checked against the files below. The figures themselves are not redrawn here.

| Figure | File | Content |
| --- | --- | --- |
| Fig. 4 | `supplement/paper_frames.csv` | Expected charge, calibrated SNR and threshold range of each simulated frame, by sky case and band. [Detector example](../figure32.py). |
| Fig. 6(A,B) | `supplement/controlled_10cm.csv` | Range quantiles in the controlled grid by shape, material, spin, band, sky and exposure. Fig. 6(A,B) uses the gray plate. |
| Fig. 8 | `sources/figure_inputs.npz` | Masked TESS residual observations in the second field (`tess_obs_in_mask`, `unit_ids`, `unit_abs_beta`). The [57 paired groups](../data/tess/tess_paired_units.csv) are tabulated separately. |
| Fig. S1 | `sources/figure_inputs.npz` | Response-weighted laboratory measurements by angle for each material and band (`<material>_<band>_angle`, `<material>_<band>_measured`; `spback` is the panel back) and the [diffuse/specular fit parameters](../data/optics/material_laws.csv). |
| Fig. S2 | `supplement/annual_sky_fields.npz` | Four diffuse E12 rates sampled on 129 × 129 local detector-plane positions in each of the two pointings, with each pointing's detector axes and field-center inputs. The center samples equal the field-center rates to single precision (a relative 10⁻⁷). |
| Fig. S4 | `supplement/catalogue_speed_review/leo_speeds_arcsec_s.csv` | The 9,396 image-plane speeds. Each in-field virtual-fragment exposure has equal weight. |
| Fig. S6 | `supplement/production_coadd_example.json` | Measured and expected fixed-weight statistics for the three readout schemes. |
| Photocenter timing | `supplement/validation/S3/photocentre_endpoint_example.csv` | Timing and endpoint statistics over the 128 initial states (Supplementary Materials, “Photocenter timing within an exposure”). The directory name predates the current exhibit numbering. |

Full campaign frames, orbital elements, full-sky atlases and the sky-provider modules are external. For Fig. S2, reevaluation at new sky locations requires the sky providers and their external data; the two pointing declarations are recorded in the sampling NPZ.
