# Joint Seismic–Geodetic Detection of Weak Slow Slip Events

A multistation machine-learning framework that integrates seismic (tremor/LFE/VLFE activity) and geodetic (GNSS / seafloor pressure) observations to quantify and improve the detection of weak slow slip events (SSEs) along subduction plate boundaries.

---

## Project Overview

This project investigates whether jointly analyzing multistation seismic and geodetic time series lowers the minimum detectable SSE moment at a fixed false-alarm rate (FAR) relative to geodetic-only and conventional seismic-informed baselines.

Key design principles:
- **Zero circularity:** Ground-truth labels (`y = 1` vs. `y = 0`) are defined **solely** by synthetic geodetic slip added to time-aligned real background seismic–geodetic windows; seismic activity never defines the label.
- **Explicit coupling control:** Tremor–slip coupling probability (`p ∈ [0, 1]`, including silent SSEs at `p = 0`) and decoy tremor-only bursts (`q`) are varied explicitly, alongside strong-to-weak coupling mismatch tests.
- **Identical fixed-FAR benchmarking:** Neural models (`GeodeticOnlyNet`, `JointSeismicGeodeticNet`) and classical baselines (Geodetic Matched Filter, Tremor-Timed Stacking) are calibrated on the exact same held-out real-noise negative windows.

---

## Repository Structure

```text
├── src/
│   ├── forward/
│   │   └── okada.py                # Vectorized Okada (1985) elastic dislocation forward model
│   ├── synthetic/
│   │   └── dataset.py              # Chronological split, masking, phase randomization & coupled SSE/tremor generator
│   ├── baselines/
│   │   └── classical.py            # Geodetic Matched Filter (Rousset et al., 2017) & Tremor-Timed Stacking (Frank et al., 2015)
│   └── models/
│       └── networks.py             # GeodeticOnlyNet & JointSeismicGeodeticNet (GroupNorm, dense daily + window supervision)
├── scripts/
│   ├── fetch_geonet_unr.py         # Download 2005–2020 UNR IGS20 daily GNSS time series (Shikoku GEONET)
│   ├── fetch_tremor_catalog.py     # Fetch Yano et al. (2024, 2026) deep tremor catalog
│   ├── fetch_geonet_stations.py    # Fetch GSI GEONET station metadata
│   ├── fetch_nied_land_stations.py # Fetch NIED Hi-net station metadata
│   ├── fetch_shallow_catalogs.py   # Fetch shallow tremor & VLFE catalogs
│   ├── preprocess_geonet_2005_2020.py  # Detrending, seasonal/step removal, outlier masking
│   ├── run_phase0_toy.py               # End-to-end Phase 0 training, fixed-FAR calibration, and evaluation
│   ├── plot_network_context.py         # Full Nankai Trough observation network & slow-earthquake map
│   └── plot_proposal_combined_figure.py # Combined 3-panel Figure 1 (study area, synthetic limits, real ETS check)
├── figures/
│   └── jsps_proposal_combined_fig1.{png,pdf}  # Combined 3-panel Figure 1 (11 pt, transparent background)
└── results/
    └── phase0_toy_results.json         # Saved Phase 0 training histories, detection limits, and real ETS check
```

*(Raw and preprocessed datasets are stored locally under `data/` and excluded from version control.)*

---

## Phase 0 Proof-of-Concept (Shikoku Deep ETS, 2005–2020)

### Experimental Setup
- **Data:** 16 years (2005–2020) of horizontal (E, N) daily GNSS positions at 20 Shikoku GEONET stations (UNR IGS20; ~1.7 mm daily RMS) paired with distance-weighted station-level deep tremor rates (Yano & Ide, 2024; Yano et al., 2026).
- **Strict chronological split:** Train `2005–2016` (12 yr; on-the-fly generation with 70% coherent phase randomization on background noise, no sign-flip augmentation) | Validation `2017–2018` (2 yr, untouched real noise) | Test `2019–2020` (2 yr, untouched real noise + 15 real cataloged ETS events).
- **Window & FAR calibration:** 60-day windows; thresholds calibrated independently on the same 1,000 held-out 2019–2020 negative windows (`q = 0.25` decoys) at **FAR = 5% per 60-day window** (~0.30 false alarms/yr for non-overlapping windows).
- **Real ETS check:** 15 rain-free 2019–2020 Shikoku ETS events (*M*<sub>w</sub> 5.7–6.0; Yabe et al., 2023), each scored in a 60-day window centered on the catalogued event midpoint (±30 days) at the same FAR = 5% thresholds.

### Summary of Results (95% Bootstrap CIs, *n* = 200/bin, 5,000 resamples)

#### 1. Equal Test-Period FAR = 5% (Apples-to-Apples Sensitivity Comparison)

| Method | Decoy FAR | *M*<sub>w,50</sub> (*p* = 0) | *M*<sub>w,50</sub> (*p* = 0.50) | *M*<sub>w,50</sub> (*p* = 1.0) | Real 2019–20 ETS (*N* = 15) |
| --- | ---: | --- | --- | --- | ---: |
| Matched Filter (Rousset et al., 2017) | 3.8% | 5.95 [5.92, 5.99] | 6.01 [5.97, 6.03] | 5.93 [5.90, 5.96] | 9/15 (60.0%) |
| Tremor Stacking (Frank et al., 2015) | 1.7% | 6.39 [6.32, 6.40] | 6.19 [6.16, 6.23] | 6.15 [6.13, 6.18] | 6/15 (40.0%) |
| Geodetic-only ML | 3.8% | 6.06 [6.04, 6.08] | 6.07 [6.06, 6.09] | 6.08 [6.06, 6.09] | 6/15 (40.0%) |
| **Joint ML (mixed)** | **5.5%** | **6.04 [6.02, 6.06]** | **6.05 [6.03, 6.07]** | **6.03 [6.01, 6.06]** | **10/15 (66.7%)** |
| Joint ML (strong-only mismatch) | 14.5% | > 6.4 (fails) | 6.03 [5.97, 6.15] | 5.87 [5.84, 5.90] | 10/15 (66.7%) |

#### 2. Strict Validation Calibration (Calibrated at 5% on 2017–2018 → Evaluated on 2019–2020)

| Method | Achieved 2019–20 FAR | Achieved Decoy FAR | *M*<sub>w,50</sub> (*p* = 0) | *M*<sub>w,50</sub> (*p* = 1.0) | Real 2019–20 ETS (*N* = 15) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched Filter | 3.8% | 3.0% | 5.98 | 5.96 | 8/15 (53.3%) |
| Tremor Stacking | 29.1% | 23.8% | 6.02 | 5.94 | 8/15 (53.3%) |
| Geodetic-only ML | 11.6% | 13.6% | 5.87 | 5.89 | 11/15 (73.3%) |
| **Joint ML (mixed)** | **11.9%** | **14.0%** | **5.89** | **5.88** | **11/15 (73.3%)** |
| Joint ML (strong-only mismatch) | 6.2% | 17.4% | > 6.4 (fails) | 5.86 | 10/15 (66.7%) |

*Note on threshold drift:* Calibrating strictly on a single 2-year validation period (2017–2018, ~12 non-overlapping 60-day blocks, also used for early stopping) yields drifted test-period FARs in 2019–2020 due to non-stationary background GNSS noise and finite-sample variance. Consequently, we report both the strict validation-calibrated test FARs above and the equal-FAR = 5% sensitivity comparison, and motivate Aim 2's target-period null-test FAR calibration (station permutation, block bootstrap, time-shifted seismic series).

---

## Reproducing the Phase 0 Experiment

```bash
# 1. Download Shikoku GNSS (UNR) and deep tremor catalog
python scripts/fetch_geonet_unr.py
python scripts/fetch_tremor_catalog.py

# 2. Preprocess 2005–2020 daily GNSS time series
python scripts/preprocess_geonet_2005_2020.py

# 3. Train models, calibrate fixed-FAR thresholds, and run evaluation
python scripts/run_phase0_toy.py

# 4. Generate combined 3-panel Figure 1 (PNG + PDF, 11 pt, transparent background)
python scripts/plot_proposal_combined_figure.py
```

---

## Data Sources & References
- **GNSS daily positions:** Nevada Geodetic Laboratory (UNR IGS20; Blewitt et al., 2018) for GSI GEONET stations.
- **Deep tremor catalog:** Yano & Ide (2024, *GRL*); Yano et al. (2026, *JGR Solid Earth*) ([Zenodo](https://zenodo.org/records/16995603)).
- **Deep short-term SSE catalog:** Yabe et al. (2023, *EPS*, Table S2, CC BY 4.0).
- **Offshore / onshore network metadata:** NIED (Hi-net, DONET, N-net) and GSI (GEONET).
