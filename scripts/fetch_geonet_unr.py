#!/usr/bin/env python3
"""
Fetch and preprocess real daily GEONET GNSS time series (2013-2020) for Shikoku
from the UNR Nevada Geodetic Laboratory (Blewitt et al., 2018, Eos; IGS20 tenv3).

Preprocessing follows standard geodetic trajectory modeling (Bevis & Brown, 2014):
  - Linear trend + annual & semi-annual sinusoids
  - Heaviside steps at all UNR-cataloged equipment/earthquake step dates (steps.txt)
  - Gross outlier masking (sigma > 10 mm or > 5 * MAD from 31-day rolling median)
  - Outputs daily E, N, U residuals (in mm) aligned to 2013-01-01 .. 2020-12-31.
"""

import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNR_DIR = os.path.join(ROOT, "data", "unr")
TENV3_DIR = os.path.join(UNR_DIR, "tenv3")
os.makedirs(TENV3_DIR, exist_ok=True)

START_DATE = "2013-01-01"
END_DATE = "2020-12-31"
N_STATIONS = 20

# Shikoku deep ETS bounding box (matching Yabe et al., 2023 Shikoku subset)
LON_MIN, LON_MAX = 132.45, 134.55
LAT_MIN, LAT_MAX = 32.95, 34.25


def select_shikoku_stations(n_stations=N_STATIONS):
    dh_path = os.path.join(UNR_DIR, "DataHoldings.txt")
    dh = pd.read_csv(
        dh_path,
        sep=r"\s+",
        engine="python",
        usecols=[0, 1, 2, 7, 8, 10],
        names=["sta", "lat", "lon", "dtbeg", "dtend", "numsol"],
        skiprows=1,
    )
    sh = dh[
        (dh["lon"] >= LON_MIN)
        & (dh["lon"] <= LON_MAX)
        & (dh["lat"] >= LAT_MIN)
        & (dh["lat"] <= LAT_MAX)
        & (dh["dtbeg"] <= START_DATE)
        & (dh["dtend"] >= END_DATE)
        & (dh["numsol"] >= 9000)
    ].copy().reset_index(drop=True)

    # Greedy farthest-point sampling for uniform spatial coverage across Shikoku
    coords = sh[["lon", "lat"]].values
    # Scale lon by cos(mean_lat) for approximate isotropic distance
    scale = np.array([np.cos(np.deg2rad(coords[:, 1].mean())), 1.0])
    xy = coords * scale

    selected = [int(sh["numsol"].idxmax())]
    while len(selected) < min(n_stations, len(sh)):
        dists = np.min(
            np.linalg.norm(xy[:, None, :] - xy[selected][None, :, :], axis=-1), axis=1
        )
        dists[selected] = -1.0
        selected.append(int(np.argmax(dists)))

    sel_df = sh.iloc[selected].sort_values("sta").reset_index(drop=True)
    return sel_df


def download_tenv3(sta):
    out_path = os.path.join(TENV3_DIR, f"{sta}.tenv3")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        return sta, out_path, "cached"
    url = f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{sta}.tenv3"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    with open(out_path, "wb") as f:
        f.write(data)
    return sta, out_path, "downloaded"


def load_steps():
    steps_path = os.path.join(UNR_DIR, "steps.txt")
    step_map = {}
    with open(steps_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            sta, dstr = parts[0], parts[1]
            try:
                dt = pd.to_datetime(dstr, format="%y%b%d")
            except Exception:
                continue
            step_map.setdefault(sta, []).append(dt)
    return step_map


def preprocess_station(sta, tenv3_path, date_index, step_dates):
    df = pd.read_csv(tenv3_path, sep=r"\s+")
    df["date"] = pd.to_datetime(df["YYMMMDD"], format="%y%b%d")
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()
    df = df.drop_duplicates(subset=["date"]).set_index("date").reindex(date_index)

    # Extract E, N, U in mm (tenv3 splits integer + fractional meters)
    e_mm = (df["_e0(m)"] + df["__east(m)"]) * 1000.0
    n_mm = (df["____n0(m)"] + df["_north(m)"]) * 1000.0
    u_mm = (df["u0(m)"] + df["____up(m)"]) * 1000.0
    sig_e = df["sig_e(m)"] * 1000.0
    sig_n = df["sig_n(m)"] * 1000.0
    sig_u = df["sig_u(m)"] * 1000.0

    raw = np.column_stack([e_mm.values, n_mm.values, u_mm.values])
    sigs = np.column_stack([sig_e.values, sig_n.values, sig_u.values])

    valid = np.all(np.isfinite(raw), axis=1) & (sigs[:, 0] < 10.0) & (sigs[:, 1] < 10.0) & (sigs[:, 2] < 25.0)
    t_yr = (date_index - date_index[0]).days.values / 365.25

    # Step dates strictly inside the window (at least 15 days from boundaries)
    in_steps = sorted(
        set(
            d for d in step_dates
            if (d >= date_index[15]) and (d <= date_index[-15])
        )
    )

    # Design matrix: intercept, linear trend, annual, semi-annual, steps
    cols = [
        np.ones_like(t_yr),
        t_yr,
        np.sin(2.0 * np.pi * t_yr),
        np.cos(2.0 * np.pi * t_yr),
        np.sin(4.0 * np.pi * t_yr),
        np.cos(4.0 * np.pi * t_yr),
    ]
    for sd in in_steps:
        cols.append((date_index >= sd).astype(float))
    X = np.column_stack(cols)

    resid = np.full_like(raw, np.nan)
    for c in range(3):
        y = raw[:, c].copy()
        m = valid.copy()
        # First pass OLS
        coef, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        r = y - X @ coef
        # Rolling 31-day MAD outlier mask
        r_s = pd.Series(r)
        med = r_s.rolling(31, center=True, min_periods=7).median().values
        dev = np.abs(r - med)
        mad = np.nanmedian(dev[m]) * 1.4826
        if mad > 0:
            m = m & (dev < max(5.0 * mad, 15.0 if c < 2 else 30.0))
        # Second pass OLS on cleaned observations
        coef, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        r_clean = y - X @ coef
        r_clean[~m] = np.nan
        # Linear interpolation for isolated missing days
        resid[:, c] = pd.Series(r_clean).interpolate(limit_direction="both").values
        valid = valid & m

    return resid, valid, len(in_steps)


def main():
    sel_df = select_shikoku_stations(N_STATIONS)
    print(f"Selected {len(sel_df)} Shikoku GEONET stations:")
    print(sel_df[["sta", "lat", "lon", "numsol"]].to_string(index=False))

    # Parallel download
    paths = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_tenv3, sta): sta for sta in sel_df["sta"]}
        for fut in as_completed(futs):
            sta, path, status = fut.result()
            paths[sta] = path
            print(f"  [{status}] {sta}")

    step_map = load_steps()
    date_index = pd.date_range(START_DATE, END_DATE, freq="D")
    T = len(date_index)
    N = len(sel_df)

    enu_mm = np.zeros((T, N, 3), dtype=np.float32)
    valid_mask = np.zeros((T, N), dtype=bool)
    rms_rows = []

    for i, row in sel_df.iterrows():
        sta = row["sta"]
        resid, valid, n_steps = preprocess_station(
            sta, paths[sta], date_index, step_map.get(sta, [])
        )
        enu_mm[:, i, :] = resid
        valid_mask[:, i] = valid
        rms = np.std(resid[valid], axis=0)
        rms_rows.append(
            {
                "sta": sta,
                "lat": row["lat"],
                "lon": row["lon"],
                "completeness": valid.mean(),
                "n_steps": n_steps,
                "rms_e_mm": rms[0],
                "rms_n_mm": rms[1],
                "rms_u_mm": rms[2],
            }
        )

    rms_df = pd.DataFrame(rms_rows)
    print("\nPreprocessed Shikoku GEONET residual summary (2013-2020):")
    print(rms_df.round(2).to_string(index=False))
    print(
        f"\nMedian RMS (mm): E={rms_df['rms_e_mm'].median():.2f}, "
        f"N={rms_df['rms_n_mm'].median():.2f}, U={rms_df['rms_u_mm'].median():.2f}"
    )

    rms_df.to_csv(os.path.join(UNR_DIR, "shikoku_stations.csv"), index=False)
    np.savez_compressed(
        os.path.join(UNR_DIR, "shikoku_geonet_2013_2020.npz"),
        dates=date_index.strftime("%Y-%m-%d").values,
        stations=sel_df["sta"].values,
        lats=sel_df["lat"].values.astype(np.float64),
        lons=sel_df["lon"].values.astype(np.float64),
        enu_mm=enu_mm,
        valid_mask=valid_mask,
    )
    print("Saved data/unr/shikoku_geonet_2013_2020.npz successfully.")


if __name__ == "__main__":
    main()
