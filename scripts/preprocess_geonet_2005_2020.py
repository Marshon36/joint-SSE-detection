#!/usr/bin/env python3
"""
Preprocess cached 20 Shikoku GEONET stations over 2005-01-01 .. 2020-12-31 (16 years, 5,844 days)
from UNR IGS20 tenv3 files for Phase 0 v2 training/validation/testing.

Trajectory model (Bevis & Brown, 2014):
  - Constant + linear + gentle quadratic trend (absorbs multi-year postseismic curvature
    without affecting 3-12 day SSE transients)
  - Annual & semi-annual sinusoids
  - Heaviside steps at all UNR steps.txt dates inside 2005-2020 (incl. 2011 Tohoku step)
  - 5-MAD rolling outlier masking
"""

import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fetch_geonet_unr import UNR_DIR, TENV3_DIR, load_steps

START_DATE = "2005-01-01"
END_DATE = "2020-12-31"


def preprocess_16yr(sta, tenv3_path, date_index, step_dates):
    df = pd.read_csv(tenv3_path, sep=r"\s+")
    df["date"] = pd.to_datetime(df["YYMMMDD"], format="%y%b%d")
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()
    df = df.drop_duplicates(subset=["date"]).set_index("date").reindex(date_index)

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
    t_c = t_yr - t_yr.mean()

    in_steps = sorted(set(d for d in step_dates if (d >= date_index[15]) and (d <= date_index[-15])))
    # Also ensure 2011-03-11 Tohoku-Oki step is included
    tohoku = pd.Timestamp("2011-03-11")
    if all(abs((d - tohoku).days) > 5 for d in in_steps):
        in_steps = sorted(in_steps + [tohoku])

    cols = [
        np.ones_like(t_yr),
        t_c,
        t_c**2,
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
        coef, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        r = y - X @ coef
        med = pd.Series(r).rolling(31, center=True, min_periods=7).median().values
        dev = np.abs(r - med)
        mad = np.nanmedian(dev[m]) * 1.4826
        if mad > 0:
            m = m & (dev < max(5.0 * mad, 15.0 if c < 2 else 30.0))
        coef, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        r_clean = y - X @ coef
        r_clean[~m] = np.nan
        resid[:, c] = pd.Series(r_clean).interpolate(limit_direction="both").values
        valid = valid & m

    return resid, valid


def main():
    sta_df = pd.read_csv(os.path.join(UNR_DIR, "shikoku_stations.csv"))
    step_map = load_steps()
    date_index = pd.date_range(START_DATE, END_DATE, freq="D")
    T, N = len(date_index), len(sta_df)

    enu_mm = np.zeros((T, N, 3), dtype=np.float32)
    valid_mask = np.zeros((T, N), dtype=bool)
    rms_e, rms_n = [], []

    for i, row in sta_df.iterrows():
        sta = row["sta"]
        path = os.path.join(TENV3_DIR, f"{sta}.tenv3")
        res, val = preprocess_16yr(sta, path, date_index, step_map.get(sta, []))
        enu_mm[:, i, :] = res
        valid_mask[:, i] = val
        rms_e.append(np.std(res[val, 0]))
        rms_n.append(np.std(res[val, 1]))

    print(f"Preprocessed {N} stations x {T} days (2005-2020)")
    print(f"Median completeness: {valid_mask.mean(axis=0).mean()*100:.1f}%")
    print(f"Median RMS (mm): E={np.median(rms_e):.2f}, N={np.median(rms_n):.2f}")

    out_path = os.path.join(UNR_DIR, "shikoku_geonet_2005_2020.npz")
    np.savez_compressed(
        out_path,
        dates=date_index.strftime("%Y-%m-%d").values,
        stations=sta_df["sta"].values,
        lats=sta_df["lat"].values.astype(np.float64),
        lons=sta_df["lon"].values.astype(np.float64),
        enu_mm=enu_mm,
        valid_mask=valid_mask,
    )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
