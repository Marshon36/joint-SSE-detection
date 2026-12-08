"""
Semi-synthetic coupled seismic-geodetic dataset generator for Shikoku deep ETS (Phase 0 v2).

Upgrades over v1:
  - 16-year real Shikoku GEONET (2005-2020, UNR IGS20) + Yano deep tremor (2005-2020):
      Train (2005-2016, 12 yrs) / Val (2017-2018, 2 yrs) / Test (2019-2020, 2 yrs).
  - Spatially resolved station-level tremor (N_sta, 3, W) via 35-km Gaussian distance kernel,
    enabling station-and-day aligned seismic-geodetic fusion.
  - Dense day-level normalized slip-rate target (N, W) for multi-task auxiliary supervision.
  - Strictly preserves all Proposal Aim 1 / Comment C14 rules:
      * Label y defined SOLELY by synthetic geodetic SSE injection.
      * Decoy tremor bursts on negatives (q=0.25) placed randomly along the ETS belt.
      * Val & Test use 100% untouched real GEONET + real Yano tremor backgrounds.
"""

import os
import numpy as np
import pandas as pd
from src.forward.okada import fault_displacement_enu_mm, mw_to_moment

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIGMA_TREMOR_KM = 35.0


def _gaussian_station_weights(src_lons, src_lats, sta_lons, sta_lats, sigma_km=SIGMA_TREMOR_KM):
    """Compute Gaussian distance weights exp(-d^2 / (2*sigma^2)) of shape (M, N_sta)."""
    src_lons = np.atleast_1d(np.asarray(src_lons, dtype=np.float64))
    src_lats = np.atleast_1d(np.asarray(src_lats, dtype=np.float64))
    lat0 = float(np.mean(sta_lats))
    km_lat = 111.195
    km_lon = 111.195 * np.cos(np.deg2rad(lat0))
    dx = (src_lons[:, None] - sta_lons[None, :]) * km_lon
    dy = (src_lats[:, None] - sta_lats[None, :]) * km_lat
    d2 = dx**2 + dy**2
    return np.exp(-0.5 * d2 / (sigma_km**2)).astype(np.float32)


def load_shikoku_data(root=ROOT, use_16yr=True):
    """Load preprocessed Shikoku GEONET residuals, Yano tremor (spatial + 1D), and Yabe 2023 SSEs."""
    npz_name = "shikoku_geonet_2005_2020.npz" if use_16yr else "shikoku_geonet_2013_2020.npz"
    gnss_path = os.path.join(root, "data", "unr", npz_name)
    d = np.load(gnss_path, allow_pickle=True)
    dates = pd.to_datetime(d["dates"])
    stations = d["stations"]
    lats = d["lats"]
    lons = d["lons"]
    en_mm = d["enu_mm"][:, :, :2].astype(np.float32)
    T, N_sta = len(dates), len(lons)

    # Load full 2004-2023 Yano deep tremor catalog restricted to Shikoku + 2005-2020
    orig_path = os.path.join(root, "data", "yano_nankai_tremor_original.csv")
    if use_16yr and os.path.exists(orig_path):
        trem = pd.read_csv(
            orig_path, usecols=["year", "month", "day", "lat", "lon"], skipinitialspace=True
        ).rename(columns={"lat": "latitude", "lon": "longitude"})
    else:
        trem = pd.read_csv(os.path.join(root, "data", "tremor.csv"))

    trem_sh = trem[
        (trem["longitude"] >= 132.3)
        & (trem["longitude"] <= 134.6)
        & (trem["latitude"] >= 32.85)
        & (trem["latitude"] <= 34.35)
    ].copy()
    trem_dates = pd.to_datetime(trem_sh[["year", "month", "day"]])
    in_range = (trem_dates >= dates[0]) & (trem_dates <= dates[-1])
    trem_sh = trem_sh[in_range].reset_index(drop=True)
    trem_dates = trem_dates[in_range].reset_index(drop=True)

    # 1D basin-wide daily tremor counts
    day_idx = (trem_dates - dates[0]).dt.days.values
    daily_counts = np.bincount(day_idx, minlength=T).astype(np.float32)

    # Spatially weighted per-station daily tremor: (T, N_sta)
    w_ev = _gaussian_station_weights(
        trem_sh["longitude"].values, trem_sh["latitude"].values, lons, lats, sigma_km=SIGMA_TREMOR_KM
    )
    daily_tremor_sta = np.zeros((T, N_sta), dtype=np.float32)
    np.add.at(daily_tremor_sta, day_idx, w_ev)

    # Historical tremor zone: 0.1 deg grid cells with >= 20 tremor events
    lon_edges = np.arange(132.4, 134.6, 0.1)
    lat_edges = np.arange(32.9, 34.4, 0.1)
    H, _, _ = np.histogram2d(
        trem_sh["longitude"].values, trem_sh["latitude"].values, bins=[lon_edges, lat_edges]
    )
    tremor_zone_mask = H >= 20

    # Mask cataloged Yabe et al. (2023) SSEs (+/- 7 d) in 2013-2020
    yabe = pd.read_csv(os.path.join(root, "data", "yabe2023_sse.csv"))
    yabe_sh = yabe[(yabe["longitude"] >= 132.4) & (yabe["longitude"] <= 134.6)].copy()
    sse_day_mask = np.zeros(T, dtype=bool)
    for _, row in yabe_sh.iterrows():
        s = pd.to_datetime(row["start_date"]) - pd.Timedelta(days=7)
        e = pd.to_datetime(row["end_date"]) + pd.Timedelta(days=7)
        sse_day_mask |= (dates >= s) & (dates <= e)

    # For pre-2013 training years (before Yabe catalog), mask major Shikoku ETS tremor bursts
    # (5-day rolling tremor > 250 events, +/- 5 days) so major real ETS are excluded from noise pool
    if use_16yr:
        pre_2013 = dates < pd.Timestamp("2013-01-01")
        roll5 = pd.Series(daily_counts).rolling(5, center=True, min_periods=1).sum().values
        burst_days = np.where(pre_2013 & (roll5 > 250.0))[0]
        for b in burst_days:
            sse_day_mask[max(0, b - 5) : min(T, b + 6)] = True

    # Empirically calibrate tremor-per-1e17Nm from 2013-2016 Shikoku Yabe SSEs (rain_flag=0)
    yabe_cal = yabe_sh[
        (yabe_sh["rain_flag"] == 0)
        & (pd.to_datetime(yabe_sh["start_date"]) < pd.Timestamp("2017-01-01"))
    ]
    ratios = []
    for _, row in yabe_cal.iterrows():
        s = pd.to_datetime(row["start_date"])
        e = pd.to_datetime(row["end_date"])
        m = (dates >= s) & (dates <= e)
        n_trem = daily_counts[m].sum()
        m0_17 = mw_to_moment(row["mw"]) / 1e17
        if n_trem > 5 and m0_17 > 0:
            ratios.append(n_trem / m0_17)
    tremor_per_1e17Nm = float(np.median(ratios)) if ratios else 63.0

    return {
        "dates": dates,
        "stations": stations,
        "lats": lats,
        "lons": lons,
        "en_mm": en_mm,
        "daily_tremor": daily_counts,
        "daily_tremor_sta": daily_tremor_sta,
        "sse_day_mask": sse_day_mask,
        "tremor_zone_mask": tremor_zone_mask,
        "lon_edges": lon_edges,
        "lat_edges": lat_edges,
        "tremor_per_1e17Nm": tremor_per_1e17Nm,
        "yabe_sh": yabe_sh,
    }


def _patch_tremor_overlap(lon, lat, length_km, width_km, lon_edges, lat_edges, zone_mask):
    dlon = 0.5 * length_km / (111.195 * np.cos(np.deg2rad(lat)))
    dlat = 0.5 * width_km / 111.195
    glon = np.linspace(lon - dlon, lon + dlon, 5)
    glat = np.linspace(lat - dlat, lat + dlat, 5)
    xx, yy = np.meshgrid(glon, glat)
    ix = np.searchsorted(lon_edges, xx.ravel()) - 1
    iy = np.searchsorted(lat_edges, yy.ravel()) - 1
    in_bounds = (ix >= 0) & (ix < zone_mask.shape[0]) & (iy >= 0) & (iy < zone_mask.shape[1])
    hits = np.zeros_like(in_bounds, dtype=bool)
    hits[in_bounds] = zone_mask[ix[in_bounds], iy[in_bounds]]
    return float(hits.mean())


def _coherent_phase_randomize(en_window, rng):
    """Multivariate phase randomization (Prichard & Theiler, 1994) preserving 1/f spectra & spatial CME."""
    W = en_window.shape[0]
    fft = np.fft.rfft(en_window, axis=0)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(fft.shape[0], 1, 1))
    phases[0] = 0.0
    if W % 2 == 0:
        phases[-1] = 0.0
    return np.fft.irfft(fft * np.exp(1j * phases), n=W, axis=0).astype(np.float32)


def _build_3ch_tremor(arr):
    """Given (..., W) raw counts, return (..., 3, W) [log1p, 3d avg, 7d avg]."""
    log_tr = np.log1p(np.maximum(arr, 0.0))
    k3 = np.ones(3, dtype=np.float32) / 3.0
    k7 = np.ones(7, dtype=np.float32) / 7.0
    tr_3 = np.apply_along_axis(lambda x: np.convolve(x, k3, mode="same"), -1, log_tr)
    tr_7 = np.apply_along_axis(lambda x: np.convolve(x, k7, mode="same"), -1, log_tr)
    return np.stack([log_tr, tr_3, tr_7], axis=-2).astype(np.float32)


class ShikokuSemiSyntheticGenerator:
    """
    Generator for 60-day multi-station GNSS + spatially resolved tremor windows on real Shikoku backgrounds.
    """

    def __init__(self, data_dict, window_days=60, mu_gpa=40.0):
        self.data = data_dict
        self.W = window_days
        self.mu_pa = mu_gpa * 1e9
        self.dates = data_dict["dates"]
        self.en_mm = data_dict["en_mm"]  # (T, N, 2)
        self.daily_tremor = data_dict["daily_tremor"]  # (T,)
        self.daily_tremor_sta = data_dict["daily_tremor_sta"]  # (T, N)
        self.lons = data_dict["lons"]
        self.lats = data_dict["lats"]
        self.N_sta = len(self.lons)
        self.tremor_per_1e17Nm = data_dict["tremor_per_1e17Nm"]

        # Chronological splits (100% leak-free)
        if self.dates[0] <= pd.Timestamp("2006-01-01"):
            splits = {
                "train": ("2005-01-01", "2016-12-31"),
                "val": ("2017-01-01", "2018-12-31"),
                "test": ("2019-01-01", "2020-12-31"),
            }
        else:
            splits = {
                "train": ("2013-01-01", "2017-12-31"),
                "val": ("2018-01-01", "2018-12-31"),
                "test": ("2019-01-01", "2020-12-31"),
            }

        self.split_starts = {}
        sse_mask = data_dict["sse_day_mask"]
        for name, (d0, d1) in splits.items():
            in_split = (self.dates >= pd.Timestamp(d0)) & (self.dates <= pd.Timestamp(d1))
            starts = [
                i for i in range(len(self.dates) - self.W)
                if in_split[i] and in_split[i + self.W - 1]
                and not np.any(sse_mask[i + 10 : i + self.W - 10])
            ]
            if len(starts) < 50:
                starts = [
                    i for i in range(len(self.dates) - self.W)
                    if in_split[i] and in_split[i + self.W - 1]
                    and sse_mask[i + 10 : i + self.W - 10].sum() <= 5
                ]
            self.split_starts[name] = np.array(starts, dtype=np.int64)

        self.sta_coords_norm = np.column_stack([
            (self.lons - self.lons.mean()) / (self.lons.std() + 1e-6),
            (self.lats - self.lats.mean()) / (self.lats.std() + 1e-6),
        ]).astype(np.float32)

        # Precompute a 1,500-patch bank of unit-Mw5.9 Okada displacements along the Shikoku ETS belt
        # so on-the-fly per-epoch generation takes <0.5s per epoch (zero sample repetition!).
        self._build_okada_bank(n_bank=1500, seed=777)

    def _build_okada_bank(self, n_bank=1500, seed=777):
        rng = np.random.default_rng(seed)
        m0_ref = mw_to_moment(5.9)
        self.bank_disp = np.zeros((n_bank, self.N_sta, 2), dtype=np.float32)
        self.bank_overlap = np.zeros(n_bank, dtype=np.float32)
        self.bank_wsta = np.zeros((n_bank, self.N_sta), dtype=np.float32)
        for i in range(n_bank):
            lon, lat = self._sample_ets_location(rng)
            depth_km = rng.uniform(28.0, 32.0)
            strike_deg = rng.uniform(215.0, 242.0)
            dip_deg = rng.uniform(9.0, 12.5)
            rake_deg = rng.uniform(92.0, 118.0)
            L_km = float(50.0 * rng.uniform(0.82, 1.18))
            W_km = float(30.0 * rng.uniform(0.82, 1.18))
            area_m2 = (L_km * 1e3) * (W_km * 1e3)
            slip_mm = (m0_ref / (self.mu_pa * area_m2)) * 1e3
            disp = fault_displacement_enu_mm(
                self.lons, self.lats, lon, lat, depth_km, L_km, W_km,
                strike_deg, dip_deg, rake_deg, slip_mm, nu=0.25
            )[:, :2]
            self.bank_disp[i] = disp.astype(np.float32)
            self.bank_overlap[i] = _patch_tremor_overlap(
                lon, lat, L_km, W_km,
                self.data["lon_edges"], self.data["lat_edges"], self.data["tremor_zone_mask"]
            )
            self.bank_wsta[i] = _gaussian_station_weights(lon, lat, self.lons, self.lats)[0]
        self._m0_ref = m0_ref

    def _sample_ets_location(self, rng):
        lon = float(rng.uniform(132.50, 133.90))
        lat_belt = 0.345 * lon - 12.327
        lat = float(np.clip(lat_belt + rng.uniform(-0.15, 0.15), 33.15, 34.05))
        return lon, lat

    def _sample_fault_and_displacement(self, rng, mw):
        lon, lat = self._sample_ets_location(rng)
        depth_km = rng.uniform(28.0, 32.0)
        strike_deg = rng.uniform(215.0, 242.0)
        dip_deg = rng.uniform(9.0, 12.5)
        rake_deg = rng.uniform(92.0, 118.0)

        m0 = mw_to_moment(mw)
        m0_ref = mw_to_moment(5.9)
        scale_lin = (m0 / m0_ref) ** (1.0 / 3.0)
        length_km = float(np.clip(50.0 * scale_lin * rng.uniform(0.85, 1.15), 12.0, 90.0))
        width_km = float(np.clip(30.0 * scale_lin * rng.uniform(0.85, 1.15), 10.0, 50.0))
        area_m2 = (length_km * 1e3) * (width_km * 1e3)
        slip_mm = (m0 / (self.mu_pa * area_m2)) * 1e3

        disp_enu = fault_displacement_enu_mm(
            self.lons, self.lats,
            lon, lat, depth_km, length_km, width_km,
            strike_deg, dip_deg, rake_deg, slip_mm, nu=0.25
        )
        overlap = _patch_tremor_overlap(
            lon, lat, length_km, width_km,
            self.data["lon_edges"], self.data["lat_edges"], self.data["tremor_zone_mask"]
        )
        return disp_enu[:, :2], m0, overlap, lon, lat

    def _sigmoid_profile(self, t, t0, duration_days):
        k = 4.3944 / max(duration_days, 1.0)
        z = np.clip(k * (t - t0), -30.0, 30.0)
        s = 1.0 / (1.0 + np.exp(-z))
        s = (s - s[0]) / (s[-1] - s[0] + 1e-12)
        ds = np.maximum(np.diff(s, prepend=s[0]), 0.0)
        ds = ds / (ds.sum() + 1e-12)
        return s.astype(np.float32), ds.astype(np.float32)

    def generate_dataset(
        self,
        split: str,
        n_samples: int,
        mw_range=(5.2, 6.4),
        fixed_mw=None,
        p_coupling=0.5,
        q_decoy=0.25,
        c_scale_mult=1.0,
        pos_fraction=0.5,
        phase_rand_prob=0.0,
        seed=42,
    ):
        """
        Returns:
          gnss:           (N, N_sta, 2, W) float32 in mm
          tremor_spatial: (N, N_sta, 3, W) float32 per-station local tremor features
          tremor_1d:      (N, 3, W) float32 basin-wide tremor features (for Tremor Stacking)
          y:              (N,) float32 in {0, 1}
          day_target:     (N, W) float32 in [0, 1] normalized slip-rate bell curve (0 on negatives)
          meta:           dict
        """
        rng = np.random.default_rng(seed)
        starts = self.split_starts[split]
        t_grid = np.arange(self.W, dtype=np.float64)

        gnss_out = np.zeros((n_samples, self.N_sta, 2, self.W), dtype=np.float32)
        trem_1d_raw = np.zeros((n_samples, self.W), dtype=np.float32)
        trem_sta_raw = np.zeros((n_samples, self.N_sta, self.W), dtype=np.float32)
        y_out = np.zeros(n_samples, dtype=np.float32)
        day_target = np.zeros((n_samples, self.W), dtype=np.float32)

        meta_mw = np.zeros(n_samples, dtype=np.float32)
        meta_coupled = np.zeros(n_samples, dtype=bool)
        meta_decoy = np.zeros(n_samples, dtype=bool)

        for idx in range(n_samples):
            st = int(rng.choice(starts))
            bg_en = self.en_mm[st : st + self.W].copy()  # (W, N_sta, 2)
            bg_tr1d = self.daily_tremor[st : st + self.W].copy()  # (W,)
            bg_trsta = self.daily_tremor_sta[st : st + self.W].T.copy()  # (N_sta, W)

            if phase_rand_prob > 0.0 and rng.random() < phase_rand_prob:
                bg_en = _coherent_phase_randomize(bg_en, rng)

            is_pos = rng.random() < pos_fraction
            if is_pos:
                y_out[idx] = 1.0
                mw = float(fixed_mw) if fixed_mw is not None else float(rng.uniform(*mw_range))
                dur = float(rng.uniform(3.0, 12.0))
                t0 = float(rng.uniform(16.0, self.W - 16.0))
                m0 = mw_to_moment(mw)
                bi = int(rng.integers(0, len(self.bank_disp)))
                disp_en = self.bank_disp[bi] * float(m0 / self._m0_ref)
                overlap = float(self.bank_overlap[bi])
                w_sta = self.bank_wsta[bi]
                s_t, ds_t = self._sigmoid_profile(t_grid, t0, dur)

                bg_en = bg_en + s_t[:, None, None] * disp_en[None, :, :]
                day_target[idx] = ds_t / (ds_t.max() + 1e-8)
                meta_mw[idx] = mw

                p_cur = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) if p_coupling == "mixed" else p_coupling
                if rng.random() < p_cur:
                    meta_coupled[idx] = True
                    expected_total = (
                        c_scale_mult
                        * self.tremor_per_1e17Nm
                        * (m0 / 1e17)
                        * max(overlap, 0.1)
                        * rng.lognormal(mean=0.0, sigma=0.35)
                    )
                    counts = rng.poisson(np.maximum(expected_total * ds_t, 0.0)).astype(np.float32)
                    bg_tr1d = bg_tr1d + counts
                    bg_trsta = bg_trsta + w_sta[:, None] * counts[None, :]
            else:
                y_out[idx] = 0.0
                if rng.random() < q_decoy:
                    meta_decoy[idx] = True
                    decoy_mw = float(rng.uniform(5.4, 6.2))
                    dur = float(rng.uniform(3.0, 12.0))
                    t0 = float(rng.uniform(16.0, self.W - 16.0))
                    dlon, dlat = self._sample_ets_location(rng)
                    _, ds_t = self._sigmoid_profile(t_grid, t0, dur)
                    expected_total = (
                        c_scale_mult
                        * self.tremor_per_1e17Nm
                        * (mw_to_moment(decoy_mw) / 1e17)
                        * rng.uniform(0.4, 1.0)
                        * rng.lognormal(mean=0.0, sigma=0.35)
                    )
                    counts = rng.poisson(np.maximum(expected_total * ds_t, 0.0)).astype(np.float32)
                    bg_tr1d = bg_tr1d + counts
                    w_sta = _gaussian_station_weights(dlon, dlat, self.lons, self.lats)[0]
                    bg_trsta = bg_trsta + w_sta[:, None] * counts[None, :]

            bg_en = bg_en - bg_en.mean(axis=0, keepdims=True)
            gnss_out[idx] = bg_en.transpose(1, 2, 0)
            trem_1d_raw[idx] = bg_tr1d
            trem_sta_raw[idx] = bg_trsta

        tremor_1d = _build_3ch_tremor(trem_1d_raw)  # (N, 3, W)
        tremor_spatial = _build_3ch_tremor(trem_sta_raw)  # (N, N_sta, 3, W)

        meta = {
            "mw": meta_mw,
            "coupled": meta_coupled,
            "decoy": meta_decoy,
            "tremor_raw": trem_1d_raw,
        }
        return gnss_out, tremor_spatial, tremor_1d, y_out, day_target, meta
