"""
Conventional (non-ML) baseline SSE detectors for Aim 1 / Phase 0 comparison:
  1. Geodetic Matched Filter (Rousset et al., 2017, JGR Solid Earth):
     Correlates a bank of normalized multi-station synthetic Okada + sigmoid templates
     against multi-station GNSS time series (no seismic input).
  2. Tremor/LFE-Timed Stacking (Frank et al., 2015, GRL):
     Uses the seismic tremor activity time series to align and extract the step-like
     post-minus-pre geodetic displacement projected onto expected SSE spatial patterns.
"""

import numpy as np
from src.forward.okada import fault_displacement_enu_mm


class GeodeticMatchedFilter:
    """
    Multi-station geodetic matched filter (Rousset et al., 2017).

    Builds a bank of unit-norm space-time templates covering the Shikoku fault grid,
    slip durations, and center times within the 60-day window, and scores each window
    by the maximum matched-filter response (inner product with zero-mean, unit-norm
    templates across all stations and horizontal components).
    """

    def __init__(self, lons, lats, window_days=60):
        self.lons = lons
        self.lats = lats
        self.W = window_days
        self.templates = self._build_template_bank()

    def _build_template_bank(self):
        t = np.arange(self.W, dtype=np.float64)
        grid_lons = np.linspace(132.55, 133.85, 6)
        lat_offsets = [-0.12, 0.0, 0.12]
        durations = [4.0, 8.0]
        t0_grid = np.arange(16, self.W - 15, 4, dtype=np.float64)

        spatial_patterns = []
        for flon in grid_lons:
            lat_belt = 0.345 * flon - 12.327
            for dlat in lat_offsets:
                flat = lat_belt + dlat
                disp = fault_displacement_enu_mm(
                    self.lons, self.lats,
                    flon, flat, 30.0, 45.0, 25.0,
                    232.0, 11.0, 107.0, 20.0, nu=0.25
                )[:, :2]  # (N_sta, 2)
                spatial_patterns.append(disp.astype(np.float32))

        templates = []
        for sp in spatial_patterns:
            for dur in durations:
                k = 4.3944 / dur
                for t0 in t0_grid:
                    s = 1.0 / (1.0 + np.exp(-np.clip(k * (t - t0), -30.0, 30.0)))
                    s = s - s.mean()
                    # Space-time template: (N_sta, 2, W)
                    tmpl = sp[:, :, None] * s[None, None, :].astype(np.float32)
                    norm = np.linalg.norm(tmpl)
                    if norm > 1e-8:
                        templates.append((tmpl / norm).ravel())

        return np.stack(templates, axis=0)  # (N_tmpl, N_sta*2*W)

    def score(self, gnss):
        """
        Compute matched-filter detection score for a batch of windows.
        gnss: (N, N_sta, 2, W) float32
        Returns: (N,) float32 scores
        """
        N = gnss.shape[0]
        X = gnss.reshape(N, -1)  # (N, D)
        # Matrix multiplication: (N, D) @ (D, N_tmpl) -> max over templates
        # Note: positive inner product matches thrust (trenchward) SSE polarity
        corr = X @ self.templates.T
        return corr.max(axis=1).astype(np.float32)


class TremorTimedStacking:
    """
    Seismic-informed conventional baseline inspired by Frank et al. (2015, GRL).

    Uses the tremor time series to locate the peak seismic activity epoch t_peak in
    the central [12, W-12] window, computes the post-minus-pre geodetic displacement
    across all stations aligned on t_peak, and projects onto the bank of unit-norm
    Okada thrust-SSE spatial patterns (taking the maximum positive projection).
    """

    def __init__(self, lons, lats, window_days=60, half_stack_days=12):
        self.lons = lons
        self.lats = lats
        self.W = window_days
        self.half_stack = half_stack_days
        self.spatial_bank = self._build_spatial_bank()

    def _build_spatial_bank(self):
        grid_lons = np.linspace(132.55, 133.85, 6)
        lat_offsets = [-0.12, 0.0, 0.12]
        pats = []
        for flon in grid_lons:
            lat_belt = 0.345 * flon - 12.327
            for dlat in lat_offsets:
                flat = lat_belt + dlat
                disp = fault_displacement_enu_mm(
                    self.lons, self.lats,
                    flon, flat, 30.0, 45.0, 25.0,
                    232.0, 11.0, 107.0, 20.0, nu=0.25
                )[:, :2].astype(np.float32)
                nrm = np.linalg.norm(disp)
                if nrm > 1e-8:
                    pats.append((disp / nrm).ravel())
        return np.stack(pats, axis=0)  # (N_pat, N_sta*2)

    def score(self, gnss, tremor):
        """
        gnss:   (N, N_sta, 2, W)
        tremor: (N, 3, W) where channel 1 is 3-day smoothed log1p tremor count
        Returns: (N,) float32 scores
        """
        N = gnss.shape[0]
        scores = np.zeros(N, dtype=np.float32)
        h = self.half_stack
        for i in range(N):
            tr = tremor[i, 1]  # 3-day smoothed log1p tremor
            # Find peak tremor in interior [h, W-h]
            t_peak = int(np.argmax(tr[h : self.W - h])) + h
            pre = gnss[i, :, :, max(0, t_peak - h) : max(1, t_peak - 2)].mean(axis=-1)
            post = gnss[i, :, :, min(self.W - 1, t_peak + 2) : min(self.W, t_peak + h)].mean(axis=-1)
            step = (post - pre).ravel()  # (N_sta * 2,)
            # Project displacement step onto expected thrust SSE spatial patterns
            proj = float((self.spatial_bank @ step).max())
            # Weight lightly by whether tremor actually had a localized peak above window median
            peak_prom = float(max(tr[t_peak] - np.median(tr), 0.0))
            scores[i] = proj * (1.0 + 0.15 * peak_prom)
        return scores
