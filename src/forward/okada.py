"""
Analytical surface displacement for a rectangular dislocation in an elastic half-space.

Exact implementation of Okada (1985), "Surface deformation due to shear and tensile
faults in a half-space", Bulletin of the Seismological Society of America, 75(4),
1135-1154 (Equations 25, 26, 28, 29, and Chinnery's notation Eq. 24).
"""

import numpy as np


def mw_to_moment(mw: float) -> float:
    """Convert moment magnitude Mw to scalar seismic moment M0 in N*m (Hanks & Kanamori, 1979)."""
    return 10.0 ** (1.5 * mw + 9.1)


def _okada85_chinnery_eval(xi, eta, q, dip_rad, nu, u1, u2):
    """Evaluate Okada (1985) Eqs. (25)-(26) at (xi, eta) for strike-slip u1 and dip-slip u2."""
    cd = np.cos(dip_rad)
    sd = np.sin(dip_rad)
    # Poisson's ratio parameter: (1 - 2*nu) = mu / (lambda + mu) for nu = lambda / (2*(lambda + mu))
    # Wait: Okada (1985) defines mu / (lambda + mu) = 1 - 2*nu.
    # For nu = 0.25 (Poisson solid, lambda = mu), mu / (lambda + mu) = 0.5 = 1 - 2*0.25.
    k = 1.0 - 2.0 * nu

    R = np.sqrt(xi**2 + eta**2 + q**2)
    R = np.maximum(R, 1e-12)
    d_tilde = eta * sd - q * cd
    y_tilde = eta * cd + q * sd

    # Avoid division by zero at singularities (Okada 1985 Section 4)
    R_plus_eta = np.maximum(R + eta, 1e-12)
    R_plus_xi = np.maximum(R + xi, 1e-12)
    R_plus_d = np.maximum(R + d_tilde, 1e-12)

    X = np.sqrt(xi**2 + q**2)
    X = np.maximum(X, 1e-12)

    # Auxiliary functions I1..I5 (Okada 1985 Eqs. 28-29)
    if np.abs(cd) < 1e-10:
        # Vertical fault limit (Eq. 29)
        I1 = -0.5 * k * (xi * q) / (R_plus_d**2)
        I3 = 0.5 * k * (eta / R_plus_d + (y_tilde * q) / (R_plus_d**2) - np.log(R_plus_eta))
        I2 = -k * np.log(R_plus_eta) - I3
        I4 = -k * q / R_plus_d
        I5 = -k * (xi * sd) / R_plus_d
    else:
        I4 = (k / cd) * (np.log(R_plus_d) - sd * np.log(R_plus_eta))
        # Eq. 28 for I5
        arg_atan = (eta * (X + q * cd) + X * (R + X) * sd) / (xi * (R + X) * cd + 1e-30)
        I5 = np.where(
            np.abs(xi) < 1e-12,
            0.0,
            (k * 2.0 / cd) * np.arctan(arg_atan),
        )
        I3 = k * ((1.0 / cd) * (y_tilde / R_plus_d) - np.log(R_plus_eta)) + (sd / cd) * I4
        I2 = -k * np.log(R_plus_eta) - I3
        I1 = -k * (1.0 / cd) * (xi / R_plus_d) - (sd / cd) * I5

    atan_term = np.where(np.abs(q) < 1e-12, 0.0, np.arctan((xi * eta) / (q * R + 1e-30)))

    ux = np.zeros_like(R)
    uy = np.zeros_like(R)
    uz = np.zeros_like(R)

    # Strike-slip (Eq. 25)
    if u1 != 0.0:
        c1 = -u1 / (2.0 * np.pi)
        ux = ux + c1 * ((xi * q) / (R * R_plus_eta) + atan_term + I1 * sd)
        uy = uy + c1 * ((y_tilde * q) / (R * R_plus_eta) + (q * cd) / R_plus_eta + I2 * sd)
        uz = uz + c1 * ((d_tilde * q) / (R * R_plus_eta) + (q * sd) / R_plus_eta + I4 * sd)

    # Dip-slip (Eq. 26)
    if u2 != 0.0:
        c2 = -u2 / (2.0 * np.pi)
        ux = ux + c2 * (q / R - I3 * sd * cd)
        uy = uy + c2 * ((y_tilde * q) / (R * R_plus_xi) + cd * atan_term - I1 * sd * cd)
        uz = uz + c2 * ((d_tilde * q) / (R * R_plus_xi) + sd * atan_term - I5 * sd * cd)

    return ux, uy, uz


def okada85_surface_displacement(
    x, y, depth, dip_deg, length, width, u1, u2, nu=0.25
):
    """
    Compute surface displacement (ux, uy, uz) in Okada (1985) fault-local coordinates.

    Coordinates (Okada 1985 Fig. 1):
      - Origin at surface projection of the lower-left (strike=0, down-dip edge) corner.
      - x: along strike; y: perpendicular to strike (up-dip direction).
      - depth: depth d (> 0) of the LOWER edge of the fault (same units as x, y, length, width).
      - dip_deg: dip angle delta in degrees (0 < delta <= 90).
      - u1: left-lateral strike-slip; u2: reverse (thrust) dip-slip.
      - Returns (ux, uy, uz) in same units as (u1, u2), with uz positive upward.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dip_rad = np.deg2rad(dip_deg)
    cd = np.cos(dip_rad)
    sd = np.sin(dip_rad)

    p = y * cd + depth * sd
    q = y * sd - depth * cd

    # Chinnery's notation (Eq. 24): f(x, p) - f(x, p - W) - f(x - L, p) + f(x - L, p - W)
    ux1, uy1, uz1 = _okada85_chinnery_eval(x, p, q, dip_rad, nu, u1, u2)
    ux2, uy2, uz2 = _okada85_chinnery_eval(x, p - width, q, dip_rad, nu, u1, u2)
    ux3, uy3, uz3 = _okada85_chinnery_eval(x - length, p, q, dip_rad, nu, u1, u2)
    ux4, uy4, uz4 = _okada85_chinnery_eval(x - length, p - width, q, dip_rad, nu, u1, u2)

    ux = ux1 - ux2 - ux3 + ux4
    uy = uy1 - uy2 - uy3 + uy4
    uz = uz1 - uz2 - uz3 + uz4
    return ux, uy, uz


def fault_displacement_enu_mm(
    sta_lons,
    sta_lats,
    fault_lon,
    fault_lat,
    center_depth_km,
    length_km,
    width_km,
    strike_deg,
    dip_deg,
    rake_deg,
    slip_mm,
    nu=0.25,
):
    """
    Compute static surface displacement (E, N, U) in mm at geographic station coordinates
    for a rectangular fault specified by its CENTER (fault_lon, fault_lat, center_depth_km).

    Conventions (Aki & Richards, 2002):
      - strike_deg: clockwise from North (dip is to the right of strike).
      - dip_deg: downward from horizontal (0 < dip <= 90).
      - rake_deg: slip vector direction on footwall-relative hanging wall
        (90 deg = pure thrust/reverse, 0 deg = left-lateral strike-slip).
    """
    sta_lons = np.asarray(sta_lons, dtype=np.float64)
    sta_lats = np.asarray(sta_lats, dtype=np.float64)

    # Local flat-Earth tangent plane in km centered at fault center
    km_per_deg_lat = 111.195
    km_per_deg_lon = 111.195 * np.cos(np.deg2rad(fault_lat))
    east_km = (sta_lons - fault_lon) * km_per_deg_lon
    north_km = (sta_lats - fault_lat) * km_per_deg_lat

    # Rotate (E, N) into Okada (x_strike, y_updip) centered at fault center:
    # Strike unit vector: (sin(strike), cos(strike)) in (E, N)
    # Up-dip horizontal unit vector (left of strike): (-cos(strike), sin(strike)) in (E, N)
    s_rad = np.deg2rad(strike_deg)
    cs, ss = np.cos(s_rad), np.sin(s_rad)
    x_c = east_km * ss + north_km * cs
    y_c = -east_km * cs + north_km * ss

    # Shift origin from fault center to Okada lower-left corner (at depth_bottom)
    dip_rad = np.deg2rad(dip_deg)
    half_w_horiz = 0.5 * width_km * np.cos(dip_rad)
    depth_bottom_km = center_depth_km + 0.5 * width_km * np.sin(dip_rad)

    x_okada = x_c + 0.5 * length_km
    y_okada = y_c + half_w_horiz

    rake_rad = np.deg2rad(rake_deg)
    u1 = slip_mm * np.cos(rake_rad)
    u2 = slip_mm * np.sin(rake_rad)

    ux, uy, uz = okada85_surface_displacement(
        x_okada, y_okada, depth_bottom_km, dip_deg, length_km, width_km, u1, u2, nu=nu
    )

    # Rotate displacement back from (x_strike, y_updip) to (E, N)
    ue = ux * ss - uy * cs
    un = ux * cs + uy * ss
    uu = uz
    return np.column_stack([ue, un, uu])


if __name__ == "__main__":
    # Verify against Okada (1985) Table 2 exact numerical benchmarks:
    # x=2, y=3, d=4, dip=70 deg, L=3, W=2, U=1, nu=0.25 (lambda=mu)
    ux_s, uy_s, uz_s = okada85_surface_displacement(2.0, 3.0, 4.0, 70.0, 3.0, 2.0, 1.0, 0.0, nu=0.25)
    ux_d, uy_d, uz_d = okada85_surface_displacement(2.0, 3.0, 4.0, 70.0, 3.0, 2.0, 0.0, 1.0, nu=0.25)
    print(f"Strike-slip (expected -8.689e-3, -4.298e-3, -2.747e-3): {ux_s:.6e}, {uy_s:.6e}, {uz_s:.6e}")
    print(f"Dip-slip    (expected -4.682e-3, -3.527e-2, -3.564e-2): {ux_d:.6e}, {uy_d:.6e}, {uz_d:.6e}")
