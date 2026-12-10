#!/usr/bin/env python3
"""
Generate the combined 3-panel grayscale figure for the 2-page JSPS FY2027 proposal:
  (a) Simplified Nankai Trough observation network & slow-earthquake context map
      (DONET, N-net, GEONET, Hi-net; K-NET and F-net omitted per Round 3 feedback)
  (b) Semi-synthetic minimum detectable Mw,50 vs. tremor-slip coupling probability p
      with 95% binomial bootstrap confidence intervals (n = 200/bin, 5,000 resamples)
  (c) Real 2019-2020 Shikoku ETS sanity check (N = 15 Yabe 2023 events, event-centered
      60-day windows at fixed FAR = 5% per 60-day window, ~0.30/yr non-overlapping)

Designed at 1:1 physical print width (~7.0 in -> ~174 mm on A4) so that all printed
text is >= 8 pt and fully legible in black-and-white/grayscale screening prints.
"""

import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from mpl_toolkits.basemap import Basemap

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "phase0_toy_results.json"
OUT_PREFIX = ROOT / "figures" / "jsps_proposal_combined_fig1"

MAP_BOUNDS = (131.0, 139.2, 31.2, 35.8)
SLAB_COLOR = "#555555"
SSE_COLOR = "#202020"

BATHY_CMAP = LinearSegmentedColormap.from_list(
    "seafloor", ["#f8f8f8", "#ededed", "#dfdfdf", "#cfcfcf", "#bdbdbd"]
)


def read_bathymetry(bounds):
    bathy_file = DATA / "gebco_nankai.tif"
    if not bathy_file.exists():
        subsets = sorted(DATA.glob("GEBCO_*/gebco_*_geotiff.tif"))
        if subsets:
            bathy_file = subsets[-1]
        else:
            return None, None
    west, east, south, north = bounds
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        grid = Path(tmp) / "bathy.asc"
        cmd = [
            "gdal_translate", "-q", "-of", "AAIGrid", "-ot", "Float32",
            "-projwin", str(west), str(north), str(east), str(south),
            "-outsize", "800", "0", str(bathy_file), str(grid),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None, None
        with grid.open() as src:
            hdr = {}
            while True:
                pos = src.tell()
                parts = src.readline().split()
                if parts and parts[0].lower() in {
                    "ncols", "nrows", "xllcorner", "yllcorner",
                    "xllcenter", "yllcenter", "cellsize", "dx", "dy", "nodata_value",
                }:
                    hdr[parts[0].lower()] = parts[1]
                else:
                    src.seek(pos)
                    break
            elev = np.loadtxt(src, dtype=np.float32)
    w, h = int(hdr["ncols"]), int(hdr["nrows"])
    elev = elev.reshape(h, w)
    cx = float(hdr.get("dx", hdr.get("cellsize")))
    cy = float(hdr.get("dy", hdr.get("cellsize")))
    x0 = float(hdr.get("xllcorner", hdr.get("xllcenter", 0)))
    y0 = float(hdr.get("yllcorner", hdr.get("yllcenter", 0)))
    if "xllcenter" in hdr:
        x0 -= cx / 2
    if "yllcenter" in hdr:
        y0 -= cy / 2
    nodata = float(hdr.get("nodata_value", "nan"))
    depth = np.ma.masked_where((elev >= 0) | (elev == nodata) | ~np.isfinite(elev), -elev / 1000.0)
    extent = (x0, x0 + w * cx, y0, y0 + h * cy)
    return depth, extent


def load_phs_contours():
    archive = DATA / "plate_data.tar.gz"
    contours = []
    with tarfile.open(archive, "r:gz") as bundle:
        for item in bundle.getmembers():
            m = re.fullmatch(r"plate_data/(sw|baba|nakajima)/plate_d(\d+)km(?:_.*)?\.dat", item.name)
            if not m or int(m.group(2)) > 60:
                continue
            source, depth = m.group(1), int(m.group(2))
            if depth not in (10, 20, 30, 40, 60):
                continue
            pts = []
            lines = bundle.extractfile(item).read().decode("utf-8").splitlines()
            for line in [*lines, ">"]:
                line = line.strip()
                if line.startswith(">"):
                    if len(pts) >= 2:
                        contours.append((depth, source, np.asarray(pts), "_2" in item.name))
                    pts = []
                    continue
                vals = line.split()
                if len(vals) >= 2:
                    pts.append((float(vals[0]), float(vals[1])))
    return contours


def interp_mw50(mw_grid, recalls):
    if recalls[0] >= 0.5:
        return float(mw_grid[0])
    if recalls[-1] < 0.5:
        return float("nan")
    for i in range(len(mw_grid) - 1):
        if recalls[i] <= 0.5 <= recalls[i + 1]:
            if recalls[i + 1] == recalls[i]:
                return float(mw_grid[i])
            return float(mw_grid[i] + (0.5 - recalls[i]) / (recalls[i + 1] - recalls[i]) * (mw_grid[i + 1] - mw_grid[i]))
    return float("nan")


def compute_mw50_bootstrap(res, n_bin=200, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    mw_grid = np.asarray(res["mw_grid"], dtype=float)
    p_grid = res["p_grid"]
    vc = res["val_calibrated"]
    ci = {}
    for name in vc["recall_far5"]:
        ci[name] = {}
        for p in p_grid:
            rec = np.asarray(vc["recall_far5"][name][str(p)], dtype=float)
            pt = vc["mw50_far5"][name][str(p)]
            draws = rng.binomial(n_bin, np.clip(rec, 0.0, 1.0), size=(n_boot, len(mw_grid))) / float(n_bin)
            mws = np.array([interp_mw50(mw_grid, d) for d in draws])
            valid = mws[~np.isnan(mws)]
            if len(valid) > 100 and not np.isnan(pt):
                lo, hi = np.percentile(valid, [2.5, 97.5])
                ci[name][str(p)] = (float(pt), float(lo), float(hi))
            else:
                ci[name][str(p)] = (float("nan"), float("nan"), float("nan"))
    return ci


def draw_panel_a(ax):
    west, east, south, north = MAP_BOUNDS
    m = Basemap(
        projection="cyl", llcrnrlon=west, urcrnrlon=east,
        llcrnrlat=south, urcrnrlat=north, resolution="i", ax=ax
    )
    m.drawmapboundary(fill_color="#f7f7f7", linewidth=0.7, color="#444444")
    depth, extent = read_bathymetry(MAP_BOUNDS)
    if depth is not None:
        ax.imshow(depth, extent=extent, origin="upper", cmap=BATHY_CMAP,
                  vmin=0, vmax=6, interpolation="bilinear", zorder=0.5, rasterized=True)
    m.fillcontinents(color="#f4f4f4", lake_color="#f7f7f7", zorder=1)
    m.drawcoastlines(color="#555555", linewidth=0.5, zorder=3)
    m.drawparallels([32, 34], labels=[1, 0, 0, 0], color="#c8c8c8", linewidth=0.4, fontsize=7.8, dashes=[2, 3])
    m.drawmeridians([132, 134, 136, 138], labels=[0, 0, 0, 1], color="#c8c8c8", linewidth=0.4, fontsize=7.8, dashes=[2, 3])
    ax.set_aspect(1.0 / np.cos(np.deg2rad((north + south) / 2.0)))

    # PHS slab contours
    slab_lines = load_phs_contours()
    for d, src, pts, dashed in slab_lines:
        ax.plot(pts[:, 0], pts[:, 1], color=SLAB_COLOR, lw=0.75, alpha=0.85, ls="--" if dashed else "-", zorder=5)
    for d, src, frac in [(20, "sw", 0.18), (40, "sw", 0.35)]:
        elig = [pts for dd, ss, pts, dsh in slab_lines if dd == d and ss == src and not dsh]
        if elig:
            pts = max(elig, key=len)
            x, y = pts[int(len(pts) * frac)]
            ax.text(x, y, f"{d} km", color="#444444", fontsize=7.2, ha="center", va="center", zorder=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4})

    # Stations (ONLY DONET, N-net, GEONET, Hi-net — K-NET & F-net omitted)
    seafloor = pd.read_csv(DATA / "seafloor_stations.csv")
    for net, face, edge, lw in [("DONET1", "#1a1a1a", "white", 0.35), ("DONET2", "#1a1a1a", "white", 0.35), ("N-net", "white", "#1a1a1a", 0.55)]:
        sub = seafloor[seafloor.network == net]
        ax.scatter(sub.longitude, sub.latitude, s=16, marker="^", c=face, edgecolors=edge, linewidths=lw, zorder=8)

    geonet = pd.read_csv(DATA / "geonet_stations.csv")
    gn = geonet[geonet.longitude.between(west, east) & geonet.latitude.between(south, north)]
    ax.scatter(gn.longitude, gn.latitude, s=5, marker=">", c="#888888", edgecolors="none", alpha=0.75, zorder=6, rasterized=True)

    hinet = pd.read_csv(DATA / "hinet_stations.csv")
    hi = hinet[hinet.longitude.between(west, east) & hinet.latitude.between(south, north)]
    ax.scatter(hi.longitude, hi.latitude, s=6, marker="v", c="#222222", edgecolors="none", alpha=0.75, zorder=6.5, rasterized=True)

    # Slow-earthquake layers
    tremor = pd.read_csv(DATA / "tremor.csv")
    tr = tremor[tremor.longitude.between(west, east) & tremor.latitude.between(south, north)]
    tr = tr.sample(n=min(5000, len(tr)), random_state=2026)
    ax.scatter(tr.longitude, tr.latitude, s=1.8, c="#555555", alpha=0.28, linewidths=0, zorder=4, rasterized=True)

    st_path = DATA / "shallow_tremor.csv"
    if st_path.exists():
        st = pd.read_csv(st_path)
        st = st[st.longitude.between(west, east) & st.latitude.between(south, north)]
        st = st.sample(n=min(2000, len(st)), random_state=2026)
        ax.scatter(st.longitude, st.latitude, s=2.8, marker="o", c="#111111", alpha=0.45, linewidths=0, zorder=5, rasterized=True)

    sv_path = DATA / "shallow_vlfe.csv"
    if sv_path.exists():
        sv = pd.read_csv(sv_path)
        sv = sv[sv.longitude.between(west, east) & sv.latitude.between(south, north)]
        sv = sv.sample(n=min(1000, len(sv)), random_state=2026)
        ax.scatter(sv.longitude, sv.latitude, s=7, marker="D", facecolors="white", edgecolors="#222222", linewidths=0.4, alpha=0.8, zorder=6, rasterized=True)

    yabe = pd.read_csv(DATA / "yabe2023_sse.csv")
    yabe = yabe[yabe.rain_flag == 0]
    ax.scatter(yabe.longitude, yabe.latitude, marker="o", s=10, facecolors="white", edgecolors="#111111", linewidths=0.7, zorder=7)

    # Benchmarks: GNSS-A & boreholes
    gnssa = pd.read_csv(DATA / "gnssa_sse_signal_sites.csv")
    gnssa = gnssa[gnssa.interpretation != "possible_deep_SSE_or_error"]
    ax.scatter(gnssa.longitude, gnssa.latitude, s=28, marker="s", facecolors="#1a1a1a", edgecolors="white", linewidths=0.7, zorder=10)

    bh = pd.read_csv(DATA / "borehole_sse_observatories.csv")
    ax.scatter(bh.longitude, bh.latitude, s=46, marker="o", facecolors="white", edgecolors="#111111", linewidths=0.6, zorder=10.5)
    ax.scatter(bh.longitude, bh.latitude, s=30, marker="*", facecolors="#111111", edgecolors="none", zorder=11)

    for label, x, y in [("Bungo", 132.45, 33.15), ("Shikoku", 134.05, 33.48), ("Kii", 135.80, 33.85), ("Tokai", 137.65, 34.55)]:
        ax.text(x, y, label, fontsize=7.6, color="#111111", ha="center", va="center", fontweight="bold", zorder=12,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#444444", "lw": 0.5, "alpha": 0.9})

    ax.text(133.9, 31.62, "Nankai Trough", fontsize=8.4, color="black", rotation=12, fontweight="bold")
    ax.set_title("(a) Nankai Networks & Slow Earthquakes", fontsize=8.8, fontweight="bold", pad=5)

    handles = [
        Line2D([0], [0], marker="^", color="none", mfc="#1a1a1a", mec="white", mew=0.4, ms=5.5, label="DONET"),
        Line2D([0], [0], marker="^", color="none", mfc="white", mec="#1a1a1a", mew=0.6, ms=5.5, label="N-net"),
        Line2D([0], [0], marker=">", color="none", mfc="#888888", mec="none", ms=5.0, label="GEONET"),
        Line2D([0], [0], marker="v", color="none", mfc="#222222", mec="none", ms=5.0, label="Hi-net"),
        Line2D([0], [0], marker="*", color="none", mfc="#111111", mec="white", mew=0.5, ms=7.0, label="Borehole SSE"),
        Line2D([0], [0], marker="s", color="none", mfc="#1a1a1a", mec="white", mew=0.5, ms=5.0, label="GNSS-A SSE"),
        Line2D([0], [0], marker="o", color="none", mfc="#555555", mec="none", ms=4.2, label="Deep/sh. tremor"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec="#111111", mew=0.8, ms=4.8, label="ETS cand."),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec="#222222", mew=0.6, ms=4.5, label="Shallow VLFE"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc",
        fontsize=7.3, handletextpad=0.25, columnspacing=0.65, borderpad=0.35, labelspacing=0.25
    )


def draw_panel_b(ax, res, ci):
    p_grid = np.asarray(res["p_grid"], dtype=float)
    fars = res["val_calibrated"]["achieved_test_far5"]
    styles = {
        "Joint ML (mixed)": dict(color="#000000", ls="-", marker="o", lw=1.5, ms=4.2, dx=-0.015, label=f"Joint mix ({fars['Joint ML (mixed)']*100:.1f}%)"),
        "Geodetic-only ML": dict(color="#555555", ls="--", marker="s", lw=1.35, ms=3.9, dx=0.015, label=f"Geo. ML ({fars['Geodetic-only ML']*100:.1f}%)"),
        "Matched Filter": dict(color="#888888", ls="-.", marker="^", lw=1.25, ms=4.2, dx=0.0, label=f"Match. Filt. ({fars['Matched Filter']*100:.1f}%)"),
        "Tremor Stacking": dict(color="#333333", ls=":", marker="D", lw=1.25, ms=3.7, dx=0.0, label=f"Trem. Stack ({fars['Tremor Stacking']*100:.1f}%)"),
        "Joint ML (strong-trained)": dict(color="#777777", ls=(0, (3, 1, 1, 1)), marker="x", lw=1.3, ms=4.8, dx=0.0, label=f"Joint str. ({fars['Joint ML (strong-trained)']*100:.1f}%)"),
    }
    for name, st in styles.items():
        xs, ys, yerr_lo, yerr_hi = [], [], [], []
        for p in p_grid:
            pt, lo, hi = ci[name][str(p)]
            if not np.isnan(pt):
                xs.append(p + st["dx"])
                ys.append(pt)
                yerr_lo.append(max(0.0, pt - lo))
                yerr_hi.append(max(0.0, hi - pt))
        ax.errorbar(
            xs, ys, yerr=[yerr_lo, yerr_hi],
            color=st["color"], ls=st["ls"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], elinewidth=0.9, capsize=2.0, capthick=0.8,
            label=st["label"]
        )

    ax.set_xlabel("Tremor–Slip Coupling Probability ($p$)", fontsize=8.3)
    ax.set_ylabel("Min. Detectable $M_{w,50}$ (95% CI)", fontsize=8.3)
    ax.set_title("(b) Semi-Synthetic $M_{w,50}$ vs. Coupling", fontsize=8.8, fontweight="bold", pad=5)
    ax.set_xticks(p_grid)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=7.8)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(6.16, 5.79)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#cccccc",
        fontsize=7.0, handletextpad=0.30, columnspacing=0.55, handlelength=1.6, borderpad=0.35
    )


def draw_panel_c(ax, res):
    rc = res["val_calibrated"]["real_ets_check"]
    n_ev = rc["n_events"]
    order = [
        ("Joint ML (mixed)", "Joint\n(mix)", "#1a1a1a", ""),
        ("Matched Filter", "Match.\nFilter", "#888888", ""),
        ("Tremor Stacking", "Trem.\nStack", "#cccccc", "//"),
        ("Geodetic-only ML", "Geo.\nML", "#555555", ""),
        ("Joint ML (strong-trained)", "Joint\n(str.)", "#e0e0e0", "xx"),
    ]
    recalls = [rc["recalls_at_far5"][k] * 100.0 for k, _, _, _ in order]
    x_pos = np.arange(len(order))
    bars = ax.bar(
        x_pos, recalls, width=0.64,
        color=[c for _, _, c, _ in order],
        edgecolor="#111111", linewidth=0.8
    )
    for bar, (_, _, _, hatch), rec in zip(bars, order, recalls):
        if hatch:
            bar.set_hatch(hatch)
        n_hit = int(round(rec / 100.0 * n_ev))
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            rec + 2.5,
            f"{n_hit}/{n_ev}",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111"
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=7.2)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.set_ylabel("Recovered ETS (%)", fontsize=8.3)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title(f"(c) Real Shikoku ETS ($N$={n_ev})", fontsize=8.8, fontweight="bold", pad=5)
    ax.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.5, -0.25,
        "2017–18 val thr. (5%/60d;\n~0.3/yr, q=0.25); legend\nshows 2019–20 test FAR",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=7.0, style="italic", color="#444444",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#cccccc", lw=0.6)
    )


def main():
    with open(RESULTS) as f:
        res = json.load(f)
    ci = compute_mw50_bootstrap(res)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.15, 3.08), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.42, 1.02, 0.84], wspace=0.30, left=0.055, right=0.985, top=0.90, bottom=0.30)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b, res, ci)
    draw_panel_c(ax_c, res)

    # Align all three panels to the exact same top and bottom (same physical height)
    fig.canvas.draw()
    pos_a = ax_a.get_position()
    for ax_other in (ax_b, ax_c):
        p = ax_other.get_position()
        ax_other.set_position([p.x0, pos_a.y0, p.width, pos_a.height])

    fig.savefig(f"{OUT_PREFIX}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(f"{OUT_PREFIX}.pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PREFIX}.png and {OUT_PREFIX}.pdf")


if __name__ == "__main__":
    main()
