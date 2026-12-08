"""Draw a source-aware Nankai network and slow-earthquake context map.

Run: python plot_network_context.py
Optional local CSVs in data/: geonet_stations.csv (latitude,longitude),
tremor.csv (latitude,longitude), sse_areas.csv (name,longitude,latitude,
radius_lon,radius_lat). These are never synthesized when absent.
"""

from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from mpl_toolkits.basemap import Basemap


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

stations = pd.read_csv(DATA / "seafloor_stations.csv")
# All layers use luminance and symbol fill so the map survives grayscale printing.
station_styles = {
    "DONET1": ("#202020", "white", 0.45, "^"),
    "DONET2": ("#202020", "white", 0.45, "^"),
    "N-net": ("white", "#202020", 0.65, "^"),
    "GEONET": ("#999999", "none", 0, ">"),
    "Hi-net": ("#202020", "none", 0, "v"),
    "K-NET": ("white", "#202020", 0.55, ">"),
    "F-net": ("#606060", "#202020", 0.4, "v"),
}
SSE_COLOR = "#202020"
SLAB_COLOR = "#555555"
BATHY_FILE = DATA / "gebco_nankai.tif"
if not BATHY_FILE.exists():
    gebco_subsets = sorted(DATA.glob("GEBCO_*/gebco_*_geotiff.tif"))
    if gebco_subsets:
        BATHY_FILE = gebco_subsets[-1]
MAP_BOUNDS = (130.6, 139.7, 31.0, 36.1)


def bathymetry(path, bounds):
    """Read a geographic elevation GeoTIFF through GDAL at display resolution."""
    west, east, south, north = bounds
    with tempfile.TemporaryDirectory(dir=DATA) as temporary:
        grid = Path(temporary) / "bathymetry.asc"
        command = ["gdal_translate", "-q", "-of", "AAIGrid", "-ot", "Float32",
                   "-projwin", str(west), str(north), str(east), str(south),
                   "-outsize", "1200", "0", str(path), str(grid)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Could not read {path}: {result.stderr.strip()}")
        with grid.open() as source:
            header = {}
            while True:
                position = source.tell()
                parts = source.readline().split()
                if parts and parts[0].lower() in {
                    "ncols", "nrows", "xllcorner", "yllcorner", "xllcenter",
                    "yllcenter", "cellsize", "dx", "dy", "nodata_value"
                }:
                    header[parts[0].lower()] = parts[1]
                else:
                    source.seek(position)
                    break
            elevation = np.loadtxt(source, dtype=np.float32)
    width, height = int(header["ncols"]), int(header["nrows"])
    elevation = elevation.reshape(height, width)
    cell_x = float(header.get("dx", header.get("cellsize")))
    cell_y = float(header.get("dy", header.get("cellsize")))
    x0 = float(header.get("xllcorner", header.get("xllcenter", 0)))
    y0 = float(header.get("yllcorner", header.get("yllcenter", 0)))
    if "xllcenter" in header:
        x0 -= cell_x / 2
    if "yllcenter" in header:
        y0 -= cell_y / 2
    nodata = float(header.get("nodata_value", "nan"))
    depth = np.ma.masked_where((elevation >= 0) | (elevation == nodata) |
                               ~np.isfinite(elevation), -elevation / 1000)
    extent = (x0, x0 + width * cell_x, y0, y0 + height * cell_y)
    return depth, extent


BATHY_CMAP = LinearSegmentedColormap.from_list(
    "seafloor", ["#f8f8f8", "#eaeaea", "#dadada", "#c9c9c9", "#b5b5b5"])


def optional_csv(name, required):
    path = DATA / name
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


geonet = optional_csv("geonet_stations.csv", ("latitude", "longitude"))
hinet = optional_csv("hinet_stations.csv", ("latitude", "longitude"))
knet = optional_csv("knet_stations.csv", ("latitude", "longitude"))
fnet = optional_csv("fnet_stations.csv", ("latitude", "longitude"))
tremor = optional_csv("tremor.csv", ("latitude", "longitude"))
shallow_tremor = optional_csv("shallow_tremor.csv", ("latitude", "longitude"))
shallow_vlfe = optional_csv("shallow_vlfe.csv", ("latitude", "longitude"))
sse = optional_csv("sse_areas.csv", ("name", "longitude", "latitude", "radius_lon", "radius_lat"))
yabe_sse = pd.read_csv(DATA / "yabe2023_sse.csv")
boreholes = pd.read_csv(DATA / "borehole_sse_observatories.csv")
gnssa_sse_sites = pd.read_csv(DATA / "gnssa_sse_signal_sites.csv")
gnssa_shallow_sites = gnssa_sse_sites.loc[
    gnssa_sse_sites.interpretation != "possible_deep_SSE_or_error"]


def phs_contours():
    """Read original PHS contour polylines; GMT '>' lines delimit segments."""
    archive = DATA / "plate_data.tar.gz"
    if not archive.exists():
        raise FileNotFoundError(f"Missing {archive}; download it from the JMA plate-data page")
    contours = []
    with tarfile.open(archive, "r:gz") as bundle:
        for item in bundle.getmembers():
            match = re.fullmatch(
                r"plate_data/(sw|baba|nakajima)/plate_d(\d+)km(?:_.*)?\.dat",
                item.name,
            )
            if not match or int(match.group(2)) > 80:
                continue
            source, depth = match.group(1), int(match.group(2))
            points = []
            lines = bundle.extractfile(item).read().decode("utf-8").splitlines()
            for line in [*lines, ">"]:
                line = line.strip()
                if line.startswith(">"):
                    if len(points) >= 2:
                        contours.append((depth, source, np.asarray(points), "_2" in item.name))
                    points = []
                    continue
                values = line.split()
                if len(values) >= 2:
                    points.append((float(values[0]), float(values[1])))
    if not contours:
        raise ValueError(f"No usable PHS polylines in {archive}")
    return contours


slab_lines = phs_contours()


def plot_phs(ax, linewidth, add_labels=False):
    for depth, source, points, dashed in slab_lines:
        ax.plot(points[:, 0], points[:, 1], color=SLAB_COLOR,
                lw=linewidth, alpha=0.95, ls="--" if dashed else "-",
                zorder=5)
    if add_labels:
        # Labels are anchored to vertices of the original contour polylines.
        label_sources = {10: "baba", 20: "sw", 30: "sw", 40: "sw",
                         50: "sw", 60: "sw", 80: "nakajima"}
        for depth, source in label_sources.items():
            eligible = [points for d, s, points, dashed in slab_lines
                        if d == depth and s == source and not dashed]
            if not eligible:
                continue
            points = max(eligible, key=len)
            x, y = points[len(points) // 2]
            if 130.8 < x < 139.4 and 31.2 < y < 35.9:
                ax.text(x, y, f"{depth} km", color=SLAB_COLOR, fontsize=7.8,
                        ha="center", va="center", zorder=9,
                        bbox={"facecolor": "white", "edgecolor": "none",
                              "alpha": 0.82, "pad": 0.65})


def basemap(ax, bounds, labels):
    west, east, south, north = bounds
    m = Basemap(projection="cyl", llcrnrlon=west, urcrnrlon=east,
                llcrnrlat=south, urcrnrlat=north, resolution="i", ax=ax)
    m.drawmapboundary(fill_color="#f8f8f8", linewidth=0.8, color="#555555")
    bathy_image = None
    if BATHY_FILE.exists():
        depth, extent = bathymetry(BATHY_FILE, bounds)
        bathy_image = ax.imshow(depth, extent=extent, origin="upper",
                                cmap=BATHY_CMAP, vmin=0, vmax=6,
                                interpolation="bilinear", zorder=0.5,
                                rasterized=True)
    m.fillcontinents(color="#f5f5f5", lake_color="#f8f8f8", zorder=1)
    m.drawcoastlines(color="#666666", linewidth=0.55, zorder=3)
    parallels = np.arange(np.ceil(south / 2) * 2, north + 0.1, 2)
    meridians = np.arange(np.ceil(west / 2) * 2, east + 0.1, 2)
    m.drawparallels(parallels, labels=[1, 0, 0, 0], color="#c0c0c0",
                    linewidth=0.45, fontsize=8, dashes=[2, 3])
    m.drawmeridians(meridians, labels=[0, 0, 0, 1], color="#c0c0c0",
                    linewidth=0.45, fontsize=8, dashes=[2, 3])
    ax.set_aspect(1 / np.cos(np.deg2rad((north + south) / 2)))
    return m, bathy_image


def plot_network(ax, network, size, alpha=0.95):
    part = stations.loc[stations.network == network]
    face, edge, line, marker = station_styles[network]
    ax.scatter(part.longitude, part.latitude, s=size, marker=marker, c=face,
               edgecolors=edge, linewidths=line, alpha=alpha, zorder=8)


def plot_land_network(ax, frame, name, size, alpha):
    if frame is None:
        return
    here = frame[frame.longitude.between(130.6, 139.7) &
                 frame.latitude.between(31.0, 36.1)]
    face, edge, line, marker = station_styles[name]
    ax.scatter(here.longitude, here.latitude, s=size, marker=marker,
               c=face, edgecolors=edge, linewidths=line, alpha=alpha,
               zorder=6.5, rasterized=True)


plt.rcParams.update({"font.family": "Arial", "font.size": 10,
                     "axes.titleweight": "semibold", "pdf.fonttype": 42})
fig = plt.figure(figsize=(12, 9.4), facecolor="white")
nankai = fig.add_axes([0.065, 0.380, 0.90, 0.585])

_, bathy_image = basemap(nankai, MAP_BOUNDS, None)
if bathy_image is not None:
    bathy_bar = fig.add_axes([0.32, 0.324, 0.38, 0.013])
    colorbar = fig.colorbar(bathy_image, cax=bathy_bar,
                            orientation="horizontal", ticks=[0, 2, 4, 6])
    colorbar.set_label("Seafloor depth (km)", fontsize=8.3, labelpad=2)
    colorbar.ax.tick_params(labelsize=8, length=2, pad=1)
plot_phs(nankai, 1.1, add_labels=True)
for network in ("DONET1", "DONET2", "N-net"):
    plot_network(nankai, network, 36)
if geonet is not None:
    plot_land_network(nankai, geonet, "GEONET", 14, 0.80)
else:
    nankai.text(134.6, 35.62, "GEONET: station coordinates not supplied",
                fontsize=8.2, color="#555555", ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
plot_land_network(nankai, hinet, "Hi-net", 16, 0.85)
plot_land_network(nankai, knet, "K-NET", 16, 0.95)
plot_land_network(nankai, fnet, "F-net", 28, 0.95)

if tremor is not None:
    here = tremor[(tremor.longitude.between(130.6, 139.7)) &
                  (tremor.latitude.between(31.0, 36.1))]
    # Fixed display sample preserves catalog geometry without hiding SSE sites.
    display_tremor = here.sample(n=min(8000, len(here)), random_state=2026)
    nankai.scatter(display_tremor.longitude, display_tremor.latitude,
                   s=3.0, c="#555555", alpha=0.32, linewidths=0,
                   zorder=4, rasterized=True)
else:
    # Broad regional guide only. It is not a digitized event distribution.
    nankai.plot([132.2, 133.0, 133.8, 134.6, 135.6, 136.5, 137.3, 138.1],
                [33.55, 33.65, 33.75, 33.97, 34.40, 34.65, 34.75, 34.84],
                color="#666666", lw=5.5, alpha=0.24, linestyle=(0, (1, 2)),
                solid_capstyle="round", zorder=4)
    nankai.text(135.55, 34.22, "Deep tremor belt (schematic)", fontsize=8.2,
                color="#444444", rotation=14, ha="center")

if shallow_tremor is not None:
    shallow_tremor_here = shallow_tremor[
        shallow_tremor.longitude.between(130.6, 139.7) &
        shallow_tremor.latitude.between(31.0, 36.1)]
    shallow_tremor_display = shallow_tremor_here.sample(
        n=min(3000, len(shallow_tremor_here)), random_state=2026)
    nankai.scatter(shallow_tremor_display.longitude,
                   shallow_tremor_display.latitude, s=5, marker="o",
                   c="#202020", alpha=0.52, linewidths=0,
                   zorder=5, rasterized=True)

if shallow_vlfe is not None:
    shallow_vlfe_here = shallow_vlfe[
        shallow_vlfe.longitude.between(130.6, 139.7) &
        shallow_vlfe.latitude.between(31.0, 36.1)]
    shallow_vlfe_display = shallow_vlfe_here.sample(
        n=min(1500, len(shallow_vlfe_here)), random_state=2026)
    nankai.scatter(shallow_vlfe_display.longitude,
                   shallow_vlfe_display.latitude, s=14, marker="D",
                   facecolors="white", edgecolors="#202020", linewidths=0.55,
                   alpha=0.85, zorder=6, rasterized=True)

if sse is not None:
    for row in sse.itertuples(index=False):
        nankai.add_patch(Ellipse((row.longitude, row.latitude),
                                 2 * row.radius_lon, 2 * row.radius_lat,
                                 facecolor=SSE_COLOR, edgecolor=SSE_COLOR,
                                 alpha=0.24, linewidth=1.2, zorder=5))
        nankai.text(row.longitude, row.latitude, row.name, fontsize=8,
                    ha="center", va="center", color=SSE_COLOR, zorder=9)
else:
    # The catalog coordinates identify source model locations, not slip contours.
    screened = yabe_sse.loc[yabe_sse.rain_flag == 0]
    nankai.scatter(screened.longitude, screened.latitude, marker="o", s=18,
                   facecolors="white", edgecolors=SSE_COLOR, linewidths=0.9,
                   alpha=1, zorder=6)
    for label, x, y in [("Bungo", 132.63, 33.23), ("Shikoku", 134.13, 33.47),
                        ("Kii", 135.85, 33.82), ("Tokai", 137.57, 34.48)]:
        nankai.text(x, y, label, fontsize=8.4, color=SSE_COLOR,
                    ha="center", va="center", fontweight="bold", zorder=10,
                    bbox={"boxstyle": "round,pad=.18", "facecolor": "white",
                          "edgecolor": SSE_COLOR, "alpha": 0.92})

# These highlighted observation locations are benchmark sites, not SSE epicenters.
nankai.scatter(gnssa_shallow_sites.longitude, gnssa_shallow_sites.latitude,
               s=78, marker="s", facecolors="#202020", edgecolors="white",
               linewidths=1.0, zorder=10)
nankai.scatter(boreholes.longitude, boreholes.latitude,
               s=105, marker="o", facecolors="white", edgecolors="#202020",
               linewidths=0.7, zorder=10.5)
nankai.scatter(boreholes.longitude, boreholes.latitude,
               s=64, marker="*", facecolors="#202020", edgecolors="none",
               linewidths=0, zorder=11)
for row, offset in zip(boreholes.itertuples(index=False), [(-6, 9), (8, -9)]):
    nankai.annotate(row.code, (row.longitude, row.latitude),
                    xytext=offset, textcoords="offset points", fontsize=7.7,
                    ha="right" if offset[0] < 0 else "left",
                    va="bottom" if offset[1] > 0 else "top", zorder=12,
                    bbox={"facecolor": "white", "edgecolor": "none",
                          "alpha": 0.85, "pad": 0.7})

nankai.text(133.7, 31.65, "Nankai Trough", fontsize=14,
            color="black", rotation=12, fontweight="bold")
nankai.text(135.9, 31.40, "Philippine Sea Plate", fontsize=14,
            color="black", rotation=0, fontweight="bold")

handles = []
for name in ("DONET1", "N-net"):
    face, edge, line, marker = station_styles[name]
    handles.append(Line2D([0], [0], marker=marker, color="none",
                          markerfacecolor=face, markeredgecolor=edge,
                          markeredgewidth=line, markersize=8,
                          label="DONET" if name == "DONET1" else name))
handles.append(Line2D([0], [0], color=SLAB_COLOR, lw=1.3,
                      label="Philippine Sea slab depth (km)"))
handles.append(Line2D([0], [0], marker="*", color="none",
                      markerfacecolor="#202020", markeredgecolor="white",
                      markeredgewidth=1.1, markersize=11,
                      label="Borehole SSE observatory"))
handles.append(Line2D([0], [0], marker="s", color="none",
                      markerfacecolor="#202020", markeredgecolor="white",
                      markeredgewidth=0.8, markersize=8,
                      label="GNSS-A SSE-signal site"))
for name, frame in (("GEONET", geonet), ("Hi-net", hinet),
                    ("K-NET", knet), ("F-net", fnet)):
    if frame is not None:
        face, edge, line, marker = station_styles[name]
        handles.append(Line2D([0], [0], marker=marker, color="none",
                              markerfacecolor=face, markeredgecolor=edge,
                              markeredgewidth=line, markersize=7,
                              label=name))
if tremor is not None:
    handles.append(Line2D([0], [0], marker=".", color="none",
                          markerfacecolor="#555555", markersize=9,
                          label="Deep tremor (2013–2020)"))
if shallow_tremor is not None:
    handles.append(Line2D([0], [0], marker="o", color="none",
                          markerfacecolor="#202020", markeredgecolor="none",
                          markersize=6,
                          label="Shallow tremor (N-net)"))
if shallow_vlfe is not None:
    handles.append(Line2D([0], [0], marker="D", color="none",
                          markerfacecolor="white", markeredgecolor="#202020",
                          markeredgewidth=0.8,
                          markersize=6, label="Shallow VLFE (2004–2021)"))
if sse is None:
    handles.append(Line2D([0], [0], marker="o", color="none",
                          markerfacecolor="white", markeredgecolor=SSE_COLOR,
                          markeredgewidth=0.9,
                          markersize=7, label="SSE candidates (2013–2020)"))
by_label = {handle.get_label(): handle for handle in handles}
# Matplotlib fills the legend by columns.
legend_order = ["DONET", "N-net", "GEONET", "Hi-net", "K-NET", "F-net",
                "Borehole SSE observatory", "GNSS-A SSE-signal site",
                "Philippine Sea slab depth (km)", "Deep tremor (2013–2020)",
                "SSE candidates (2013–2020)", "Shallow tremor (N-net)",
                "Shallow VLFE (2004–2021)"]
legend_handles = [by_label[label] for label in legend_order if label in by_label]
fig.legend(handles=legend_handles, ncol=4, loc="lower center",
           bbox_to_anchor=(0.5, 0.180), frameon=False, fontsize=8.0)
slab_reference = ("Sources: NIED, GSI; PHS slab top: MRI/JMA contours "
                  "(Baba et al., 2002; Nakajima & Hasegawa, 2007; Hirose et al., 2008).")
if bathy_image is not None:
    slab_reference += " Bathymetry: GEBCO 2026."
deep_tremor_reference = ("Deep tremor: Yano & Ide (2024), doi:10.1029/2024GL108874; "
                         "Yano et al. (2026), doi:10.1029/2025JB032806.")
sse_reference = ("SSE: Yabe et al. (2023), Supplementary Table S2, "
                 "doi:10.1186/s40623-023-01769-9.")
caption_lines = [
    slab_reference,
    deep_tremor_reference,
    sse_reference,
    "Borehole SSE observatories: Araki et al. (2017), doi:10.1126/science.aan3120; sites: IODP Expedition 332.",
    "GNSS-A SSE-signal sites: Yokota & Ishikawa (2020), doi:10.1126/sciadv.aay5786; positions: Yokota et al. (2025), doi:10.1186/s40645-025-00729-z.",
]
if shallow_tremor is not None:
    caption_lines.append("Shallow tremor: Sagae et al. (2026), Aug 2024–Sep 2025; AIST N-net catalog, doi:10.57765/2003429.")
if shallow_vlfe is not None:
    caption_lines.append("Shallow VLFE: Takemura et al. (2022a,b), Apr 2004–Mar 2021; doi:10.1029/2021JB023073, 10.1029/2022GL097979.")
reference_x = nankai.get_position().x0
for row, line in enumerate(caption_lines):
    fig.text(reference_x, 0.152 - row * 0.018, line,
             fontsize=8.0, color="#606060")
for suffix in ("png", "pdf"):
    fig.savefig(OUT / f"nankai_network_context.{suffix}", dpi=300,
                facecolor="white", bbox_inches="tight")
print(f"Saved {OUT / 'nankai_network_context.png'} and PDF")
if bathy_image is None:
    print(f"Bathymetry unavailable: place a GEBCO geographic GeoTIFF at {BATHY_FILE}")
