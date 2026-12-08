"""Download and normalize public Nankai shallow tremor and VLFE catalogs.

Run: python fetch_shallow_catalogs.py
If downloads are blocked, place the two original CSVs in data/ and rerun.
"""

import csv
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd


DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "shallow_vlfe_muroto_kii": (
        "VLFE_catalog_MRT.csv",
        "https://zenodo.org/records/6377970/files/VLFE_catalog_MRT.csv?download=1",
    ),
    "shallow_vlfe_kii_east": (
        "VLFE_catalog.csv",
        "https://zenodo.org/records/5211091/files/VLFE_catalog.csv?download=1",
    ),
    "shallow_tremor": (
        "Nnet_Tremor_Catalog.csv",
        "https://aist.repo.nii.ac.jp/record/2003429/files/Nnet_Tremor_Catalog.csv",
    ),
}


def parse_positions(path):
    """Find the adjacent longitude/latitude columns in the original CSV."""
    rows = []
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if row and not row[0].lstrip().startswith("#"):
                rows.append(row)
    if not rows:
        raise ValueError(f"No CSV rows in {path}")
    width = max(map(len, rows))
    best = None
    for lon_col in range(width):
        for lat_col in range(width):
            if lon_col == lat_col:
                continue
            points = []
            for row in rows:
                try:
                    lon, lat = float(row[lon_col]), float(row[lat_col])
                except (IndexError, ValueError):
                    continue
                if 128 <= lon <= 142 and 29 <= lat <= 38:
                    points.append((lat, lon))
            score = (len(points), -abs(lon_col - lat_col))
            if best is None or score > best[0]:
                best = (score, lon_col, lat_col, points)
    if best is None or best[0][0] < 2:
        raise ValueError(f"Could not find Japan longitude/latitude columns in {path}")
    _, lon_col, lat_col, points = best
    if abs(lon_col - lat_col) != 1:
        raise ValueError(f"Ambiguous coordinate columns in {path}: {lon_col}, {lat_col}")
    frame = pd.DataFrame(points, columns=["latitude", "longitude"])
    return frame, lon_col, lat_col


def main():
    DATA.mkdir(exist_ok=True)
    vlfe_parts = []
    for layer, (filename, url) in SOURCES.items():
        source = DATA / filename
        if not source.exists():
            print(f"Downloading {url}")
            try:
                urlretrieve(url, source)
            except Exception as error:
                if source.exists():
                    source.unlink()
                print(f"Could not download {filename}: {error}")
                continue
        try:
            frame, lon_col, lat_col = parse_positions(source)
        except Exception as error:
            print(f"Could not parse {filename}: {error}")
            continue
        destination = DATA / f"{layer}.csv"
        frame.to_csv(destination, index=False)
        print(f"Wrote {len(frame):,} locations to {destination} "
              f"(source columns longitude={lon_col + 1}, latitude={lat_col + 1})")
        if layer.startswith("shallow_vlfe_"):
            frame["source_catalog"] = layer
            vlfe_parts.append(frame)
    if vlfe_parts:
        combined = pd.concat(vlfe_parts, ignore_index=True)
        destination = DATA / "shallow_vlfe.csv"
        combined.to_csv(destination, index=False)
        print(f"Wrote {len(combined):,} VLFE locations to {destination}")


if __name__ == "__main__":
    main()
