"""Fetch GEONET locations from GSI's official control-point GeoJSON tiles.

Run: python fetch_geonet_stations.py
The zoom-7 tiles contain electronic reference points throughout Japan.
This is a site-location inventory, not a record of daily GNSS availability.
"""

import math
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "geonet_stations.csv"
URL = "https://cyberjapandata.gsi.go.jp/xyz/cp/7/{x}/{y}.geojson"
BOUNDS = (128.0, 148.0, 29.5, 46.0)  # Same bounds as the overview panel.


def tile(lon, lat):
    n = 2**7
    x = math.floor((lon + 180) / 360 * n)
    y = math.floor((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def pick(properties, *names):
    for name in names:
        if name in properties:
            return properties[name]
    return None


def main():
    west, east, south, north = BOUNDS
    x0, y0 = tile(west, north)
    x1, y1 = tile(east, south)
    rows = []
    with requests.Session() as session:
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                response = session.get(URL.format(x=x, y=y), timeout=30)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                for feature in response.json().get("features", []):
                    if feature.get("geometry", {}).get("type") != "Point":
                        continue
                    properties = feature.get("properties", {})
                    kind = str(pick(properties, "基準点種別", "type", "種別", "classification") or "")
                    if "電子基準点" not in kind:
                        continue
                    lon, lat = feature["geometry"]["coordinates"][:2]
                    if not (west <= lon <= east and south <= lat <= north):
                        continue
                    rows.append({
                        "code": pick(properties, "基準点コード", "code", "id"),
                        "name": pick(properties, "点名", "name"),
                        "latitude": lat,
                        "longitude": lon,
                    })
    if not rows:
        raise RuntimeError("No GEONET points found. Inspect GSI tile properties before writing CSV.")
    frame = pd.DataFrame(rows).drop_duplicates(subset=["latitude", "longitude"])
    frame.sort_values(["longitude", "latitude"]).to_csv(OUT, index=False)
    print(f"Wrote {len(frame)} official GEONET locations to {OUT}")


if __name__ == "__main__":
    main()
