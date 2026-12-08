"""Normalize official NIED Hi-net, F-net, and K-NET station lists.

Run: python fetch_nied_land_stations.py

Hi-net/F-net use NIED's public station CSV. K-NET's station list is downloaded
from https://www.kyoshin.bosai.go.jp/en/stationlist/ as a CSV; save it under
data/ with its original stationlist_knet_*.csv filename before running this.
"""

import csv
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd


DATA = Path(__file__).resolve().parent / "data"
HINET_URL = "https://www.hinet.bosai.go.jp/st_info/detail/dlDialogue.php?f=CSV"
HINET_RAW = DATA / "nied_hinet_fnet_original.csv"


def read_rows(path):
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        lines = stream.readlines()
    for start, line in enumerate(lines[:30]):
        lower = line.lower()
        if "latitude" in lower and "longitude" in lower:
            return list(csv.DictReader(lines[start:]))
    raise ValueError(f"No latitude/longitude header found in {path}")


def column(row, *names):
    normalized = {"".join(ch for ch in key.lower() if ch.isalnum()): key
                  for key in row if key is not None}
    for name in names:
        key = normalized.get("".join(ch for ch in name.lower() if ch.isalnum()))
        if key is not None:
            return row[key]
    raise KeyError(f"None of {names} found; columns are {list(row)}")


def write_stations(rows, path):
    frame = pd.DataFrame(rows, columns=["code", "latitude", "longitude"])
    if frame.empty:
        raise ValueError(f"No station coordinates for {path}")
    frame["latitude"] = pd.to_numeric(frame.latitude, errors="coerce")
    frame["longitude"] = pd.to_numeric(frame.longitude, errors="coerce")
    frame = frame[frame.latitude.between(20, 47) &
                  frame.longitude.between(122, 154)]
    frame = frame.drop_duplicates(subset="code").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No Japanese station coordinates for {path}")
    frame.to_csv(path, index=False)
    print(f"Wrote {len(frame):,} stations to {path}")


def hinet_fnet():
    if not HINET_RAW.exists():
        try:
            print(f"Downloading {HINET_URL}")
            urlretrieve(HINET_URL, HINET_RAW)
        except Exception as error:
            if HINET_RAW.exists():
                HINET_RAW.unlink()
            print(f"Hi-net/F-net download failed: {error}")
            return
    rows = read_rows(HINET_RAW)
    for net_id, name in (("0101", "hinet"), ("0103", "fnet")):
        selected = []
        for row in rows:
            code = (column(row, "organization_id").strip("' \t") +
                    column(row, "network_id").strip("' \t"))
            if code != net_id or column(row, "repeal_station(1 = repeal)").strip() == "1":
                continue
            selected.append({
                "code": column(row, "station_cd").strip(),
                "latitude": column(row, "latitude"),
                "longitude": column(row, "longitude"),
            })
        write_stations(selected, DATA / f"{name}_stations.csv")


def knet():
    candidates = sorted(DATA.glob("stationlist_knet_*.csv"))
    candidates += sorted(DATA.glob("knet_stationlist.csv"))
    if not candidates:
        print("K-NET CSV absent; download 'K-NET' station list from "
              "https://www.kyoshin.bosai.go.jp/en/stationlist/ into data/")
        return
    source = candidates[-1]
    selected = []
    try:
        rows = read_rows(source)
    except ValueError:
        # The official downloadable stationlist_knet_*.csv has no header.
        with source.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            for row in csv.reader(stream):
                if len(row) >= 5 and row[0].strip() == "K-NET":
                    selected.append({"code": row[1].strip(),
                                     "latitude": row[3], "longitude": row[4]})
    else:
        for row in rows:
            selected.append({
                "code": column(row, "Station Code", "station_cd", "code").strip(),
                "latitude": column(row, "Latitude[deg]", "latitude", "lat"),
                "longitude": column(row, "Longitude[deg]", "longitude", "lon"),
            })
    write_stations(selected, DATA / "knet_stations.csv")


def main():
    DATA.mkdir(exist_ok=True)
    hinet_fnet()
    knet()


if __name__ == "__main__":
    main()
