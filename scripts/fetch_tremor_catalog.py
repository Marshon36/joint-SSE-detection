#!/usr/bin/env python
# -*- coding=utf8 -*-
# Date: 2026-11-24 21:14:15
# LastEditTime: 2026-11-30 23:08:01
# Author: Marshon

"""Download and normalize the public Yano et al. Nankai deep-tremor catalog.

Requires outbound HTTPS. Run: python fetch_tremor_catalog.py
The original Zenodo file and a normalized 2013–2020 subset are saved in data/.
"""

import hashlib
import re
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
RAW = DATA / "yano_nankai_tremor_original.csv"
OUT = DATA / "tremor.csv"
URL = "https://zenodo.org/records/16995603/files/DataSetS1.csv?download=1"
MD5 = "b87900217eff5bcb4787ec15516fc924"


def download():
    if not RAW.exists():
        with requests.get(URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with RAW.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
    digest = hashlib.md5(RAW.read_bytes()).hexdigest()
    if digest != MD5:
        raise ValueError(f"Catalog checksum differs from Zenodo: {digest}")


def normalize():
    with RAW.open(encoding="utf-8-sig") as handle:
        first = handle.readline()
    separator = "," if "," in first else r"\s+"
    skiprows = 1 if re.search(r"[A-Za-z]", first) and not first.lstrip().startswith("#") else 0
    table = pd.read_csv(RAW, sep=separator, comment="#", header=None,
                        skiprows=skiprows,
                        engine="python" if separator == r"\s+" else "c")
    # Zenodo description lists year, month, day, hour, minute, second,
    # latitude, longitude, depth, ... in that order. A header row is dropped.
    if table.shape[1] < 8:
        raise ValueError(f"Expected at least 8 catalog columns; found {table.shape[1]}")
    columns = table.iloc[:, :8].copy()
    columns.columns = ["year", "month", "day", "hour", "minute", "second",
                       "latitude", "longitude"]
    for name in columns:
        columns[name] = pd.to_numeric(columns[name], errors="coerce")
    columns = columns.dropna(subset=["year", "latitude", "longitude"])
    columns = columns[columns.year.between(2013, 2020)]
    columns = columns[columns.latitude.between(30, 37) &
                      columns.longitude.between(130, 140)]
    columns.to_csv(OUT, index=False)
    print(f"Wrote {len(columns):,} tremor events to {OUT}")


if __name__ == "__main__":
    download()
    normalize()
