"""
Download Sentinel-3 OLCI L1B data of the IJsselmeer for many dates
and turn each date into a table (one row per pixel).

What it does:
  1. Searches the Copernicus catalogue for every Sentinel-3 OLCI image
     over the IJsselmeer in the chosen years and months.
  2. For each date, downloads ONLY the IJsselmeer area (all 21 bands,
     reflectance, same as the Copernicus Browser "Analytical" download).
  3. Removes no-data pixels and cloudy pixels (B17 / 865 nm threshold).
  4. Saves one CSV per date in the output folder, with longitude,
     latitude and all bands.

Before running:
  pip install sentinelhub pandas numpy
  Make an OAuth client in your Copernicus Data Space account
  (dashboard -> User settings -> OAuth clients) and paste the
  client ID and secret below.
"""

import json
import os
from datetime import date

import numpy as np
import pandas as pd
from sentinelhub import (
    CRS, BBox, DataCollection, Geometry, MimeType, MosaickingOrder,
    SentinelHubCatalog, SentinelHubRequest, SHConfig, bbox_to_dimensions,
)

# ---------------------------------------------------------------
# SETTINGS - change these
# ---------------------------------------------------------------
CLIENT_ID = "paste-your-client-id-here"
CLIENT_SECRET = "paste-your-client-secret-here"

YEARS = range(2025, 2026)          # 2025 only (proof of concept)
MONTHS = range(1, 13)              # January to December
RESOLUTION_M = 300                 # Sentinel-3 OLCI native pixel size
CLOUD_B17 = 0.05                   # B17 above this = cloud / haze / land
MIN_CLEAR_FRACTION = 0.5           # skip dates with less clear water than this
OUTPUT_FOLDER = "ijsselmeer_s3_tables"

# Optional: your own outline from the Copernicus Browser.
# In the browser, click the "copy" icon (top left of the area toolbar)
# and save it as ijsselmeer.geojson next to this script.
# If the file is not there, a simple box around the lake is used.
GEOJSON_FILE = "ijsselmeer.geojson"
FALLBACK_BOX = (5.0, 52.5, 5.8, 53.1)   # west, south, east, north

# ---------------------------------------------------------------
# Connection to Copernicus Data Space
# ---------------------------------------------------------------
config = SHConfig()
config.sh_client_id = CLIENT_ID
config.sh_client_secret = CLIENT_SECRET
config.sh_base_url = "https://sh.dataspace.copernicus.eu"
config.sh_token_url = ("https://identity.dataspace.copernicus.eu/auth/realms/"
                       "CDSE/protocol/openid-connect/token")

S3_OLCI = DataCollection.SENTINEL3_OLCI.define_from(
    "s3olci_cdse", service_url=config.sh_base_url)

BANDS = [f"B{i:02d}" for i in range(1, 22)]

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: %s.concat(["dataMask"]) }],
    output: { bands: 22, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [%s, s.dataMask];
}
""" % (json.dumps(BANDS), ", ".join(f"s.{b}" for b in BANDS))


def load_area():
    """Return (geometry or None, bbox) for the IJsselmeer."""
    if os.path.exists(GEOJSON_FILE):
        with open(GEOJSON_FILE) as f:
            gj = json.load(f)
        if gj.get("type") == "FeatureCollection":
            gj = gj["features"][0]["geometry"]
        elif gj.get("type") == "Feature":
            gj = gj["geometry"]
        geom = Geometry(gj, CRS.WGS84)
        return geom, geom.bbox
    return None, BBox(FALLBACK_BOX, crs=CRS.WGS84)


def find_dates(bbox):
    """All dates with a Sentinel-3 OLCI image over the area."""
    catalog = SentinelHubCatalog(config=config)
    dates = set()
    for year in YEARS:
        for month in MONTHS:
            start = date(year, month, 1)
            end = date(year + (month == 12), month % 12 + 1, 1)
            results = catalog.search(S3_OLCI, bbox=bbox,
                                     time=(start.isoformat(), end.isoformat()),
                                     fields={"include": ["properties.datetime"],
                                             "exclude": []})
            for item in results:
                dates.add(item["properties"]["datetime"][:10])
    return sorted(dates)


def download_date(day, geometry, bbox, size):
    """Download all bands for one day, clipped to the area."""
    request = SentinelHubRequest(
        evalscript=EVALSCRIPT,
        input_data=[SentinelHubRequest.input_data(
            data_collection=S3_OLCI,
            time_interval=(day, day),
            mosaicking_order=MosaickingOrder.MOST_RECENT,
        )],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        geometry=geometry,
        bbox=None if geometry is not None else bbox,
        size=size,
        config=config,
    )
    return request.get_data()[0]          # array: height x width x 22


def to_table(day, data, bbox):
    """Turn one image into a table with one row per clear water pixel."""
    height, width, _ = data.shape
    west, south, east, north = bbox.lower_left[0], bbox.lower_left[1], \
        bbox.upper_right[0], bbox.upper_right[1]
    lon = west + (np.arange(width) + 0.5) * (east - west) / width
    lat = north - (np.arange(height) + 0.5) * (north - south) / height
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    table = pd.DataFrame(data.reshape(-1, 22), columns=BANDS + ["dataMask"])
    table.insert(0, "date", day)
    table.insert(1, "longitude", lon_grid.ravel())
    table.insert(2, "latitude", lat_grid.ravel())

    inside = table["dataMask"] == 1
    clear = inside & (table["B17"] < CLOUD_B17)
    clear_fraction = clear.sum() / max(inside.sum(), 1)

    table = table[clear].drop(columns="dataMask")
    return table, clear_fraction


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    geometry, bbox = load_area()
    size = bbox_to_dimensions(bbox, resolution=RESOLUTION_M)
    print(f"Area size: {size[0]} x {size[1]} pixels")

    dates = find_dates(bbox)
    print(f"Found {len(dates)} dates with Sentinel-3 images")

    for day in dates:
        out_file = os.path.join(OUTPUT_FOLDER, f"ijsselmeer_{day}.csv")
        if os.path.exists(out_file):
            continue                       # already done, skip
        try:
            data = download_date(day, geometry, bbox, size)
            table, clear_fraction = to_table(day, data, bbox)
        except Exception as error:         # keep going if one date fails
            print(f"{day}: failed ({error})")
            continue
        if clear_fraction < MIN_CLEAR_FRACTION:
            print(f"{day}: skipped, only {clear_fraction:.0%} clear water")
            continue
        table.to_csv(out_file, index=False)
        print(f"{day}: saved {len(table)} pixels ({clear_fraction:.0%} clear)")


if __name__ == "__main__":
    main()
