"""
Step 1 of 2: preprocessing.
Downloads Sentinel-3 OLCI L1B data of the IJsselmeer and turns it into
the features the Isolation Forest uses.

What it does:
  1. Searches the Copernicus catalogue for every Sentinel-3 OLCI image
     over the IJsselmeer in the chosen years and months.
  2. For each date, downloads ONLY the IJsselmeer area (all 21 bands,
     reflectance, same as the Copernicus Browser "Analytical" download).
  3. Removes no-data pixels and cloudy pixels (B17 / 865 nm threshold)
     and skips days with less than 10% clear water (DOWNLOAD_MIN_CLEAR).
  4. Saves one CSV per date in ijsselmeer_s3_tables/.
     Steps 1-4 only run when DOWNLOAD = True; after the first download
     set it to False so the script only uses the CSVs already saved.
  5. Combines all CSVs into one table and gives every pixel a fixed position.
  6. Removes the shore buffer (pixels that mix land and water).
  6b. Skips dates where less than MIN_CLEAR_FRACTION of the WHOLE lake is clear
      (used for the cloud % test: 10 / 30 / 50 / 70 / 90%).
  7. Makes the features:
       - dip_pct      : how deep the 620 nm dip is, as a % of the expected value
       - dip_vs_normal: the dip compared to that same pixel's normal (its median
                        over the whole year), so every pixel is compared with itself
       - peak709_pct  : the 709 nm peak (B11), which rises when there is a lot of algae
  8. Saves everything in features/ijsselmeer_features.csv.
     The model script (isolation_forest_model.py) reads that file.
"""

import glob
import json
import os
from datetime import date

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# SETTINGS - change these
# ---------------------------------------------------------------
YEARS = range(2017, 2026)          # 2017 till 2025 because full year dates
MONTHS = range(1, 13)              # January to December
RESOLUTION_M = 300                 # Sentinel-3 OLCI native pixel size
CLOUD_B17 = 0.05                   # B17 above this = cloud / haze / land
SHORE_BUFFER = 1                   # pixels removed along the shore (mixed land/water) 1 stands for 300

DOWNLOAD = False                   # NEW: True = download new dates (slow, only needed once); False = only use the CSVs you already have
DOWNLOAD_MIN_CLEAR = 0.1           # NEW: download and save every day with at least 10% clear (lowest test level)
MIN_CLEAR_FRACTION = 0.5           # CHANGED: test 0.1 / 0.3 / 0.5 / 0.7 / 0.9 - share of the WHOLE lake that must be clear

DOWNLOAD_FOLDER = "ijsselmeer_s3_tables"    # one CSV per date
FEATURES_FILE = os.path.join("features", "ijsselmeer_features.csv")

# my outline from the Copernicus Browser.
GEOJSON_FILE = "ijsselmeer.geojson"
FALLBACK_BOX = (5.0, 52.5, 5.8, 53.1)   # west, south, east, north

BANDS = [f"B{i:02d}" for i in range(1, 22)]

# Columns saved in the features file (what the model script needs)
KEEP_COLUMNS = ["date", "longitude", "latitude", "row", "col", "pixel",
                "B07", "B17", "dip_pct", "dip_vs_normal", "peak709_pct"]


# ===============================================================
# PART A: DOWNLOADING (steps 1-4)
# ===============================================================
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


def load_credentials():
    """Read CLIENT_ID and CLIENT_SECRET from credentials.py, or None if missing."""
    try:
        from credentials import CLIENT_ID, CLIENT_SECRET
    except ImportError:
        return None
    if "paste-your" in CLIENT_ID or "paste-your" in CLIENT_SECRET:
        return None
    return CLIENT_ID, CLIENT_SECRET


def connect(client_id, client_secret):
    """Connection to Copernicus Data Space."""
    from sentinelhub import DataCollection, SHConfig
    config = SHConfig()
    config.sh_client_id = client_id
    config.sh_client_secret = client_secret
    config.sh_base_url = "https://sh.dataspace.copernicus.eu"
    config.sh_token_url = ("https://identity.dataspace.copernicus.eu/auth/realms/"
                           "CDSE/protocol/openid-connect/token")
    s3_olci = DataCollection.SENTINEL3_OLCI.define_from(
        "s3olci_cdse", service_url=config.sh_base_url)
    return config, s3_olci


def load_area():
    """Return (geometry or None, bbox) for the IJsselmeer."""
    from sentinelhub import CRS, BBox, Geometry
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


def find_dates(bbox, config, s3_olci):
    """All dates with a Sentinel-3 OLCI image over the area."""
    from sentinelhub import SentinelHubCatalog
    catalog = SentinelHubCatalog(config=config)
    dates = set()
    for year in YEARS:
        for month in MONTHS:
            start = date(year, month, 1)
            end = date(year + (month == 12), month % 12 + 1, 1)
            results = catalog.search(s3_olci, bbox=bbox,
                                     time=(start.isoformat(), end.isoformat()),
                                     fields={"include": ["properties.datetime"],
                                             "exclude": []})
            for item in results:
                dates.add(item["properties"]["datetime"][:10])
    # the search for December also finds 1 January of the next year: leave it out
    return sorted(d for d in dates if int(d[:4]) in YEARS)


def download_date(day, geometry, bbox, size, config, s3_olci):
    """Download all bands for one day, clipped to the area."""
    from sentinelhub import MimeType, MosaickingOrder, SentinelHubRequest
    request = SentinelHubRequest(
        evalscript=EVALSCRIPT,
        input_data=[SentinelHubRequest.input_data(
            data_collection=s3_olci,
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

    inside = table["dataMask"] == 1                    # step 3: no-data pixels
    clear = inside & (table["B17"] < CLOUD_B17)        # step 3: cloudy pixels
    clear_fraction = clear.sum() / max(inside.sum(), 1)

    table = table[clear].drop(columns="dataMask")
    return table, clear_fraction


def download_all():
    """Steps 1-4: download every date that is not downloaded yet."""
    credentials = load_credentials()
    if credentials is None:
        print("No credentials.py found: skipping the download, "
              f"using the CSVs already in '{DOWNLOAD_FOLDER}'")
        return
    from sentinelhub import bbox_to_dimensions

    config, s3_olci = connect(*credentials)
    os.makedirs(DOWNLOAD_FOLDER, exist_ok=True)
    geometry, bbox = load_area()
    print("Using", "your outline" if geometry is not None else "FALLBACK_BOX")
    size = bbox_to_dimensions(bbox, resolution=RESOLUTION_M)
    print(f"Area size: {size[0]} x {size[1]} pixels")

    dates = find_dates(bbox, config, s3_olci)
    print(f"Found {len(dates)} dates with Sentinel-3 images")

    for day in dates:
        out_file = os.path.join(DOWNLOAD_FOLDER, f"ijsselmeer_{day}.csv")
        if os.path.exists(out_file):
            continue                       # already done, skip
        try:
            data = download_date(day, geometry, bbox, size, config, s3_olci)
            table, clear_fraction = to_table(day, data, bbox)
        except Exception as error:         # keep going if one date fails
            print(f"{day}: failed ({error})")
            continue
        if clear_fraction < DOWNLOAD_MIN_CLEAR:
            print(f"{day}: skipped, only {clear_fraction:.0%} clear water")
            continue
        table.to_csv(out_file, index=False)
        print(f"{day}: saved {len(table)} pixels ({clear_fraction:.0%} clear)")


# ===============================================================
# PART B: FROM CSVs TO FEATURES (steps 5-8) this part was previously in the modeling doc
# ===============================================================
def load_data():
    """Step 5a: read all date CSVs into one table."""
    files = sorted(glob.glob(os.path.join(DOWNLOAD_FOLDER, "ijsselmeer_*.csv")))
    if not files:
        raise SystemExit(f"No CSV files found in '{DOWNLOAD_FOLDER}'")
    data = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    print(f"Loaded {len(files)} dates, {len(data):,} pixels")
    return data


def add_pixel_id(data):
    """Step 5b: give every lake pixel a fixed row/column, so it can be followed over time."""
    lons = np.sort(data["longitude"].round(6).unique())
    lats = np.sort(data["latitude"].round(6).unique())[::-1]
    data["col"] = np.searchsorted(lons, data["longitude"].round(6))
    data["row"] = np.searchsorted(-lats, -data["latitude"].round(6))
    data["pixel"] = data["row"] * len(lons) + data["col"]
    return data, len(lats), len(lons)


def remove_shore(data, n_rows, n_cols):
    """Step 6: remove pixels next to land: they mix land and water."""
    lake = np.zeros((n_rows, n_cols), bool)
    lake[data["row"], data["col"]] = True
    inner = lake.copy()
    for _ in range(SHORE_BUFFER):
        shrunk = inner.copy()
        shrunk[1:, :] &= inner[:-1, :]
        shrunk[:-1, :] &= inner[1:, :]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        inner = shrunk
    keep = inner[data["row"], data["col"]]
    print(f"Shore buffer removed {(~keep).sum():,} pixels, {keep.sum():,} left")
    return data[keep].copy()

def remove_cloudy_dates(data):                                             # NEW
    """Step 6b: skip dates where too little of the WHOLE lake is clear."""
    lake_pixels = data["pixel"].nunique()                                  # all lake pixels (about 9,600)
    share = data.groupby("date")["pixel"].transform("size") / lake_pixels  # clear pixels that day / whole lake
    keep = share >= MIN_CLEAR_FRACTION
    print(f"{data.loc[keep, 'date'].nunique()} of {data['date'].nunique()} dates have at least "
          f"{MIN_CLEAR_FRACTION:.0%} of the lake clear")
    return data[keep].copy()

def make_features(data):
    """Step 7: turn the bands into the features the model uses."""
    # 620 nm dip as a % of the expected value (line between 560 and 665 nm)
    expected_620 = data["B06"] + (data["B08"] - data["B06"]) * (620 - 560) / (665 - 560)
    data["dip_pct"] = (expected_620 - data["B07"]) / expected_620 * 100

    # same dip compared to this pixel's own normal over the year
    data["dip_vs_normal"] = data["dip_pct"] - data.groupby("pixel")["dip_pct"].transform("median")

    # 709 nm peak above the line between 665 (B08) and 754 nm (B12), as a %
    expected_709 = data["B08"] + (data["B12"] - data["B08"]) * (709 - 665) / (754 - 665)
    data["peak709_pct"] = (data["B11"] - expected_709) / expected_709 * 100
    return data


def build_features():
    """Steps 5-8: combine the CSVs, remove the shore, make and save the features."""
    data = load_data()
    data, n_rows, n_cols = add_pixel_id(data)
    data = remove_shore(data, n_rows, n_cols)
    data = remove_cloudy_dates(data)          # NEW: step 6b, count against the whole lake
    data = make_features(data)

    os.makedirs(os.path.dirname(FEATURES_FILE), exist_ok=True)
    data[KEEP_COLUMNS].to_csv(FEATURES_FILE, index=False)
    print(f"Saved {len(data):,} pixel measurements with features to '{FEATURES_FILE}'")


def main():
    if DOWNLOAD:
        download_all()
    build_features()


if __name__ == "__main__":
    main()
