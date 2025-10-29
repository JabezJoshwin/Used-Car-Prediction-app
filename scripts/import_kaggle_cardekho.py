"""Import and normalize the CarDekho Kaggle dataset into this project's format.

Usage:
  python scripts/import_kaggle_cardekho.py --input /path/to/Car\ details\ v3.csv

If no input path is given, the script will look for common filenames under `data/`.

The script will:
 - read the CSV and detect common column names
 - extract `brand` and `model` from the `name` column when present
 - coerce numeric fields and strip unit suffixes (e.g., 'bhp', 'cc')
 - save the cleaned dataset to `data/cleaned_cars.csv`
 - merge discovered brands/models into `brand_models.json`
"""
from pathlib import Path
import argparse
import json
import re
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CLEANED_PATH = DATA_DIR / "cleaned_cars.csv"
BRAND_MODELS = ROOT / "brand_models.json"


COMMON_FILENAMES = [
    "Car details v3.csv",
    "car data.csv",
    "car_data.csv",
    "cardekho.csv",
    "cardekho_dataset.csv",
    "vehicle-dataset-from-cardekho.csv",
    "cars.csv",
]


def find_input_file() -> Path | None:
    for name in COMMON_FILENAMES:
        p = DATA_DIR / name
        if p.exists():
            return p
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # normalized column map: map simplified column keys to actual column names
    def normalize(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

    cols = {normalize(c): c for c in df.columns}

    def get(col_names):
        for name in col_names:
            key = normalize(name)
            if key in cols:
                return cols[key]
        return None

    # possible column names in various datasets
    name_col = get(["name", "car_name", "Name"])
    year_col = get(["year", "Year"])
    price_col = get(["selling_price", "sellingprice", "selling price", "Selling_Price", "price"])
    km_col = get(["km_driven", "kms_driven", "kilometers", "kilometer", "km", "Kms_Driven"])
    fuel_col = get(["fuel", "fuel_type", "Fuel_Type", "fuel type"])
    seller_col = get(["seller_type", "seller"])
    trans_col = get(["transmission", "transmission_type"])
    owner_col = get(["owner", "owner_type"])
    mileage_col = get(["mileage", "Mileage"])
    engine_col = get(["engine", "Engine"])
    power_col = get(["max_power", "power", "max_power(bhp)", "max power"])

    out = pd.DataFrame()

    # if name column exists, split into brand/model
    if name_col:
        names = df[name_col].astype(str).str.strip()

        # brand = first token before space; model = rest (reasonable heuristic)
        out["brand"] = names.str.split().str[0].str.replace(r"[^A-Za-z0-9\-]$", "", regex=True)
        out["model"] = names.str.split().apply(lambda x: " ".join(x[1:]) if len(x) > 1 else "")
    else:
        # if brand/model already present
        brand_col = get(["brand", "make"])
        model_col = get(["model", "variant"])
        if brand_col:
            out["brand"] = df[brand_col].astype(str).str.strip()
        if model_col:
            out["model"] = df[model_col].astype(str).str.strip()

    # year and price
    if year_col:
        out["year"] = pd.to_numeric(df[year_col], errors="coerce")
    if price_col:
        out["selling_price"] = pd.to_numeric(df[price_col], errors="coerce")

    # km driven
    if km_col:
        out["km_driven"] = pd.to_numeric(df[km_col], errors="coerce")

    # fuel, seller, transmission, owner
    if fuel_col:
        out["fuel_type"] = df[fuel_col].astype(str).str.strip()
    if seller_col:
        out["seller_type"] = df[seller_col].astype(str).str.strip()
    if trans_col:
        out["transmission"] = df[trans_col].astype(str).str.strip()
    if owner_col:
        # owner in the Kaggle set is like 'First', 'Second' etc. Map to ordinals when possible
        owner_raw = df[owner_col].astype(str).str.strip()
        def map_owner(o: str):
            if pd.isna(o):
                return pd.NA
            o = str(o).strip().lower()
            if o == "first" or o.startswith("1") or o == "1st":
                return 1
            if o == "second" or o.startswith("2") or o == "2nd":
                return 2
            if o == "third" or o.startswith("3") or o == "3rd":
                return 3
            if o == "fourth" or o.startswith("4"):
                return 4
            if o == "fifth" or o.startswith("5"):
                return 5
            # fallback: try to parse integer
            try:
                return int(re.sub(r"[^0-9]", "", o))
            except Exception:
                return pd.NA

        out["owner"] = owner_raw.map(map_owner)

    # mileage / engine / power: strip units and coerce
    def strip_unit(s: pd.Series) -> pd.Series:
        if s is None:
            return None
        s = s.astype(str).str.replace(r"[^0-9\.]+", "", regex=True)
        return pd.to_numeric(s, errors="coerce")

    if mileage_col:
        out["mileage"] = strip_unit(df[mileage_col])
    if engine_col:
        out["engine"] = strip_unit(df[engine_col])
    if power_col:
        out["max_power"] = strip_unit(df[power_col])

    # keep only expected columns (fill missing ones with NaN)
    expected = [
        "brand",
        "model",
        "year",
        "km_driven",
        "mileage",
        "engine",
        "max_power",
        "owner",
        "fuel_type",
        "transmission",
        "seller_type",
        "selling_price",
    ]

    for c in expected:
        if c not in out.columns:
            out[c] = pd.NA

    # reorder
    out = out[expected]
    return out


def merge_brand_models(out_df: pd.DataFrame, json_path: Path):
    # load existing
    try:
        existing = json.loads(json_path.read_text())
    except Exception:
        existing = {}

    # build map from out_df
    mapping = {}
    for _, row in out_df[['brand', 'model']].dropna().iterrows():
        brand = str(row['brand']).strip()
        model = str(row['model']).strip()
        if not brand:
            continue
        if brand not in mapping:
            mapping[brand] = set()
        if model:
            mapping[brand].add(model)

    # merge
    for b, models in mapping.items():
        exist_models = set(existing.get(b, []))
        merged = sorted(exist_models.union(models))
        existing[b] = merged

    # write back
    json_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False))
    print(f"Updated {json_path} with {len(mapping)} brands found.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Import CarDekho CSV into project format and update brand models")
    p.add_argument("--input", "-i", help="Path to Kaggle CSV file. If omitted, will search common names under data/.", default=None)
    args = p.parse_args(argv)

    input_path = None
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Input file {input_path} not found.")
            sys.exit(1)
    else:
        input_path = find_input_file()
        if input_path is None:
            print("No input provided and no common filename found under data/. Place the Kaggle CSV in data/ or provide --input path.")
            sys.exit(1)

    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)

    out = normalize_columns(df)

    # drop rows without price or brand
    before = len(out)
    out = out.dropna(subset=["selling_price", "brand"]).reset_index(drop=True)
    after = len(out)
    print(f"Read {before} rows, kept {after} rows with price and brand.")

    # ensure data dir
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(CLEANED_PATH, index=False)
    print(f"Saved cleaned data to {CLEANED_PATH}")

    # update brand_models.json
    merge_brand_models(out, BRAND_MODELS)


if __name__ == "__main__":
    main()
