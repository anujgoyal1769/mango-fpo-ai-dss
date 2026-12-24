from pathlib import Path
import pandas as pd
import numpy as np

# =========================================================
# FILE PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/mango_combined_market_data.csv"

OUTPUT_DIR = ROOT / "data/processed/v2"
REPORT_DIR = ROOT / "reports/v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MANGO FPO DSS V2 - MARKET DATA VALIDATION")
print("=" * 70)

# =========================================================
# LOAD ORIGINAL DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)
df.columns = df.columns.str.strip()

original_records = len(df)

required_columns = [
    "date",
    "state",
    "district",
    "market",
    "variety",
    "min_price",
    "max_price",
    "modal_price"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nOriginal records:", original_records)

# Preserve original source row number
df["source_row"] = df.index + 2

# =========================================================
# PRESERVE ORIGINAL NAMES
# =========================================================

name_columns = [
    "state",
    "district",
    "market",
    "variety"
]

for col in name_columns:

    df[f"original_{col}"] = df[col]

    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    df[col] = df[col].replace("", pd.NA)

# =========================================================
# STANDARDIZE KNOWN STATE LABELS
# =========================================================

state_mapping = {
    "Keralam": "Kerala",
    "Chattisgarh": "Chhattisgarh",
    "NCT of Delhi": "Delhi (NCT)"
}

df["state"] = df["state"].replace(state_mapping)

# Do not automatically rename districts,
# markets or mango varieties.

# =========================================================
# VALIDATE DATE AND PRICE VALUES
# =========================================================

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
).dt.normalize()

price_columns = [
    "min_price",
    "max_price",
    "modal_price"
]

for col in price_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    df[col] = df[col].replace(
        [np.inf, -np.inf],
        np.nan
    )

today = pd.Timestamp.now().normalize()

# =========================================================
# IDENTIFY INVALID RECORDS
# =========================================================

missing_values = df[required_columns].isna().any(axis=1)

invalid_prices = (
    (df["min_price"] <= 0)
    | (df["max_price"] <= 0)
    | (df["modal_price"] <= 0)
    | (df["min_price"] > df["modal_price"])
    | (df["modal_price"] > df["max_price"])
)

future_dates = df["date"] > today

df["validation_issue"] = ""

for mask, reason in [
    (missing_values, "Missing required values"),
    (invalid_prices, "Invalid price relationship"),
    (future_dates, "Future reporting date")
]:

    df.loc[mask, "validation_issue"] += reason + "; "

invalid_mask = (
    missing_values
    | invalid_prices
    | future_dates
)

rejected = df[invalid_mask].copy()

clean = df[~invalid_mask].copy()

# =========================================================
# IDENTIFY EXACT DUPLICATE SOURCE RECORDS
# =========================================================

duplicate_columns = [
    col for col in clean.columns
    if col not in [
        "source_row",
        "validation_issue"
    ]
]

duplicate_mask = clean.duplicated(
    subset=duplicate_columns,
    keep="first"
)

duplicates = clean[duplicate_mask].copy()

duplicates["validation_issue"] = "Exact duplicate"

clean = clean[~duplicate_mask].copy()

rejected = pd.concat(
    [rejected, duplicates],
    ignore_index=True
)

if clean.empty:
    raise ValueError("No valid market records remain.")

# =========================================================
# SORT VALID DATA
# =========================================================

clean = clean.sort_values([
    "state",
    "district",
    "market",
    "variety",
    "date"
]).reset_index(drop=True)

# =========================================================
# CREATE REAL MARKET DIRECTORY
# =========================================================

market_directory = (
    clean.groupby(
        ["state", "district", "market"],
        as_index=False
    )
    .agg(
        total_records=("modal_price", "size"),
        varieties_available=("variety", "nunique"),
        first_reported_date=("date", "min"),
        latest_reported_date=("date", "max")
    )
)

market_directory["days_since_last_report"] = (
    today - market_directory["latest_reported_date"]
).dt.days

# Market names are recorded in the source dataset.
# Independent official verification is still pending.

market_directory["verification_status"] = (
    "Source recorded - official verification pending"
)

# =========================================================
# CREATE MARKET-VARIETY DIRECTORY
# =========================================================

variety_directory = (
    clean.groupby(
        ["state", "district", "market", "variety"],
        as_index=False
    )
    .agg(
        total_records=("modal_price", "size"),
        first_reported_date=("date", "min"),
        latest_reported_date=("date", "max")
    )
)

variety_directory["days_since_last_report"] = (
    today - variety_directory["latest_reported_date"]
).dt.days

# =========================================================
# CREATE STATE COVERAGE REPORT
# =========================================================

state_summary = (
    market_directory.groupby("state")
    .agg(
        districts=("district", "nunique"),
        markets=("market", "size"),
        total_records=("total_records", "sum"),
        latest_reported_date=("latest_reported_date", "max")
    )
    .reset_index()
)

# =========================================================
# RECORD NAME STANDARDIZATION
# =========================================================

name_changes = (
    clean.loc[
        clean["original_state"].ne(clean["state"]),
        ["original_state", "state"]
    ]
    .drop_duplicates()
)

# =========================================================
# SAVE ALL OUTPUT FILES
# =========================================================

clean.to_csv(
    OUTPUT_DIR / "mango_validated.csv",
    index=False
)

market_directory.to_csv(
    OUTPUT_DIR / "market_directory.csv",
    index=False
)

variety_directory.to_csv(
    OUTPUT_DIR / "market_variety_directory.csv",
    index=False
)

rejected.to_csv(
    REPORT_DIR / "rejected_records.csv",
    index=False
)

state_summary.to_csv(
    REPORT_DIR / "state_coverage.csv",
    index=False
)

name_changes.to_csv(
    REPORT_DIR / "state_name_changes.csv",
    index=False
)

# =========================================================
# VALIDATION SUMMARY
# =========================================================

latest_date = clean["date"].max()
oldest_date = clean["date"].min()

summary = {
    "original_records": original_records,
    "valid_records": len(clean),
    "rejected_records": len(rejected),
    "duplicate_records": len(duplicates),
    "states": clean["state"].nunique(),
    "districts": len(
        clean[["state", "district"]].drop_duplicates()
    ),
    "markets": len(market_directory),
    "varieties": clean["variety"].nunique(),
    "market_variety_combinations": len(variety_directory),
    "oldest_date": oldest_date.date(),
    "latest_date": latest_date.date(),
    "days_since_latest_data": (today - latest_date).days
}

pd.DataFrame([summary]).to_csv(
    REPORT_DIR / "data_validation_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("DATA VALIDATION SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key:30s}: {value}")

print("\nSTATE-WISE COVERAGE")
print(state_summary.to_string(index=False))

print("\nAll V2 output files saved successfully.")

print("\nNOTE:")
print("Internal data validation completed.")
print("Independent official market verification is pending.")

print("\nDone.")