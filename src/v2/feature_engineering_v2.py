from pathlib import Path
import pandas as pd

# =========================================================
# PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/v2/mango_validated.csv"

OUTPUT_DIR = ROOT / "data/processed/v2"
REPORT_DIR = ROOT / "reports/v2"

HORIZONS = [1, 3, 5, 7]

# Provisional maximum gap between observations
MAX_GAP_DAYS = 7

KEYS = [
    "state",
    "district",
    "market",
    "variety"
]

print("=" * 70)
print("MANGO FPO DSS - V2 FEATURE ENGINEERING")
print("=" * 70)

# =========================================================
# LOAD VALIDATED DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

print("\nInput records:", len(df))

# =========================================================
# DAILY PRICE AGGREGATION
# =========================================================

daily = (
    df.groupby(
        KEYS + ["date"],
        as_index=False
    )
    .agg(
        min_price=("min_price", "mean"),
        max_price=("max_price", "mean"),
        modal_price=("modal_price", "mean")
    )
)

daily = daily.sort_values(
    KEYS + ["date"]
).reset_index(drop=True)

print("Daily observations:", len(daily))

# =========================================================
# DETECT REPORTING GAPS
# =========================================================

group = daily.groupby(KEYS)

daily["previous_date"] = (
    group["date"].shift(1)
)

daily["gap_days"] = (
    daily["date"] - daily["previous_date"]
).dt.days

daily["new_segment"] = (
    daily["gap_days"].isna()
    | (daily["gap_days"] > MAX_GAP_DAYS)
).astype(int)

daily["segment_id"] = (
    daily.groupby(KEYS)["new_segment"]
    .cumsum()
)

# Historical features cannot cross segments

segment_keys = KEYS + ["segment_id"]

group = daily.groupby(segment_keys)

# =========================================================
# CALENDAR FEATURES
# =========================================================

daily["year"] = daily["date"].dt.year
daily["month"] = daily["date"].dt.month
daily["day"] = daily["date"].dt.day

daily["day_of_year"] = (
    daily["date"].dt.dayofyear
)

daily["day_of_week"] = (
    daily["date"].dt.dayofweek
)

daily["week_of_year"] = (
    daily["date"].dt.isocalendar().week.astype(int)
)

# =========================================================
# LAG PRICE FEATURES
# =========================================================

for lag in [1, 3, 7]:

    daily[f"lag_{lag}_price"] = (
        group["modal_price"].shift(lag)
    )

    lag_date = group["date"].shift(lag)

    daily[f"lag_{lag}_age_days"] = (
        daily["date"] - lag_date
    ).dt.days

# =========================================================
# PRICE CHANGE FEATURES
# =========================================================

daily["price_change_1"] = (
    daily["modal_price"]
    - daily["lag_1_price"]
)

daily["price_change_3"] = (
    daily["modal_price"]
    - daily["lag_3_price"]
)

# =========================================================
# HISTORICAL ROLLING FEATURES
# =========================================================

for window in [3, 7]:

    daily[f"rolling_mean_{window}"] = (
        group["modal_price"]
        .transform(
            lambda x:
            x.shift(1).rolling(window).mean()
        )
    )

daily["rolling_std_7"] = (
    group["modal_price"]
    .transform(
        lambda x:
        x.shift(1).rolling(7).std()
    )
)

# =========================================================
# MODEL FEATURES
# =========================================================

numeric_features = [
    "min_price",
    "max_price",
    "modal_price",
    "lag_1_price",
    "lag_3_price",
    "lag_7_price",
    "lag_1_age_days",
    "lag_3_age_days",
    "lag_7_age_days",
    "price_change_1",
    "price_change_3",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_std_7",
    "year",
    "month",
    "day",
    "day_of_year",
    "day_of_week",
    "week_of_year"
]

categorical_features = KEYS

all_features = (
    numeric_features + categorical_features
)

# =========================================================
# KEEP OBSERVATIONS WITH SUFFICIENT HISTORY
# =========================================================

features = daily.dropna(
    subset=all_features
).copy()

features = features[
    ["date", "segment_id"] + all_features
].copy()

print("\nUsable feature records:", len(features))
print("Number of input features:", len(all_features))

features.to_csv(
    OUTPUT_DIR / "mango_features_v2.csv",
    index=False
)

# =========================================================
# CREATE ACTUAL FUTURE PRICE LOOKUP
# =========================================================

price_lookup = daily[
    KEYS + [
        "segment_id",
        "date",
        "modal_price"
    ]
].copy()

price_lookup = price_lookup.rename(
    columns={
        "date": "target_date",
        "modal_price": "target_price"
    }
)

# =========================================================
# CREATE MULTI-HORIZON DATASETS
# =========================================================

summary = []

for horizon in HORIZONS:

    print("\n" + "-" * 60)
    print(f"FORECAST HORIZON: {horizon} DAY(S)")

    dataset = features.copy()

    dataset["target_date"] = (
        dataset["date"]
        + pd.Timedelta(days=horizon)
    )

    dataset = dataset.merge(
        price_lookup,
        on=KEYS + [
            "segment_id",
            "target_date"
        ],
        how="inner",
        validate="one_to_one"
    )

    dataset["forecast_horizon_days"] = horizon

    dataset = dataset.sort_values(
        ["date"] + KEYS
    ).reset_index(drop=True)

    output_file = (
        OUTPUT_DIR
        / f"mango_ml_{horizon}day_v2.csv"
    )

    dataset.to_csv(
        output_file,
        index=False
    )

    result = {
        "horizon_days": horizon,
        "total_records": len(dataset),
        "states": dataset["state"].nunique(),
        "markets": len(
            dataset[
                ["state", "district", "market"]
            ].drop_duplicates()
        ),
        "varieties": dataset["variety"].nunique(),
        "first_date": dataset["date"].min(),
        "last_date": dataset["date"].max(),
        "latest_target_date": (
            dataset["target_date"].max()
        )
    }

    summary.append(result)

    for key, value in result.items():
        print(f"{key:25s}: {value}")

    print("Saved:", output_file.name)

# =========================================================
# SAVE SUMMARY
# =========================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REPORT_DIR / "forecast_dataset_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL FORECAST DATASET SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nTotal input features:", len(all_features))

print("\nFeature engineering completed.")
print("No artificial target prices generated.")
print("No models trained yet.")
print("\nDone.")