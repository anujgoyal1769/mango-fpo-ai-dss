from pathlib import Path
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/v2"
SPLIT_DIR = DATA_DIR / "splits"
REPORT_DIR = ROOT / "reports/v2"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 5, 7]

TEST_START = pd.Timestamp("2026-01-01")

KEYS = [
    "state",
    "district",
    "market",
    "variety"
]

summary = []

print("=" * 70)
print("MANGO FPO DSS V2 - MODEL DATA SPLITTING")
print("=" * 70)

# =========================================================
# PROCESS EACH FORECAST HORIZON
# =========================================================

for horizon in HORIZONS:

    print("\n" + "=" * 60)
    print(f"FORECAST HORIZON: {horizon} DAY(S)")
    print("=" * 60)

    input_file = (
        DATA_DIR
        / f"mango_ml_{horizon}day_v2.csv"
    )

    df = pd.read_csv(input_file)

    df["date"] = pd.to_datetime(df["date"])

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df = df.sort_values(
        ["date"] + KEYS
    ).reset_index(drop=True)

    # =====================================================
    # VERIFY FORECAST TARGET DATES
    # =====================================================

    actual_horizon = (
        df["target_date"] - df["date"]
    ).dt.days

    assert actual_horizon.eq(horizon).all(), (
        "Incorrect forecast target dates"
    )

    # =====================================================
    # SEPARATE HISTORICAL AND UNSEEN DATA
    # =====================================================

    historical = df[
        (df["date"] < TEST_START)
        & (df["target_date"] < TEST_START)
    ].copy()

    test = df[
        df["date"] >= TEST_START
    ].copy()

    # =====================================================
    # SELECT STRICT VALIDATION START DATE
    # =====================================================

    unique_dates = sorted(
        historical["date"].unique()
    )

    if len(unique_dates) < 2:
        raise ValueError(
            "Insufficient historical dates"
        )

    split_index = int(
        len(historical) * 0.80
    )

    validation_start = historical.iloc[
        split_index
    ]["date"]

    # =====================================================
    # TRAINING AND VALIDATION SPLIT
    # =====================================================

    train = historical[
        (historical["date"] < validation_start)
        & (
            historical["target_date"]
            < validation_start
        )
    ].copy()

    validation = historical[
        historical["date"] >= validation_start
    ].copy()

    purged_records = (
        len(historical)
        - len(train)
        - len(validation)
    )

    boundary_excluded = (
        len(df)
        - len(historical)
        - len(test)
    )

    # =====================================================
    # CHECK DATA LEAKAGE
    # =====================================================

    if (
        train.empty
        or validation.empty
        or test.empty
    ):
        raise ValueError(
            f"Empty split for {horizon}-day forecast"
        )

    assert (
        train["target_date"].max()
        < validation["date"].min()
    ), "Training-validation overlap detected"

    assert (
        validation["target_date"].max()
        < test["date"].min()
    ), "Validation-test overlap detected"

    # =====================================================
    # CHECK MARKET COVERAGE
    # =====================================================

    train_combinations = set(
        train[KEYS].itertuples(
            index=False,
            name=None
        )
    )

    test_combinations = set(
        test[KEYS].itertuples(
            index=False,
            name=None
        )
    )

    unseen_combinations = (
        test_combinations - train_combinations
    )

    test_seen = test[KEYS].apply(
        tuple, axis=1
    ).isin(train_combinations)

    # =====================================================
    # SAVE SPLIT DATASETS
    # =====================================================

    for name, dataset in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        output_file = (
            SPLIT_DIR
            / f"mango_{horizon}day_{name}.csv"
        )

        dataset.to_csv(
            output_file,
            index=False
        )

        print(f"\n{name.upper()}")
        print("Records:", len(dataset))

        print(
            "Observation dates:",
            dataset["date"].min().date(),
            "to",
            dataset["date"].max().date()
        )

        print(
            "Latest target date:",
            dataset["target_date"].max().date()
        )

    # =====================================================
    # SUMMARY
    # =====================================================

    result = {
        "horizon_days": horizon,
        "total_records": len(df),
        "training_records": len(train),
        "validation_records": len(validation),
        "testing_records": len(test),
        "purged_records": purged_records,
        "boundary_excluded_records": boundary_excluded,
        "validation_start": validation_start.date(),
        "training_combinations": len(
            train_combinations
        ),
        "testing_combinations": len(
            test_combinations
        ),
        "unseen_test_combinations": len(
            unseen_combinations
        ),
        "test_rows_seen_combinations": int(
            test_seen.sum()
        ),
        "test_rows_unseen_combinations": int(
            (~test_seen).sum()
        ),
        "date_boundary_check": "PASSED"
    }

    summary.append(result)

    print("\nSPLIT VERIFICATION")

    for key, value in result.items():
        print(f"{key:32s}: {value}")

# =========================================================
# SAVE FINAL REPORT
# =========================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REPORT_DIR / "model_split_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL MODEL SPLIT SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nAll date boundary checks passed.")
print("No models trained yet.")
print("Done.")