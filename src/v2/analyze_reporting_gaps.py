from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/v2/mango_validated.csv"
REPORT_DIR = ROOT / "reports/v2"

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

keys = ["state", "district", "market", "variety"]

daily = df.groupby(
    keys + ["date"],
    as_index=False
).agg(
    modal_price=("modal_price", "mean")
)

daily = daily.sort_values(keys + ["date"])

group = daily.groupby(keys)

daily["previous_date"] = group["date"].shift(1)
daily["next_date"] = group["date"].shift(-1)

daily["previous_gap_days"] = (
    daily["date"] - daily["previous_date"]
).dt.days

daily["next_gap_days"] = (
    daily["next_date"] - daily["date"]
).dt.days

gaps = daily["next_gap_days"].dropna()

print("=" * 60)
print("MANGO MARKET REPORTING GAP ANALYSIS")
print("=" * 60)

print("\nDaily observations:", len(daily))
print("Available future observations:", len(gaps))

print("\nREPORTING GAP STATISTICS")
print(gaps.describe().to_string())

print("\nREPORTING GAP DISTRIBUTION")

for low, high in [
    (1, 1),
    (2, 3),
    (4, 7),
    (8, 14),
    (15, 30),
    (31, 90),
    (91, float("inf"))
]:
    count = gaps.between(low, high).sum()
    percentage = 100 * count / len(gaps) if len(gaps) else 0

    print(
        f"{low}-{high} days: "
        f"{count} records ({percentage:.2f}%)"
    )

daily.to_csv(
    REPORT_DIR / "reporting_gap_analysis.csv",
    index=False
)

print("\nReport saved successfully.")
print("Done.")