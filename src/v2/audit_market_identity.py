from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data/processed/v2/mango_validated.csv"
)

REPORT_DIR = ROOT / "reports/v2"

df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"])

historical = df[df["date"].dt.year < 2026].copy()
current = df[df["date"].dt.year == 2026].copy()

KEYS = ["state", "district", "market", "variety"]

print("=" * 65)
print("MANGO FPO DSS V2 - MARKET IDENTITY AUDIT")
print("=" * 65)

print("\nHistorical records:", len(historical))
print("2026 records:", len(current))

# Compare identities at different levels

levels = [
    ["state"],
    ["state", "district"],
    ["state", "market"],
    ["state", "district", "market"],
    ["variety"],
    KEYS
]

summary = []

for columns in levels:

    old = set(
        historical[columns].itertuples(
            index=False, name=None
        )
    )

    new = set(
        current[columns].itertuples(
            index=False, name=None
        )
    )

    common = old & new

    result = {
        "identity_level": " + ".join(columns),
        "historical": len(old),
        "current": len(new),
        "common": len(common),
        "current_only": len(new - old)
    }

    summary.append(result)

print("\nEXACT IDENTITY OVERLAP")

summary_df = pd.DataFrame(summary)

print(summary_df.to_string(index=False))

summary_df.to_csv(
    REPORT_DIR / "market_identity_overlap.csv",
    index=False
)

# Compare original variety labels

print("\nHISTORICAL VARIETIES")

print(
    historical["variety"]
    .value_counts()
    .to_string()
)

print("\n2026 VARIETIES")

print(
    current["variety"]
    .value_counts()
    .to_string()
)

# Save source-recorded market directories

for name, data in [
    ("historical", historical),
    ("current", current)
]:

    directory = (
        data.groupby(KEYS)
        .size()
        .reset_index(name="records")
    )

    directory.to_csv(
        REPORT_DIR / f"{name}_market_identities.csv",
        index=False
    )

# Identify possible formatting differences
# These are diagnostic keys, not verified identities.

for col in KEYS:

    for data in [historical, current]:

        data[f"normalized_{col}"] = (
            data[col]
            .astype("string")
            .str.lower()
            .str.replace(
                r"[^a-z0-9]", "", regex=True
            )
        )

normalized_keys = [
    f"normalized_{col}" for col in KEYS
]

old_normalized = set(
    historical[normalized_keys].itertuples(
        index=False, name=None
    )
)

new_normalized = set(
    current[normalized_keys].itertuples(
        index=False, name=None
    )
)

print("\nNORMALIZED IDENTITY COMPARISON")

print(
    "Historical combinations:",
    len(old_normalized)
)

print(
    "2026 combinations:",
    len(new_normalized)
)

print(
    "Potential matching combinations:",
    len(old_normalized & new_normalized)
)

print("\nAudit reports saved successfully.")
print("No market names modified.")
print("No records merged.")
print("No models trained.")
print("Done.")