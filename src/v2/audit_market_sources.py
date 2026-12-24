"""Read-only audit of mango market labels. Run from the project root with Python 3.9+.

Requires only the Python standard library. No network calls, training or merges.
The comparison is at state/district/market/variety level. An occurrence in a
raw file does not validate the venue, date, price, or official market identity.
"""
import csv
import re
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

RAW = Path("data/raw")
COMBINED = Path("data/processed/mango_combined_market_data.csv")
HIST = RAW / "agricast_historical/agmarknet_india_historical_prices_2024_2025.csv"
DAILY = RAW / "mandi_archive/data"
FIELDS = ("state", "district", "market", "variety")
PERIODS = ("historical", "current")
ALIASES = {"market name": "market", "district name": "district", "price date": "date"}
STATES = {"Keralam": "Kerala", "Chattisgarh": "Chhattisgarh", "NCT of Delhi": "Delhi (NCT)"}


def tidy(value):
    return " ".join(value.split())


def key_for_review(market):
    name = re.sub(r"\bapmc\b", "", market.casefold())
    return re.sub("[^a-z0-9]", "", name)


def save(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            # Prevent formula interpretation of raw text when opening reports.
            writer.writerow(["'" + x if isinstance(x, str) and x.lstrip().startswith(
                ("=", "+", "-", "@")) else x for x in row])


def load_processed():
    originals = {p: Counter() for p in PERIODS}
    locations = {p: defaultdict(lambda: defaultdict(Counter)) for p in PERIODS}
    dates = {p: set() for p in PERIODS}
    with COMBINED.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = date.fromisoformat(row["date"][:10])
            if day.year not in (2024, 2025, 2026):
                raise ValueError("Unexpected period. Review the year split before using this audit.")
            if tidy(row["commodity"]).casefold() != "mango":
                raise ValueError("Unexpected commodity in combined mango file.")
            p = PERIODS[int(day.year == 2026)]
            dates[p].add(day)
            raw = tuple(row[k] for k in FIELDS)
            originals[p][raw] += 1
            s, d, m, v = map(tidy, raw)
            loc = (STATES.get(s, s), d, m)
            locations[p][loc][v][tidy(row["grade"])] += 1
    return originals, locations, dates


def candidates(locations):
    # Retain both labels and flag district conflicts and ambiguous keys.
    indexes = []
    for period in PERIODS:
        index = defaultdict(list)
        for loc in locations[period]:
            key = key_for_review(loc[2])
            if key:
                index[loc[0], key].append(loc)
        indexes.append(index)
    left, right = indexes
    rows = []
    counts = Counter()
    for key in sorted(left.keys() & right.keys()):
        for a in sorted(left[key]):
            for b in sorted(right[key]):
                x, y = locations["historical"][a], locations["current"][b]
                if len(left[key]) > 1 or len(right[key]) > 1:
                    status = "Ambiguous key"
                elif a[1] != b[1]:
                    status = "District conflict"
                else:
                    status = "Review location"
                counts[status] += 1
                common = sorted(x.keys() & y.keys())
                for v in common or [""]:
                    g, h = x.get(v, {}), y.get(v, {})
                    shared = sorted(g.keys() & h.keys())
                    if status != "Review location":
                        reason = status
                    elif not v:
                        reason = "No common variety"
                    elif v.casefold() in {"other", "others", "unknown", "local", "unspecified"}:
                        reason = "Generic variety"
                    elif not shared:
                        reason = "No common grade label"
                    else:
                        reason = "Named variety and common grade label"
                    if status == "Review location" and v:
                        counts["shared"] += 1
                        counts[reason] += 1
                    rows.append([reason, a[0], a[1], a[2], b[1], b[2], v,
                                 " | ".join(sorted(g)), " | ".join(sorted(h)), " | ".join(shared),
                                 sum(g.values()) if v else "", sum(h.values()) if v else "",
                                 "Unverified"])
    return rows, counts


def scan(path):
    # Stream rows so the large historical file need not fit in memory.
    seen, examples, codes = Counter(), {}, defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = [tidy(c).casefold() for c in next(reader, [])]
        header = [ALIASES.get(c, c) for c in header]
        required = FIELDS + ("commodity",)
        if any(header.count(c) != 1 for c in required):
            raise ValueError("Missing or ambiguous market, state, district, commodity or variety column")
        cols = [header.index(c) for c in FIELDS]
        commodity = header.index("commodity")
        when = header.index("date") if "date" in header else None
        ids = [i for i,c in enumerate(header)
               if re.sub("[^a-z]", "", c) in {"marketid","marketcode","mandiid","mandicode","apmcid","apmccode"}]
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Unexpected column count at line {reader.line_num}")
            if row[commodity].strip().casefold() != "mango":
                continue
            key = tuple(row[i] for i in cols)
            seen[key] += 1
            if key not in examples:
                examples[key] = (path.as_posix(), reader.line_num, row[when] if when is not None else "")
            codes[key].update(header[i] + "=" + row[i] for i in ids if row[i].strip())
    return seen, examples, codes, ", ".join(header[i] for i in ids)


def main():
    if not COMBINED.is_file():
        raise SystemExit(f"Open the VS Code terminal at the project root. Missing {COMBINED}")
    originals, locations, dates = load_processed()
    pairs, counts = candidates(locations)
    folder = Path("reports/v2/source_audit") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/"market_review.csv", ["review_reason","state","historical_district",
         "historical_market","current_district","current_market","shared_variety",
         "historical_grades","current_grades","shared_grade_labels","historical_variety_rows",
         "current_variety_rows","identity_status"], pairs)
    notes = ["Mango market source audit", "Labels only. No records merged or changed."]
    log, evidence = [], []
    for p, files in (("historical", [HIST] if HIST.is_file() else []),
                     ("current", sorted(DAILY.rglob("*.csv")))):
        if not dates[p]:
            notes.append(f"{p}: no processed observations.")
            continue
        notes.append(f"{p}: {sum(originals[p].values())} rows, {len(locations[p])} locations, "
                     f"{len(dates[p])} dates from {min(dates[p])} through {max(dates[p])}.")
        seen, samples, codes = Counter(), {}, defaultdict(set)
        errors = 0
        for path in files:
            try:
                rows, examples, ids, columns = scan(path)
            except (OSError, ValueError, csv.Error) as exc:
                log.append([p, path.as_posix(), "Skipped", "", "", str(exc)])
                errors += 1
                continue
            log.append([p, path.as_posix(), "Read", sum(rows.values()), columns, ""])
            seen.update(rows)
            for key, sample in examples.items():
                samples.setdefault(key, sample)
                codes[key].update(ids[key])
        matched = sum(key in seen for key in originals[p])
        notes.append(f"  Raw CSV files read: {len(files)-errors}/{len(files)}. "
                     f"Exact raw label combinations found: {matched}/{len(originals[p])}.")
        if not files or errors == len(files):
            notes.append("  INCOMPLETE: no usable raw files. Check paths and file_log.csv.")
        elif errors or matched < len(originals[p]):
            notes.append("  REVIEW: check file_log.csv and raw_labels.csv before linking.")
        else:
            notes.append("  All processed label combinations occur in the raw archive.")
        for key, count in sorted(originals[p].items()):
            status = "Found" if key in seen else ("Incomplete scan" if errors or not files else "Absent")
            evidence.append([p, *key, count, seen[key], status, *samples.get(key, ("","","")),
                             " | ".join(sorted(codes[key]))])
    save(folder/"file_log.csv", ["period","relative_file","result","raw_mango_rows",
         "possible_id_columns","error"],log)
    save(folder/"raw_labels.csv", ["period", *FIELDS,"processed_rows","raw_rows","label_status",
         "example_file","example_end_line","raw_date_example","possible_ids"],evidence)
    notes += [f"Exact location matches: {len(locations['historical'].keys() & locations['current'].keys())}.",
              f"Candidate location pairs in the same district: {counts['Review location']}.",
              f"District conflicts: {counts['District conflict']}. Ambiguous pairs: {counts['Ambiguous key']}.",
              f"Shared variety labels across candidate pairs: {counts['shared']}, "
              f"including {counts['Generic variety']} generic labels.",
              "Review only. A matching label cannot confirm the same physical market.",
              "Raw counts precede cleaning. Each archive is checked as a whole, without date or price matching.",
              "Reports saved in " + folder.as_posix()]
    summary = "\n".join(notes)
    (folder/"summary.txt").write_text(summary+"\n",encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
