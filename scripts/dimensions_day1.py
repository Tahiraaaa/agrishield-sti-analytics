"""Audit Dimensions exports and draw a blind, reproducible screening sample."""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

MANUAL = ["decision", "reason", "study_location", "sample_medium",
          "contaminant", "measurement_method", "community_link", "evidence_excerpt"]

def clean(s):
    return " ".join((s or "").split())

def read_export(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        for delimiter in [",", ";", "\t"]:
            src.seek(0)
            reader = csv.reader(src, delimiter=delimiter)
            for i, header in enumerate(reader):
                if i == 15:
                    break
                keys = [clean(x).casefold() for x in header]
                if "title" not in keys or len(keys) < 3:
                    continue
                return [(reader.line_num, dict(zip(keys, row))) for row in reader if any(clean(x) for x in row)]
    raise ValueError(f"{path.name}: couldn't locate the publication header. Use Export full record → CSV.")

def audit(paths, out):
    rng = random.Random(42)
    fields = ["record_id", "batch", "source_file", "source_csv_line", "dimensions_id",
              "doi", "title", "year", "abstract", "data_flags"]
    rows, sample, stats = [], [], []
    seen_doi, seen_id = set(), set()
    for path in paths:
        records = read_export(path)
        tally = Counter()
        candidates, batch_rows = [], []
        year_counts = Counter()
        for line, raw in records:
            def get(*names):
                return next((clean(raw.get(n)) for n in names if clean(raw.get(n))), "")
            title, abstract = get("title"), get("abstract")
            year = get("pubyear", "publication year", "year")
            if not re.fullmatch(r"[0-9]{4}", year):
                date = get("publication date")
                year = date[:4] if re.match(r"[0-9]{4}(?:-|/|$)", date) else year
            pid = get("publication id", "dimensions id", "id")
            doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "",
                         get("doi").lower())
            flags = []
            if not title: flags.append("missing_title")
            if not abstract: flags.append("missing_abstract")
            if not doi: flags.append("missing_doi")
            if not re.fullmatch(r"[0-9]{4}", year):
                flags.append("missing_or_invalid_year")
            else:
                year_counts[year] += 1
            if (doi and doi in seen_doi) or (pid and pid in seen_id):
                flags.append("duplicate_doi_or_dimensions_id")
            if doi: seen_doi.add(doi)
            if pid: seen_id.add(pid)
            tally.update(flags)
            row = dict(zip(fields, [f"D{len(rows)+1:04}", "", path.name, line,
                                   pid, doi, title, year, abstract, "; ".join(flags)]))
            rows.append(row)
            batch_rows.append(row)
            if not (set(flags) - {"missing_doi", "missing_abstract"}):
                candidates.append(row)
        years = sorted(year_counts)
        batch = "Unknown year" if not years else (
            years[0] if years[0] == years[-1] else f"{years[0]}–{years[-1]}"
        )
        for row in batch_rows:
            row["batch"] = batch
        sample.extend(rng.sample(candidates, min(25, len(candidates))))
        stats.append({"file": path.name, "batch": batch, "exported": len(records),
                      "publication_year_counts": dict(sorted(year_counts.items())),
                      "eligible_for_sample": len(candidates),
                      "sampled": min(25, len(candidates)), "flags": dict(tally)})
    rng.shuffle(sample)
    if out.exists():
        raise ValueError(f"{out} already exists. Choose a new --out folder.")
    out.mkdir(parents=True, exist_ok=False)
    for name, items, columns in [("audit_records.csv", rows, fields),
                                  ("screening_sample.csv", sample, fields + MANUAL)]:
        with (out / name).open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=columns)
            writer.writeheader()
            writer.writerows(items)
    (out / "audit_summary.json").write_text(json.dumps({"seed": 42, "batches": stats}, indent=2))
    print(f"Audited {len(rows)} records; selected {len(sample)} for screening. See {out}.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv_files", nargs="+", type=Path, metavar="CSV",
                   help="One or more Dimensions full-record CSV exports")
    p.add_argument("--out", type=Path, default=Path("dimensions_day1_output"))
    a = p.parse_args()
    if len({path.resolve() for path in a.csv_files}) != len(a.csv_files):
        p.error("List each input file only once.")
    try:
        audit(a.csv_files, a.out)
    except (OSError, ValueError, csv.Error) as exc:
        p.exit(1, f"Audit failed: {exc}\n")
