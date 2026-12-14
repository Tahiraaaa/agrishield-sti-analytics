# AgriShield: STI evidence analysis

Assessment of published evidence on whether monitoring signals can help field
teams decide where or when to sample rivers affected by gold mining. The
Saramacca River in Suriname is the proposed study context. The analysis identifies approaches that could be tested there; it does not establish that an early warning system would work.

**Project:** Tahira Nicole Ashruf. **Corpus:** 691 Dimensions records (2015–2026).
Local Qwen3:8B screening shortlisted 13 records for full-text review, covering
12 distinct studies. Four studies were then checked against their original PDFs.
See the [evidence brief](docs/evidence-brief.md) for the findings and limitations.

## Explore the research landscape

The map shows which terms appeared together in the titles and available
abstracts of the 691 Dimensions records before screening. Colours indicate
clusters of related terms.

[Download the interactive map (HTML)](https://github.com/Tahiraaaa/agrishield-sti-analytics/raw/refs/heads/main/bib_map_output/agrishield_bib_map.html)

Open the downloaded file in a browser. Hover over or select a circle to see
which terms occur alongside it.

![Term co-occurrence map of research on gold mining and river monitoring](bib_map_output/agrishield_bib_map.png)

## Try the demo

The included CSVs are fictional. This demo runs the audit, builds a term map,
and checks how records are selected for review. It does not require a Dimensions
account, an Ollama server, or original papers.

**Prerequisite: Python 3.12.** This demo was tested with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/dimensions_day1.py examples/synthetic_dimensions.csv --out outputs/demo-audit
python scripts/agrishield_bibmap.py examples/synthetic_dimensions.csv --out outputs/demo-map
python scripts/agrishield_review_signals.py examples/synthetic_screened_records.csv --dry-run
```

Expected results: 24 fictional records audited; an HTML and a PNG term map;
one fictional record selected for detailed review. The audit requires a new
output directory on each run.

## Run on your own corpus

1. **Audit and bibliometric mapping.** Export records you are authorised to use.
   Pass one or more full-record CSVs to `dimensions_day1.py`. It flags duplicates
   by DOI or Dimensions ID and writes an audit table, a summary, and a
   reproducible sample. For the map, pass a bibliometric CSV containing
   `Publication ID`, `Title` and `Abstract` to `agrishield_bibmap.py`.
   Map nodes represent terms matched by a curated vocabulary. Edges represent
   terms that appeared together in records, not citation links or causal effects.
2. **Screen and inspect.** Start Ollama locally and install `qwen3:8b`. Run
   `python scripts/agrishield_early_warning.py outputs/audit/audit_records.csv --out outputs/screening`
   after directing the audit to `outputs/audit`. Pass the resulting
   `screened_records.csv` to `agrishield_review_signals.py` to inspect shortlisted
   signals. “Tested signal” is a screening label, not evidence of earlier sampling.
3. **Review the full text.** Install Poppler (`pdftotext`). Put searchable PDFs
   you can access in `outputs/fulltext/pdfs/`, named by record ID. Run:

   ```sh
   python scripts/agrishield_fulltext.py outputs/screening/screened_records.csv --out outputs/fulltext --local-only
   ```

   The script checks that each PDF matches the record, attempts to match cited
   excerpts against its extracted text, and writes the review and evidence
   ledger. Read the relevant pages yourself before relying on an inference:
   an excerpt match alone does not establish that the paper supports the claim.

The original Dimensions exports, licensed abstracts and paper PDFs, generated
evidence ledgers and internal project materials are
not redistributed here. Reproducing the original analysis requires access to
the original inputs. The synthetic demo reproduces the workflow, not the pilot's
numerical results.
