# Example datasets

`data_template.csv` is a blank CSV header for instruction tuning. Add one example per row using `instruction`, optional `input`, and `output` columns. Keep a separate, untouched copy of your source data.

## Archived sample corpora

Files in [`legacy/`](legacy/) are retained from earlier project iterations to preserve the example inputs. They cover CSV instruction/output and plain-text formats, but are **not curated datasets**. Some contain outdated product instructions, hardware recommendations, and unverified training or performance claims. Review, filter, and verify every file before using it; do not treat it as a benchmark, factual source, or evidence of model quality.

The repository's MIT license applies to first-party code and does not clear rights to datasets or other third-party content. The provenance and separate usage terms for these historical samples are not documented here, so do not redistribute them or use them for a consequential purpose without establishing those rights.

For a minimal UI smoke check, use the six-row [`sample_data.csv`](../../sample_data.csv) at the repository root. It is not a meaningful training or evaluation corpus.
