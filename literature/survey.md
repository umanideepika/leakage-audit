# Literature Survey

Master comparison table. Every paper with a note in `notes/` gets a row here.
This table is the skeleton of the related-work section.

| Citation key | Year | Venue | Domain | Leakage type addressed | Detection method | Datasets | Code available | Relevance to LeakAudit |
|---|---|---|---|---|---|---|---|---|
| *(empty)* | | | | | | | | |

## Column definitions

- **Leakage type addressed** — e.g. target leakage, train/test contamination,
  preprocessing-before-split, group/subject leakage, temporal leakage, duplicate records.
- **Detection method** — how the paper finds leakage, if at all: manual audit,
  performance gap analysis, statistical test, automated tooling.
- **Relevance to LeakAudit** — one of: *defines a leakage type we test*,
  *provides a baseline*, *provides a dataset*, *contradicts our hypothesis*,
  *background only*.

## Gaps identified

> **TODO:** After ~15–20 papers, summarise here what prior work does **not** cover.
> This paragraph becomes the motivation for the contribution.
