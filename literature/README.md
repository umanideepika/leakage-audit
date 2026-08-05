# Literature Review

Everything supporting the related-work section and the positioning of this
project against prior art.

## Layout

| Path | Contents |
|------|----------|
| `papers/` | PDFs of source papers, named `author-year-shortslug.pdf` (e.g. `kaufman-2012-leakage-datamining.pdf`) |
| `notes/` | One Markdown note per paper, same basename as the PDF |
| `survey.md` | The master comparison table — the backbone of the related-work section |
| `references.bib` | Single source of truth for citations; `paper/` imports from here |

## Per-paper note template

Copy this into each file in `notes/`:

```markdown
# <Title>

- **Citation key:** <bibtex key>
- **Venue / Year:**
- **Link / DOI:**

## Problem
What question does this paper ask?

## Approach
Method in three sentences or fewer.

## Data & evaluation
Datasets, splits, metrics, baselines.

## Findings
The claims, and how strongly they are supported.

## Limitations
What the authors acknowledge, and what they do not.

## Relevance to LeakAudit
Does it define a leakage type we test? Provide a baseline? Provide a dataset?
Contradict our hypothesis?

## Quotable lines
Verbatim quotes with page numbers, for safe citation later.
```

## Conventions

- A paper is not "reviewed" until it has a note in `notes/` and a row in `survey.md`.
- Citation keys in `references.bib` are `authorYYYYkeyword` and never change once used.
- Do not paraphrase from memory when writing the paper — cite from the quotes
  captured in the note.

> **Note on committing PDFs:** publisher PDFs are usually not redistributable.
> The default `.gitignore` therefore excludes `papers/*.pdf`; notes and BibTeX
> are committed instead.
