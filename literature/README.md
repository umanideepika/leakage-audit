# Literature

Related work and how this project relates to it.

## Layout

| Path | Contents |
|------|----------|
| `papers/` | PDFs of source papers, named `author-year-shortslug.pdf` (e.g. `kaufman-2012-leakage-datamining.pdf`) |
| `notes/` | One Markdown note per paper, same basename as the PDF |
| `survey.md` | Comparison table of all reviewed papers |
| `references.bib` | Single source of truth for citations |

## Note template

```markdown
# <Title>

- **Citation key:** <bibtex key>
- **Venue / Year:**
- **Link / DOI:**

## Problem
What question does the paper ask?

## Approach
Method in three sentences or fewer.

## Data & evaluation
Datasets, splits, metrics, baselines.

## Findings
The claims, and how well they are supported.

## Limitations
What the authors acknowledge, and what they do not.

## Relevance to LeakAudit
Does it define a leakage type we test? Provide a baseline or a dataset?
Contradict our hypothesis?

## Quotable lines
Verbatim quotes with page numbers.
```

## Conventions

- A paper counts as reviewed once it has a note in `notes/` and a row in `survey.md`.
- Citation keys in `references.bib` are `authorYYYYkeyword` and never change once used.
- Cite from the quotes captured in a note, not from memory.
- Publisher PDFs are usually not redistributable, so `.gitignore` excludes
  `papers/*.pdf`. Notes and BibTeX are committed instead.
