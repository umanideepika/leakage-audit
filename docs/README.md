# Documentation

Human-written prose about the project. Anything explaining *why* the project is
built the way it is belongs here; anything explaining *how to run it* belongs in
the root `README.md`.

## Suggested contents

| File | Purpose |
|------|---------|
| `problem-statement.md` | The research question, scope, and what counts as success |
| `methodology.md` | The audit protocol: what leakage types are tested and how |
| `data-dictionary.md` | Every dataset field, its type, units, and provenance |
| `experiment-protocol.md` | Rules for how experiments are named, run, and recorded |
| `decisions/` | Dated decision records — one file per non-obvious choice, with the alternatives rejected and why |
| `glossary.md` | Definitions of terms used consistently across code and paper |

## Conventions

- Markdown only. Diagrams as committed source (Mermaid or SVG), not screenshots.
- Decision records are append-only. When a decision is reversed, add a new record
  that supersedes the old one rather than editing history.
- Terminology defined in `glossary.md` is binding for variable names in `src/`
  and for wording in `paper/`.
