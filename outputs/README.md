# Outputs

Machine-generated results. **Everything here is disposable** — it must be
reproducible from code + configs + data. If something here cannot be regenerated,
it is misfiled and belongs in `data/` or `docs/`.

## Layout

```
outputs/
└── <experiment-id>/            e.g. 001-baseline-random-split/
    ├── config.resolved.yaml    # fully resolved config actually used
    ├── metrics/                # metrics as JSON/CSV — the numbers cited in the paper
    ├── models/                 # serialized checkpoints and fitted transformers
    ├── predictions/            # per-sample predictions, for post-hoc analysis
    ├── tables/                 # rendered LaTeX/Markdown tables for the manuscript
    └── figures/                # rendered PNG/SVG figures for the manuscript
```

The top-level `metrics/`, `models/`, `predictions/`, `tables/`, and `figures/`
directories here document the convention; real results are nested under an
experiment ID.

## Rules

1. **Not committed to git**, apart from small metric files, rendered tables, and
   rendered figures the paper depends on. Model checkpoints and prediction dumps
   stay local.
2. **Write-once per run.** Never overwrite a previous run's directory; add a new
   run identifier instead. Overwriting destroys the ability to diff results.
3. **Metrics are structured data**, not prose in a log file — so that tables and
   figures are generated, never transcribed by hand.
4. Each run directory records the git commit hash and seed alongside its metrics.
