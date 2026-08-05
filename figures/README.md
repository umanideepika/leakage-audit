# Figures

Publication figures, generated from `outputs/` by scripts in
`src/leakaudit/reporting/`. Nothing here is drawn by hand.

## Layout

```
figures/
├── fig01-<slug>.pdf      # vector, for the manuscript
├── fig01-<slug>.png      # raster preview, for drafts and slides
└── ...
```

Numbering matches figure order in the paper. Keep the slug stable when the number
changes, so history stays traceable.

## Rules

1. **Generated, not edited.** A figure that was touched up in an image editor
   cannot be regenerated and must not appear in the paper.
2. **Vector for print.** PDF or SVG for the manuscript; PNG only as a preview.
3. **Self-contained.** Every axis labelled with units; every figure readable in
   greyscale and by readers with colour-vision deficiency.
4. **Traceable.** Each figure's generating script names the experiment ID and
   metrics file it reads, so the number on the page maps to a file on disk.
5. Consistent typography and palette across all figures — set once in a shared
   style module, not per-script.
