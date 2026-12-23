# Datasets

Data flows in one direction only:

```
external/ ─┐
raw/ ──────┴─→ interim/ ─→ processed/ ─→ experiments
```

| Directory | Contents | Mutable? |
|-----------|----------|----------|
| `raw/` | Original, unmodified downloads exactly as obtained from the source | **Never.** Read-only |
| `external/` | Third-party reference data not under our control (lookups, ontologies, pretrained embeddings) | No |
| `interim/` | Intermediate results of long-running transforms; a cache, not a deliverable | Yes, disposable |
| `processed/` | Final analysis-ready tables consumed by experiments | Regenerated only |

## Rules

1. **Never edit `raw/` in place.** If a file is wrong, document the problem and fix
   it in a transformation step that writes elsewhere.
2. **Everything downstream of `raw/` is reproducible.** Deleting `interim/` and
   `processed/` and rerunning the pipeline must reproduce them byte-for-byte
   (given a fixed seed).
3. **Data is not committed to git.** Only this README, the manifest, and small
   schema/sample files are tracked. Large or licensed data is fetched by script.
4. **Splits are artifacts, not accidents.** Train/validation/test index files are
   written to `processed/splits/` and committed if small, because leakage audits depend on
   knowing exactly which rows went where.

## Required: `MANIFEST.md`

Every dataset gets an entry before it is used:

```markdown
## <dataset name>
- **Source URL:**
- **Retrieved on:**
- **License / terms of use:**
- **Size / n rows / n subjects:**
- **Checksum (sha256):**
- **Known issues:**
- **Fetch command:**
```

Undocumented data in this tree is treated as untrusted and must not appear in
any reported result.
