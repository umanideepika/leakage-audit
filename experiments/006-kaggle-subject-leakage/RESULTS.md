# 006 — Results (2026-11-15)

Source: `outputs/006-kaggle-subject-leakage/metrics/{summary.csv,trials.csv,coverage.json}`; LaTeX table at `tables/table8-kaggle-subject-leakage.tex`.

**Coverage.** All 6,400 originals have a recovered subject (200 subjects). Overall: 34,805 / 44,000 (79.1%): 6,406 direct, 4,845 hash-propagated, 23,554 augmented-match (decision 0006). Before augmented matching it was 11,251.

| Scope | Split | Leaky trials | Subjects in both folds (mean) | Test images whose subject is in train |
|---|---|---|---|---|
| originals (6,400) | random 80/20 | 20/20 | 199.95 / 200 | **100.0%** (min over seeds 100.0%) |
| all (44,000) | random 80/20 | 20/20 | 200 / 200 | 100% of resolved test images; **≥ 79.1%** of all test images (lower bound; it was ≥ 25.6% before augmented matching) |
| originals / all | grouped (control) | 0/20 | 0 | 0% |

**Reading.** With 32 slices per subject, a random 80/20 slice split leaves essentially no patient unseen. In the setting of papers that use the 6,400-image base dataset, every test image has its patient in training. The grouped control comes out clean on every seed, as the self-test requires.

**Shipped splits** (cross-link folder mode; decisions 0003/0004):
- Main corpus, assuming `named` = train and `indexed_export` = test: 200/200 subjects in both, and 1,279/1,279 test images have their subject in train. The folder mapping is unverified.
- `kaggle_alzheimer_mirror_trainTest`: test is a byte-identical copy of train (6,400/6,400), so 200/200 subjects are in both.

**Not yet measured:** the *effect* of this leakage on model accuracy, which needs the CNN probe (plan item C2-iii).
