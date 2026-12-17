# Historical branch reconciliation

Compared `experiment/advanced-image-fidelity` (`64475ec`) with its fork point
`638c1d2` and the approved Phase 9.2 branch. The historical branch changed 30
files: 27 additions and three modifications. The table records an individual
decision for each. No historical models, training settings, or application
defaults are promoted by these decisions.

“Research branch” means retain the exact historical file there for provenance,
not that it has been validated against the newer checkout or should be run in
production. The archived runners assume historical checkpoint paths and some
depend on the historical version of `highres.py`. The three reports are copied
verbatim so their failed results and limitations are discoverable from the
current branch; their metrics and cited local artifacts have not all been
independently reproduced in this reconciliation.

| Historical file | Decision | Reason |
|---|---|---|
| `docs/PHASE5_2_IMAGE_FIDELITY.md` | Integrate report | Records the failed residual experiment, controls and limits. |
| `docs/PHASE5_3_PROGRESSIVE_GAN.md` | Integrate report | Records the stopped transition and matched fallback. |
| `docs/PHASE5_4_ADAPTIVE_AUGMENTATION.md` | Integrate report | Records the fixed/adaptive comparison and negative result. |
| `ml/datasets/fidelity_audit.py` | Research branch | Historical AFHQ dHash/preprocessing audit; later audit exists, and its exact matching does not establish absence of near duplicates. |
| `ml/gan/evaluation/ada_visuals.py` | Research branch | Historical blinded grids with display-only resizing; keep with its experimental models. |
| `ml/gan/evaluation/collapse_diagnostics.py` | Research branch | Diagnoses failed residual checkpoint and imports its research-only architecture. |
| `ml/gan/evaluation/discriminator_audit.py` | Research branch | Historical R1 train/validation diagnostic; results are recorded in the report. |
| `ml/gan/evaluation/evaluation-wsl2.sh` | Research branch | Generic launcher for the historic CUDA evaluation suite. |
| `ml/gan/evaluation/highres-compare-wsl2.sh` | Research branch | Launcher depends on the historical evaluator's additional options. |
| `ml/gan/evaluation/highres_compare.py` | Research branch changes only | Optional seed and 256-pixel grid handling belong to that evaluator; current 128-pixel evaluator remains intact. |
| `ml/gan/evaluation/highres_weights_grid.py` | Research branch changes only | Adds a residual-only import and resized grid; current R1 utility remains intact. |
| `ml/gan/evaluation/phase5-3-screen-wsl2.sh` | Research branch | Hard-coded historical checkpoint evaluation outputs. |
| `ml/gan/evaluation/phase5-4-final-wsl2.sh` | Research branch | Replays historical candidate evaluations and requires historical `--seed` option. |
| `ml/gan/evaluation/phase5-4-milestones-wsl2.sh` | Research branch | Produces historical fixed/adaptive visual grids. |
| `ml/gan/evaluation/phase5-4-screen-wsl2.sh` | Research branch | Runs limited historical category/neighbor screens. |
| `ml/gan/evaluation/progressive_blind.py` | Research branch | Produces research comparison grids; dimensions can reveal identity. |
| `ml/gan/evaluation/progressive_export.py` | Research branch | Exports fixed-alpha transition for research; not an approved generator. |
| `ml/gan/evaluation/residual-benchmark-all-wsl2.sh` | Research branch | Synthetic GPU benchmark wrapper; catches failures and continues. |
| `ml/gan/evaluation/residual-benchmark-wsl2.sh` | Research branch | CUDA launcher for the synthetic residual benchmark. |
| `ml/gan/evaluation/residual_benchmark.py` | Research branch | GPU-only synthetic timing, not end-to-end training speed. |
| `ml/gan/evaluation/residual_compare.py` | Research branch | Historical candidate grid uses display-only downsampling. |
| `ml/gan/models/progressive.py` | Research branch | Incomplete 128-to-256 fade experiment; no demonstrated learned 256 detail. |
| `ml/gan/models/residual_research.py` | Research branch | Failed residual architecture; not StyleGAN2-ADA or a promoted model. |
| `ml/gan/training/ada_experiment.py` | Research branch | Matched research experiment; depends on historical training helper signature. |
| `ml/gan/training/adaptive_augment.py` | Research branch | Experimental controller without a demonstrated advantage over control. |
| `ml/gan/training/highres.py` | Research branch changes only | Adds residual/fork options and different export semantics; replacing current trainer would alter its established contract. |
| `ml/gan/training/progressive.py` | Research branch | Gated transition experiment with new optimizer state and historical checkpoint dependencies. |
| `tests/ml/test_adaptive_augment.py` | Research branch | Tests the unintegrated experimental controller. |
| `tests/ml/test_progressive.py` | Research branch | Tests the unintegrated transition wrappers. |
| `tests/ml/test_residual_research.py` | Research branch | Tests the unintegrated residual architecture. |

The historical changes to `highres.py`, its two evaluator variants and their
dependent research scripts are a coherent historical set. A future research
effort can check out that branch and revalidate it rather than importing a
partial, incompatible set into the active trainer. No test from the current
branch was removed or disabled.

GitHub pull requests were checked through both `gh pr list --state all` and
the repository pull requests API. Both returned zero actual pull requests at
the time of this review. The “Create a pull request” link shown after `git
push` is a suggested branch-comparison URL; it does not mean a pull request was
created. No pull request was closed or modified.
