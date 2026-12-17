# Changelog

## 2026-12-12 — engineering checkpoint

- Preserved the 64 × 64 DiffAugment epoch-50 default and experimental native
  128 × 128 R1 EMA epoch-45 generator; retained epoch-50/55/60 R1 checkpoints
  for internal comparison.
- Added a metadata-driven model registry, CPU batch generation, reproducible
  seed handling, gallery, PNG/ZIP/JSON exports and bounded local history.
- Introduced the dark studio workspace, model and analytics pages, responsive
  navigation, accessible previews and subsequent workspace polish.
- Recorded model experiments, deployment checks, visual limitations and
  on-device verification still required in `docs/`.
