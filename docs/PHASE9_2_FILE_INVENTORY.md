# Phase 9.2 file inventory

> Historical record of the private development repository. This public source edition excludes eleven of the screenshots discussed below; see [edition notes](PUBLIC_SOURCE_EDITION.md).

Every tracked file is accounted for. Human-authored files received focused manual and automated review; empty markers, generated screenshots and the dependency lock received the integrity checks shown. Hash prefixes describe local file bytes at review time; line endings can differ in another checkout. Historical numerical results were not independently reproduced in full.

| File | Review status | Findings | Fix | Verification |
|---|---|---|---|---|
| `.env.example` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `a324d2ae4407` |
| `.gitattributes` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `1d5d71dcc6cc` |
| `.gitignore` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `601eca56859c` |
| `CHANGELOG.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `a137bb245f83` |
| `README.md` | Focused manual and automated | Dataset and setup guidance stale | Updated research and artifact guidance | UTF-8 read; SHA-256 `7958669c1928` |
| `artifacts/README.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `0af22f184d4a` |
| `artifacts/checkpoints/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `artifacts/generated/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `artifacts/metrics/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/README.md` | Focused manual and automated | API and native-size description stale | Updated endpoints and cache guidance | UTF-8 read; SHA-256 `240bf0dfa6b7` |
| `backend/app/api/routes/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/app/core/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/app/evaluations/phase7_1.json` | Focused manual and automated | No additional issue identified | None | JSON parse; SHA-256 `176fddaa5356` |
| `backend/app/inference/diffusion/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/app/inference/gan/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/app/inference/gan/runtime.py` | Focused manual and automated | Archive checksum checked after loading | Check snapshot before loading | Python AST; SHA-256 `caf4a509d770` |
| `backend/app/inference/registry.py` | Focused manual and automated | Path disclosure and late integrity checks | Redaction and pre-load verification | Python AST; SHA-256 `42c3d51d29ff` |
| `backend/app/main.py` | Focused manual and automated | Single seed accepted coercion | Require strict integer seed | Python AST; SHA-256 `665b3ebe83cf` |
| `backend/app/model_registry.json` | Focused manual and automated | No additional issue identified | None | JSON parse; SHA-256 `8352abb89917` |
| `backend/app/schemas/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/app/services/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/app/storage/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `backend/requirements.txt` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `da8f8fb4a81d` |
| `data/README.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `8e72fc49d2bc` |
| `data/processed/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `data/raw/afhq/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `data/samples/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `deployment/desktop/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `deployment/desktop/README.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `7e18661e37d4` |
| `deployment/macbook/README.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `5847a5cd3c90` |
| `deployment/thinkpad/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `deployment/thinkpad/README.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `3f141f90888b` |
| `docs/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `docs/ARCHITECTURE.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `a8a45b480d32` |
| `docs/IMAGE_QUALITY_INVESTIGATION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `7ad23f0b7f36` |
| `docs/NATIVE_INTEGRATION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `dc19843c080b` |
| `docs/PHASE2.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `3783203622a1` |
| `docs/PHASE3.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `5f1781a4d798` |
| `docs/PHASE3_1.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `1e04156ca91e` |
| `docs/PHASE3_2.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `bba45c58e5ba` |
| `docs/PHASE3_3.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `1fe4155adc25` |
| `docs/PHASE4.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `4719ec37b3bf` |
| `docs/PHASE5_1_UI_POLISH.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `973c5290e963` |
| `docs/PHASE5_2_IMAGE_FIDELITY.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `421ea34fd484` |
| `docs/PHASE5_3_PROGRESSIVE_GAN.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `f9a6f4fc7152` |
| `docs/PHASE5_4_ADAPTIVE_AUGMENTATION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `29ff556fb21c` |
| `docs/PHASE5_5_CATEGORY_SPECIALISTS.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `6622b5f124ab` |
| `docs/PHASE5_UI_UX.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `7e24f41fc974` |
| `docs/PHASE6_1_FLOWERS_RECOVERY.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `fdd1512c6192` |
| `docs/PHASE6_MULTI_DOMAIN.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `b5b167ee2a71` |
| `docs/PHASE7_1_INTEGRATION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `4adb152f72a6` |
| `docs/PHASE7_1_SPECIALIST_OPTIMIZATION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `43133e4bf4fe` |
| `docs/PHASE8_1_FINAL_REFINEMENT.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `b4b878fbfbee` |
| `docs/PHASE8_SUPER_RESOLUTION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `31e449ec9b2d` |
| `docs/PHASE9_1_UI_REFINEMENT.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `da55a276f93e` |
| `docs/PHASE9_2_COMPREHENSIVE_AUDIT.md` | Audit document | Self-referential record | - | Markdown readability |
| `docs/PHASE9_2_FILE_INVENTORY.md` | Audit document | Self-referential record | - | Markdown readability |
| `docs/PHASE9_2_HISTORICAL_RECONCILIATION.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `a0f4dc7ab2d6` |
| `docs/PHASE9_LATENT_SPACE_EXPLORER.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `183d8c7c206b` |
| `docs/START_NEXT_WEEK.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `0179068fd135` |
| `docs/development/2026-12-12.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `e65cf22ac43d` |
| `docs/screenshots/phase5/after-analytics.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `d3f46be8a3ff` |
| `docs/screenshots/phase5/after-laptop.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `0a26b9cd26ee` |
| `docs/screenshots/phase5/after-overview.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `2eb85ae4c8b0` |
| `docs/screenshots/phase5/after-small.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `b9bb8055074d` |
| `docs/screenshots/phase5/after-studio-desktop.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `44935f01c5a7` |
| `docs/screenshots/phase5/before.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `4007bffd8576` |
| `docs/screenshots/phase5_1/analytics.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `6a7c1f64afc7` |
| `docs/screenshots/phase5_1/expanded-preview.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `04a7ac96dec2` |
| `docs/screenshots/phase5_1/gallery.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `623bd80da611` |
| `docs/screenshots/phase5_1/models.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `3570725a5b85` |
| `docs/screenshots/phase5_1/overview.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `3d866c318f88` |
| `docs/screenshots/phase5_1/settings.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `e9729ce80da5` |
| `docs/screenshots/phase5_1/studio-empty.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `db7b3a231b0b` |
| `docs/screenshots/phase5_1/studio-four.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `b5cb224a7b61` |
| `docs/screenshots/phase5_1/studio-one.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `b8a4adc884fe` |
| `docs/screenshots/phase5_1/studio-sixteen.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `dff8cbb1179c` |
| `docs/screenshots/phase5_1/viewport-1024x768.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `5c059b35aa03` |
| `docs/screenshots/phase5_1/viewport-1280x800.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `fb42cef91b16` |
| `docs/screenshots/phase5_1/viewport-1440x900.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `20a5ac8d4139` |
| `docs/screenshots/phase5_1/viewport-1920x1080.png` | Binary integrity verified | No decode error | See audit report | PNG integrity; SHA-256 `343e3ef76585` |
| `frontend/README.md` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `90e38622057c` |
| `frontend/index.html` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `bf37897ad2c5` |
| `frontend/package-lock.json` | Dependency lock integrity verified | See audit report | See audit report | JSON parse; SHA-256 `4dad9298b5d9` |
| `frontend/package.json` | Focused manual and automated | No additional issue identified | None | JSON parse; SHA-256 `12fd0c3cd6ba` |
| `frontend/public/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/app/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/app/main.tsx` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `d1e1c967e407` |
| `frontend/src/app/shell.tsx` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `4357bd5b7155` |
| `frontend/src/components/ui/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/components/ui/image-viewer.tsx` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `31955616e72a` |
| `frontend/src/features/analytics/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/features/gallery/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/features/generation/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/features/generation/latent-explorer.tsx` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `00a7f434a13a` |
| `frontend/src/features/models/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/lib/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/styles/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/src/styles/image-viewer.css` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `48c3698611e9` |
| `frontend/src/styles/studio.css` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `b9ce8d58fda8` |
| `frontend/src/types/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `frontend/tsconfig.json` | Focused manual and automated | No additional issue identified | None | JSON parse; SHA-256 `03f1af7f0a19` |
| `frontend/vite.config.ts` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `9dfd4b92dc64` |
| `ml/README.md` | Focused manual and automated | Training output guidance outdated | Documented safe output | UTF-8 read; SHA-256 `402e7619baef` |
| `ml/configs/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/datasets/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/datasets/afhq.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `5ad9eb058e9c` |
| `ml/datasets/audit.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `2c766509f046` |
| `ml/datasets/flowers.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `11e4b63f2579` |
| `ml/diffusion/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/gan/contract.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `9ed5abb9eeba` |
| `ml/gan/evaluation/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/gan/evaluation/blinded_grid.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `8abb5e9f8304` |
| `ml/gan/evaluation/category_proxy.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `adb9ff748010` |
| `ml/gan/evaluation/compare_samples.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `122e9ffb77f9` |
| `ml/gan/evaluation/expanded.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `4a432bd08e24` |
| `ml/gan/evaluation/flowers-milestones-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `6412087c2676` |
| `ml/gan/evaluation/flowers-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `6a5c8fb89bd9` |
| `ml/gan/evaluation/flowers.py` | Focused manual and automated | Training feature cache could be stale | Use versioned fingerprinted cache | Python AST; SHA-256 `eb439950c080` |
| `ml/gan/evaluation/flowers_audit.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `c291ef8937c5` |
| `ml/gan/evaluation/flowers_cpu.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `05ea846ee294` |
| `ml/gan/evaluation/highres_category.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `67e648da4e74` |
| `ml/gan/evaluation/highres_compare.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `4bd373e6ce41` |
| `ml/gan/evaluation/highres_weights_grid.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `bb408687ed19` |
| `ml/gan/evaluation/phase3.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `e29dfa32b67b` |
| `ml/gan/evaluation/phase3_neighbors.py` | Focused manual and automated | Cache lacked content/weight identity | Added versioned fingerprinted cache | Python AST; SHA-256 `13fcae99d90f` |
| `ml/gan/evaluation/phase8_1_audit.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `001874d167f6` |
| `ml/gan/evaluation/phase8_1_compare.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `43f9a5c18989` |
| `ml/gan/evaluation/phase8_1_drift.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `23d29b10f9e2` |
| `ml/gan/evaluation/phase8_1_effect.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `31b2ac996567` |
| `ml/gan/evaluation/quality_audit.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `a3686577aadf` |
| `ml/gan/evaluation/specialist-milestone-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `bcef45087888` |
| `ml/gan/evaluation/specialist-one-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `d05f8f6b1bc2` |
| `ml/gan/evaluation/specialist.py` | Focused manual and automated | Read unfingerprinted legacy cache | Use versioned fingerprinted cache | Python AST; SHA-256 `65e591297105` |
| `ml/gan/evaluation/specialist_blind.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `0962ee47e034` |
| `ml/gan/evaluation/specialist_candidate_cpu.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `11ee313cf543` |
| `ml/gan/evaluation/specialist_cpu.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `7c64fdd0e084` |
| `ml/gan/evaluation/specialist_integrity.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `9d8993df14bb` |
| `ml/gan/evaluation/specialist_milestone.py` | Focused manual and automated | Training and validation cache identity weak | Use versioned fingerprinted caches | Python AST; SHA-256 `00138bce57fa` |
| `ml/gan/evaluation/specialists-early-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `3194d92dd674` |
| `ml/gan/evaluation/specialists-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `1ea34fb7a82c` |
| `ml/gan/evaluation/verify.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `a549d6f266dc` |
| `ml/gan/models/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/gan/models/conditional.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `b5bb458dd046` |
| `ml/gan/models/flowers_transfer.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `1dfc89d2e4d6` |
| `ml/gan/models/highres.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `d0dc5440341a` |
| `ml/gan/training/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/gan/training/baseline-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `f0598ea3c8e4` |
| `ml/gan/training/baseline.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `0aac3fba5fa3` |
| `ml/gan/training/diffaugment.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `7b0644273ab3` |
| `ml/gan/training/flowers-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `3d202bbd2bc4` |
| `ml/gan/training/flowers.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `d43357d16412` |
| `ml/gan/training/highres-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `9055d3bc31db` |
| `ml/gan/training/highres.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `6a9de9525f09` |
| `ml/gan/training/refine-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `b4d00d86a198` |
| `ml/gan/training/refine.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `0716c2cee413` |
| `ml/gan/training/specialist-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `02df9c24880e` |
| `ml/gan/training/specialist.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `39de18c2d38b` |
| `ml/gan/training/train-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `8cd25aa320e3` |
| `ml/gan/training/train.py` | Focused manual and automated | Default could overwrite active model | Separate default; explicit overwrite | Python AST; SHA-256 `32359ff4470c` |
| `ml/notebooks/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `ml/sr/__init__.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `f2fbc4a6469f` |
| `ml/sr/data.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `58eca4d6419a` |
| `ml/sr/evaluate.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `d121d3d07140` |
| `ml/sr/fingerprint.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `5888da7bb42a` |
| `ml/sr/model.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `74cc1044e021` |
| `ml/sr/plot.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `41369d30ce4f` |
| `ml/sr/preview.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `d7c6ca4f35e2` |
| `ml/sr/train-wsl2.sh` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `264628506821` |
| `ml/sr/train.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `d8e6af11e47c` |
| `ml/sr/verify.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `73555d6ababd` |
| `requirements/api.txt` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `732bcaa1284d` |
| `requirements/inference-macos-cpu.txt` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `e43b99034f67` |
| `requirements/inference-macos-metal.txt` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `dcd911a4f6ce` |
| `requirements/model.txt` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `6e85078527d6` |
| `requirements/testing.txt` | Focused manual and automated | Browser dependency was undeclared | Added testing profile | UTF-8 read; SHA-256 `c6d6a360fc2a` |
| `requirements/training-wsl2.txt` | Focused manual and automated | No additional issue identified | None | UTF-8 read; SHA-256 `330a41213eb8` |
| `tests/backend/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `tests/backend/model_paths.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `5cf811ec7c1f` |
| `tests/backend/verify_batch.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `59c974b8350f` |
| `tests/backend/verify_flowers_fixture.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `ee66293318ec` |
| `tests/backend/verify_inference.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `d9ef0104720a` |
| `tests/backend/verify_multiresolution.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `b09ca1bce50a` |
| `tests/backend/verify_phase7_1.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `54807f099842` |
| `tests/backend/verify_phase7_1_browser.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `3fac31d4bc6a` |
| `tests/backend/verify_phase9.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `e4bf5857c00e` |
| `tests/backend/verify_phase9_1_browser.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `8fa7acdcb475` |
| `tests/backend/verify_phase9_2.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `8e6d1f9cb4f3` |
| `tests/backend/verify_phase9_browser.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `834d611f718d` |
| `tests/backend/verify_specialists.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `e5864db36554` |
| `tests/backend/verify_studio_browser.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `fc9a653f62b5` |
| `tests/backend/verify_ui_polish.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `cab3805abd20` |
| `tests/ml/.gitkeep` | Empty directory marker | None | See audit report | Empty marker; SHA-256 `e3b0c44298fc` |
| `tests/ml/test_augmentation.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `e753a1093041` |
| `tests/ml/test_checkpoint_retention.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `8ae99b76a370` |
| `tests/ml/test_flowers.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `4d7b95347f7f` |
| `tests/ml/test_flowers_api.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `c401270145c7` |
| `tests/ml/test_flowers_transfer.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `0cbfcea0e8e2` |
| `tests/ml/test_highres.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `b1ee9c8a40d5` |
| `tests/ml/test_loaded_model_identity.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `30175710f9aa` |
| `tests/ml/test_neighbor_cache.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `a38f5014afdb` |
| `tests/ml/test_phase3_metrics.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `7efbe367f0f4` |
| `tests/ml/test_portability.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `4f13b87bd201` |
| `tests/ml/test_registry.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `7911bc60f22b` |
| `tests/ml/test_super_resolution.py` | Focused manual and automated | No additional issue identified | None | Python AST; SHA-256 `b0acf37068da` |
