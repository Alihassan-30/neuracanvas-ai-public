# Phase 9.2 repository audit and reconciliation

The audit branch starts from approved Phase 9.1 commit
`3664f3dd21fc80e93017ff54ac16f32bb9759af2`; the continuation starts from
`957bc8a`. The continuation's code and tests are commit `6f662ea`. This report records the review and its limits. No absolute claim
that undiscovered defects do not exist is possible.

## Scope and file accounting

[File inventory](PHASE9_2_FILE_INVENTORY.md) accounts for 205 baseline and audit
files: 147 human-authored files received focused manual and automated review,
35 empty directory markers and 20 PNG screenshots received integrity checks,
one dependency lock was verified through parsing, `npm ci` and audit, and two
self-referential audit documents were reviewed as records. Python AST/JSON
parsing and UTF-8 reading were used where applicable. All tracked shell scripts
passed `bash -n` on WSL. A narrow
scan for conflict markers and common GitHub token/private-key patterns found no
matches. Manual review does not prove absence of every defect, secret type or
platform incompatibility. Historical numerical results were reviewed in their
documented context, but not independently reproduced in full.

## Git and history

`origin` is `https://github.com/Alihassan-30/neuracanvas-ai.git`. Fetch and
remote branch inspection confirmed `origin/feature/image-viewer-refinement`
points to the approved full SHA above. Phase 9, 8.1, 8, 7.1 and earlier work
are its ancestors. `origin/main` is `638c1d2`; it was not merged or changed.
There were no local modifications, untracked files or staged changes at the
start. The remote had no pull requests, GitHub issues or release tags at audit
time. Ignored datasets, checkpoints, generated files, virtual environments and
node modules were not added to Git. The clean source export described below
contains no model archives by design.

The separate `experiment/advanced-image-fidelity` branch contains 27 added
files and three modified files relative to its fork point. Each has now been
individually classified in [the historical reconciliation](PHASE9_2_HISTORICAL_RECONCILIATION.md).
The three research reports were copied verbatim to this branch. The remaining
experimental scripts and architecture changes remain on the research branch;
the working trainer was not replaced. Historical metrics were not reproduced.

## Findings and fixes

The initial audit identified seven findings; six were corrected and the
historical reconciliation was subsequently completed:

1. The registry deserialized model bytes before confirming their checksum.
   Registered archive hashes are now checked against the same byte snapshot
   before Keras loading. A regression verifies that mismatched bytes never
   reach deserialization. The deliberately configured `GAN_CHECKPOINT` override
   remains an explicit local operator override without a registry checksum.
2. A matching-hash but malformed model archive could raise an unhandled error
   during discovery or loading. Discovery now skips invalid archives, while
   loading returns a generic 503. Regression tests exercise both paths.
3. Model detail responses exposed absolute archive paths, and historical
   training configuration could embed other local paths. The public response
   no longer includes `model_path`, and nested absolute training paths are
   redacted. Direct-inference tests use the local registry instead of an API
   filesystem path. This intentionally changes the detail response schema.
4. The single-image seed schema silently coerced strings, booleans and some
   numeric inputs. It now requires an integer in the supported range, matching
   batch and interpolation behavior. Invalid requests are tested.
5. Browser regressions relied on an undeclared `websocket-client` package.
   `requirements/testing.txt` now specifies it alongside inference packages.
6. The root README incorrectly said no additional dataset had been introduced,
   and the backend README described all generation as 64×64. They now describe
   Flowers as unpromoted research, the actual model cache, native output sizes,
   APIs and externally supplied artifacts. `backend/app/model_registry.json`
   supplies paths and SHA-256 hashes; no archive distribution service exists.
7. The historical research files were absent from the approved branch. They
   are now individually classified, and the three reports have been preserved
   on this branch. No experimental trainer was imported or deleted.

The continuation found an eighth issue: the basic GAN training command defaulted
to the live `gan_generator.keras` path and could overwrite a working model.
Its default now targets a separate `new-training` directory and an existing
output is rejected before training unless `--overwrite` is explicitly supplied.
A regression uses a sentinel file to verify the existing output is preserved.
The check is performed before training; it is not an exclusive filesystem lock
against another process creating or replacing the destination later.

A ninth issue affected `ml/gan/evaluation/phase3_neighbors.py`, Flowers and
specialist research evaluators: old training caches did not verify actual
image bytes or extractor weights, while a specialist validation cache depended
on file size and modification time. New versioned caches hash actual bytes,
extractor weights, paths and preprocessing protocol; they are regenerated on
mismatch and files are checked again after extraction. The historical caches
remain untouched. Tests cover changed bytes, extractor identity, protocol,
normalization mode, corruption and mutation during extraction. Previously
reported screening results have not been recomputed.

## Model and API verification

The actual installed archives were hashed and independently loaded on CPU.
Their identities, epochs, 128-dimensional inputs, supported categories,
native RGB dimensions and finite outputs were checked against the API:

| Model | Epoch | Native size | SHA-256 |
|---|---:|---:|---|
| DiffAugment default | 50 | 64×64 | `33fe90f21162c48047ceb72fed6691885165b3f7190f7a3347860b43a0fd342a` |
| Cat specialist | 25 | 128×128 | `0ec180778a414456152a8a2cc3c921ae9cb875a3bb65502956653d9361e8610a` |
| Dog specialist | 20 | 128×128 | `dde294c11d32016ebea65ee52d7f7d7fee991926fdbe4204f3ea50bb337a46b6` |
| Wildlife specialist | 15 | 128×128 | `0c7065727bf979688d87c7feb2d061a71ebb659db3d7ea5c5007dec77833af3d` |

Direct/API PNGs matched exactly for multiple seeds. Latent endpoint matches,
3/8/16-frame sequences, deterministic repeat, category and seed validation,
ZIP contents, JSON reproduction, unsupported models, ZIP path traversal and
concurrent repeat requests passed. Existing batch tests covered 1/2/4/8/16.
The default registry ID and model archives remain unchanged. Flowers and the
super-resolution model are not registered as approved production generators.

## Tests and security checks

- 27 ML unit tests passed, including the original 19, three registry tests,
  two training-output tests and three cache tests. The
  output-preservation test's first run failed due
  to a missing test import; the import was corrected and the suite passed on
  rerun. TypeScript checking and the React production build passed.
- Phase 9.2 API validation, Phase 9 inference and browser, Phase 9.1 viewer,
  Phase 7.1 specialist comparison API/browser, specialist routing, batch,
  multiresolution, direct inference, studio browser and UI polish regressions
  passed. The isolated Flowers fixture passed using the system Python with
  `websocket-client`, its temporary registry and an unpromoted research model.
- The first Flowers-fixture attempt in `.venv` failed because that environment
  lacked `websocket-client`; the declared testing profile and the successful
  system-Python run are recorded above. No test was disabled or weakened.
- A clean `git archive` export of code commit `ad22db0` successfully ran
  `npm ci` and the frontend build in a separate temporary directory. This did
  not verify a fresh Python installation or model operation without externally
  supplied archives.
- `npm audit` reported zero known findings for the lockfile including dev
  dependencies. `pip-audit` on Windows reported no known findings for the
  inference and testing profiles. The macOS Metal requirements scan completed
  on Windows, so macOS-only marker dependencies were not fully assessed.
  The WSL CUDA training requirements scan failed on Windows because Linux NCCL
  has no matching Windows distribution; a retry on WSL with Python 3.12
  reported no known findings. No package versions were blindly upgraded.
- The app has no CORS middleware and the staging Uvicorn instance binds to
  loopback. It has no authentication or general HTTP request-body/rate limit;
  keep it local. This was not assessed as an internet-facing service.

The first continuation rerun could not reach the earlier port-8009 staging
process, which was no longer listening; a new isolated instance was started on
the free port and the API and browser regressions were rerun.

The browser and API tests used Windows CPU and headless Chrome. Native macOS,
the target ThinkPad, other browsers, comprehensive accessibility testing,
full dependency/profile compatibility and comprehensive penetration testing
were not verified. Automated secret scanning was limited to the patterns above.
AFHQ validation data has been reused throughout research and is not an
untouched final benchmark. Research quality limitations remain documented.

## Board and acceptance status

The Engineering Board was inspected. The existing Phase 9 and 9.1 entries
remain Done; the older latent-interpolation planning entry was reconciled with
Phase 9 and marked Done. Phase 8.1 remains in Testing pending final model
selection. The Phase 9.2 audit entry was updated after verification. No release tag, pull request
or merge into main was created. The isolated audit staging URL is
`http://127.0.0.1:8009/`; pre-existing services were left in place.

All tracked files and all 30 historical changes have been reviewed and the
listed regressions passed. No unresolved critical or high-severity issue was
identified in this local review. Phase 10 may be considered after user approval;
the platform, historical evaluation and broader security limitations above
remain open and must not be presented as verified deployment acceptance.
