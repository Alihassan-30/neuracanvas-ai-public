# Phase 7.1: Experimental specialist integration

The three Phase 7.1 EMA checkpoints are available as **experimental research
candidates**. They do not replace the epoch-5 IDs or the 64-pixel default.
The original and optimized models can be selected individually, or compared
side by side using the same category, base seed and consecutive seed sequence.
The UI shows model identity, native resolution, epoch, SHA-256 prefix, status
and KID from the backend. Full hashes are available in the Models page and API.

| Category | Experimental ID | Archive path under repository | Epoch | SHA-256 |
|---|---|---|---:|---|
| Cat | `afhq-specialist-cat-epoch-25` | `artifacts/checkpoints/phase7-1-cat/generator-ema-025.keras` | 25 | `0ec180778a414456152a8a2cc3c921ae9cb875a3bb65502956653d9361e8610a` |
| Dog | `afhq-specialist-dog-epoch-20` | `artifacts/checkpoints/phase7-1-dog/generator-ema-020.keras` | 20 | `dde294c11d32016ebea65ee52d7f7d7fee991926fdbe4204f3ea50bb337a46b6` |
| Wild | `afhq-specialist-wild-epoch-15` | `artifacts/checkpoints/phase7-1-wild/generator-ema-015.keras` | 15 | `0c7065727bf979688d87c7feb2d061a71ebb659db3d7ea5c5007dec77833af3d` |

All three archives load as `afhq_cgan_128_v1`, with 128 latent inputs,
128×128 RGB outputs and original label indices cat=0, dog=1, wild=2. Each
archive exposes only its supported category. The registry validates the SHA-256
and model signature; inference hashes and loads the same byte snapshot, so the
response hash identifies the model actually loaded. The two-model cache and
default checkpoint are unchanged. KID metadata is included only when its
recorded model hash matches the archive; the compact evaluation record is
derived from the 512-sample seed-77102 reports in Phase 7.1.

| Category | Original KID | Candidate KID |
|---|---:|---:|
| Cat | 0.1120 | 0.0729 |
| Dog | 0.2555 | 0.1615 |
| Wild | 0.0744 | 0.0551 |

KID is a distribution metric, not accuracy or a visual-quality percentage.
The AFHQ validation photographs had been used in previous evaluations and
are not an untouched final benchmark. See `PHASE7_1_SPECIALIST_OPTIMIZATION.md`
for the complete method and limitations.

## Comparison and observations

Each category has 16 matched pairs for seeds 42–57, saved as native 128×128
PNG files under `artifacts/generated/phase7-1-integration/{category}/{model-id}/`.
Labeled native-size grids are `cat-comparison.png`, `dog-comparison.png` and
`wild-comparison.png` in the parent directory. No enhancement, sharpening or
resizing was applied to source PNGs. The browser uses ordinary interpolation
for enlarged previews and preserves the existing optional pixel inspection.

The matched comparisons show modest changes rather than a consistent visual
transformation: some dog faces and muzzles become more distinct while others
remain blurred or distorted; cat eye and facial details vary by seed, with
painted fur still visible; wildlife remains predominantly big cats with some
mixed species features and indistinct eyes. Colors and identity can shift
between checkpoints. The selected seeds show variation but are not a diversity
study or evidence of uniform improvement. The browser history is local to its
origin and separate from the experimental port; no exported screenshot
metadata or recoverable earlier history was available to identify the latest
screenshot seeds. The fixed range includes the previously used test seeds 42
and 49, without asserting that they match those screenshots.

The comparison result supports up to 16 pairs. A separate comparison ZIP
endpoint accepts up to 32 PNGs; the existing ZIP endpoint retains its 16-file
limit. Individual PNG downloads and JSON metadata exports remain available.
The studio screenshot and category screenshots are in
`artifacts/generated/phase7-1-integration/`.

## Isolation and verification

The stable server on port 8000 was not restarted. The experimental backend
uses port 8005 and a separately built frontend directory, so building the
experimental interface does not overwrite `frontend/dist` served by the stable
instance. To run the experimental studio from PowerShell at the repository root
after installing dependencies and model artifacts:

```powershell
Push-Location frontend
npm run build -- --outDir ../artifacts/phase7-1-integration-dist
Pop-Location
$env:NEURACANVAS_FRONTEND_DIST = (Resolve-Path 'artifacts/phase7-1-integration-dist').Path
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8005
```

Open `http://127.0.0.1:8005/`. The experimental build and generated samples
are local ignored artifacts; weights and datasets are not committed. The
existing port 8000 process continued to report the original default SHA-256
`33fe90f21162c48047ceb72fed6691885165b3f7190f7a3347860b43a0fd342a`.

On this Windows machine, the 17 ML tests and React production build passed.
The specialist integration test verified 16 direct/API PNGs per category and
checkpoint, loaded hashes and epochs, unsupported category rejection, batch
sizes 1–16, and exact contents of 32-image ZIPs. The headless browser test
verified the three comparison controls, displayed hashes, epochs and KID,
manual and automatic matched seeds including wraparound, 16 pairs, JSON export,
ZIP download, native PNG dimensions and history. Existing batch, direct/API,
multi-resolution, specialist, studio browser, UI and isolated Flowers fixture
regressions passed against the experimental service. Browser screenshots were
captured locally. macOS and the target ThinkPad have not been tested.
