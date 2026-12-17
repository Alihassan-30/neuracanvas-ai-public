# Phase 9.1: Image viewer and layout refinement

The Latent Explorer and matched specialist comparison now share an image
viewer. Every endpoint, current interpolation preview, and sequence frame is
clickable, as is each comparison image. The viewer preserves the generated
PNG and shows the model identity, SHA-256, epoch and relevant seed and
interpolation metadata. Previous/next controls and arrow keys navigate within
the selected set. Zoom controls, fit-to-screen, native 1:1, browser fullscreen,
and PNG download are available. Escape dismisses the viewer, focus is contained
inside it and returns to the originating image on close. Browsers can decline
fullscreen; the viewer reports this without preventing other controls.

The explorer gives its interpolated image visual priority and uses responsive
larger frame thumbnails. The comparison view removes nested card borders and
excess padding, uses equal square image areas, and stacks images on narrow
screens. Images use `object-fit: contain`. Larger previews use browser display
interpolation; their underlying 64- or 128-pixel source PNGs are unchanged.
Model archives, IDs, backend contracts, and generation logic were not changed.
The ordinary studio gallery retains its existing preview and pixel inspection.

## Screenshots

Authentic Chrome screenshots from the previous Phase 9 service and the new
staging build are saved locally (generated artifacts are not committed):

- `artifacts/generated/phase9-1/before-explorer.png`
- `artifacts/generated/phase9-1/after-explorer.png`
- `artifacts/generated/phase9-1/before-comparison.png`
- `artifacts/generated/phase9-1/after-comparison.png`
- `artifacts/generated/phase9-1/after-viewer.png`

The views use the same cat specialist, seeds 42 and 1000 for exploration, and
seed 42 for the matched comparison. Captures were taken at 1440×900; the page
may be scrolled to show the generated artwork.

## Verification

`tests/backend/verify_phase9_1_browser.py` exercised all three explorer
previews, all eight generated sequence frames and both comparison images;
checked identity, source images, focus restoration, trapped Tab navigation,
arrow keys, Escape, zoom, 1:1, fit and real fullscreen entry/exit in headless
Chrome; and downloaded a PNG and compared its bytes to the original. It
checked equal square comparison image areas and absence of horizontal overflow
at 1920×1080, 1440×900, 1280×800, 1024×768 and 390×844. The mobile
comparison stacked vertically, and the explorer's primary image retained
prominence at each tested width.

The Phase 9 API and browser regressions passed, including deterministic
interpolation, native dimensions and export reproduction for all three
specialists. The Phase 7.1 comparison browser regression passed for all three
categories, ZIP and JSON exports and history. The existing studio and UI polish
browser regressions passed, including gallery, regeneration, offline operation,
keyboard focus, contrast and responsive checks. All 19 existing ML tests and
the React production build passed.

The updated isolated staging studio listens at `http://127.0.0.1:8008/`.
The prior services remain running on their original ports. This is local
Windows/Chrome verification, not a claim of testing on macOS or every browser.
No training was performed. No new model is promoted or deployed by this phase.
