# Phase 5.1: workspace polish

This refinement builds on `73ade4b`, retaining the dark theme, lime accent,
navigation, backend contracts, model registry and deterministic generation.
The main workspace and settings pages no longer have fixed maximum widths;
the generation panel widens with the viewport while the creation canvas keeps
the majority of available space. Typography, secondary text, surface borders,
input heights and button spacing have been adjusted across the existing pages.

The image-count control provides 1, 2, 4, 8 and 16 presets and an accessible
custom numeric input constrained to 1–16. The gallery uses dedicated layouts
for one and two results and a responsive grid for larger batches. Images are
displayed at no more than 2.5 times their native width in cards; the expanded
preview remains capped at three times native width. These are display-only
changes: native PNG/ZIP bytes are unchanged. The preview shows the actual model
name, ID, epoch, checksum prefix, category, seed and native dimensions, with
regeneration, download, native-size and pixel-inspection controls. Loading,
completed and error states remain tied to actual requests.

The existing theme remains dark. A light theme was not added because the
existing interface still uses many component-specific colors; presenting an
incomplete second theme would not be reliable. No new dependencies or external
assets were added. Locally bundled fonts and icons are retained.

## Authentic screenshots

These Chrome captures show the running local application and real generated
images. The 16-image capture includes the full scrollable page.

- [Empty studio](screenshots/phase5_1/studio-empty.png)
- One image (omitted from public source edition)
- Four images (omitted from public source edition)
- Sixteen images (omitted from public source edition)
- Expanded preview (omitted from public source edition)
- [Overview](screenshots/phase5_1/overview.png)
- Gallery (omitted from public source edition)
- [Models](screenshots/phase5_1/models.png)
- [Analytics](screenshots/phase5_1/analytics.png)
- [Settings](screenshots/phase5_1/settings.png)
- Viewports: 1920×1080 (omitted from public source edition),
  1440×900 (omitted from public source edition),
  1280×800 (omitted from public source edition), and
  1024×768 (omitted from public source edition).

## Verification

The TypeScript/Vite production build passed. Twelve ML tests, the batch API
regression, direct-inference comparisons and the existing browser regression
passed against the local application. The browser tested both public models,
all categories and batch sizes, exact individual regeneration, exports,
internal checkpoint selection, history, settings, backend failure and local
operation with external HTTPS blocked.

The Phase 5.1 browser check verified preset selection, custom-count validation,
keyboard-visible focus and no document-level horizontal overflow at all four
requested viewport sizes. Sampled text/background contrast ratios were 11.02:1
for field labels, 8.16:1 for model details, 9.80:1 for page descriptions and
6.13:1 for inactive navigation text. These are sampled checks, not a complete
accessibility audit.

The running default remains AFHQ DiffAugment epoch 50 with SHA-256
`33fe90f21162c48047ceb72fed6691885165b3f7190f7a3347860b43a0fd342a`.
No training or dataset changes were made. Native macOS execution remains
unverified.
