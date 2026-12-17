# Phase 5: studio UI and experience

Phase 4 was preserved at `bfc6c54`; `1da0a5f` is the pre-redesign checkpoint.
This phase changes the frontend and browser verification only. It does not
change backend endpoints, model weights, checkpoint activation, or training.

## Design and navigation

The interface uses a restrained dark workspace: `#101113` background,
`#191b1f` panels, `#22252a` controls, `#292c32` borders, `#c5f477` accent,
and light and muted neutral text. Inter font files and Lucide icons are bundled
locally. The compact shell has a collapsible navigation rail, breadcrumbs,
selected model and periodically checked local-backend status. Smaller windows
use a horizontally scrollable navigation row and a collapsible settings panel.

All navigation entries have working content:

- **Overview:** locally available models, categories and dimensions, selected
  model, connection status, recent local activity and studio access.
- **Studio / Gallery:** dynamic model/category controls, internal checkpoints,
  seed modes, count, generated image cards, preview and individual actions;
  ZIP and JSON export use the existing backend/API behavior.
- **History:** up to 50 browser-local metadata entries, regeneration and a
  confirmation before clearing. Image bytes are retained only for the current
  in-memory gallery, so older history entries are regenerated from their model
  identity, category and seed.
- **Models:** available registry entries, dataset, architecture, category,
  native shape, epoch, latent size, checksum, release status and available KID.
- **Analytics:** genuine full-baseline generator/discriminator loss, recorded
  duration and model evaluation values. KID is labeled as a feature-distribution
  metric, lower only under comparable protocols; protocol names are shown.
- **Settings:** compact navigation, preview size, pixel inspection, default
  count and seed mode, history preference, and actual backend connection.

`frontend/src/app/shell.tsx` contains reusable shell and section components;
`main.tsx` retains generation, gallery, model and history state and contains
the small model configuration, chart and image-card components. Design tokens
and responsive layouts live in `frontend/src/styles/studio.css`. The preview
dialog supports Escape, keyboard focus containment and focus return. Enlarged
previews use normal interpolation unless pixel inspection is enabled; PNG and
ZIP exports retain native pixels. The visual theme is dark only; compact
navigation and preview preferences are persisted locally.

## Screenshots

These are headless Chrome captures of the real local application and generated
outputs, not mockups. They are included in the repository for review:

- [Before](screenshots/phase5/before.png)
- Studio with generated images (omitted from public source edition)
- [Overview](screenshots/phase5/after-overview.png)
- [Analytics](screenshots/phase5/after-analytics.png)
- Laptop viewport (omitted from public source edition)
- [Small viewport](screenshots/phase5/after-small.png)

## Verification

The React TypeScript production build passed; Vite reports harmless ignored
`use client` directives from Lucide. Twelve ML tests passed. Existing direct
inference/API verification passed for both models; the batch API test passed
counts 1, 2, 4, 8 and 16, category and seed validation, exact regeneration,
native PNGs, ZIP contents, internal checkpoints and concurrency.

Headless Chrome tested the actual Windows service at port 8000: both public
models, all three categories and all five batch sizes; exact PNG comparison to
single-image API output; automatic and randomized seeds; overlapping submission
protection; native and enlarged previews, focus return and pixel inspection;
PNG, ZIP and JSON exports; internal checkpoint selection; navigation, local
history/regeneration/clearing, analytics and settings. The desktop, 1024×768
and 390×844 views were captured; the small viewport had no document-level
horizontal overflow. A simulated API failure showed the unavailable state.

Chrome made no external resource requests during the workflow and generation
passed while external HTTPS requests were blocked. Font and icon assets are
bundled with the production build. This verifies the tested local workflow; it
does not substitute for an on-device macOS test. Native macOS execution remains
unverified. The service continues to use the default 64×64 model; experimental
models and their visual limitations remain unchanged.
