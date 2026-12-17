# Phase 9.3 asset and rights inventory

> Historical record of the private development repository. This public source edition excludes eleven of the screenshots discussed below; see [edition notes](PUBLIC_SOURCE_EDITION.md).

Scope: all fetched Git refs and their reachable paths at the start of this
review. The file list was obtained with `git log --all --name-only`, not just
the current tree; LFS listed no objects and there were no release attachments
or Actions artifacts. File extensions and source notices were reviewed, but
this cannot prove the authorship of every text or code fragment.

## Committed material and separately installed dependencies

| Material | Location and provenance | Terms or obligation |
| --- | --- | --- |
| Inter typeface as rendered in screenshots | Screenshot PNGs listed below. The font files themselves are not committed; `@fontsource/inter` 5.3.2 is installed using the lockfile. | Inter Project Authors; SIL OFL 1.1. Full notice in [third-party notices](THIRD_PARTY_NOTICES.md) and the built frontend's `THIRD_PARTY_NOTICES.txt`. |
| Lucide/Feather icons as rendered in screenshots | Screenshot PNGs listed below. `lucide-react` 1.91.0 is separately installed, with icons bundled at build time. | Lucide ISC; some icons derive from Feather under MIT. Both original notices are included in the same notices file. |
| GAN-generated animal imagery | Eleven screenshot PNGs listed below. Phase 5 and 5.1 describe real local GAN generations; labels identify model, category and seed. | AFHQ training data is NAVER CC BY-NC 4.0; preserve Choi et al. citation, dataset link and noncommercial restrictions in [data attribution](../data/README.md). The legal relationship between trained-model output and dataset rights is not established by the dataset notice or image appearance. |
| AFHQ photos and model archives | No image dataset or `.keras`/`.h5`/`.pt` archive path was found in reachable Git history. Local datasets and weights remain excluded. | Do not distribute them as part of Git. Users must independently comply with upstream terms. |
| Five-class `flower_photos` dataset | Not committed. Phase 6 identifies the archive hash, five labels and original `LICENSE.txt`; the [TensorFlow tutorial](https://www.tensorflow.org/tutorials/load_data/images) identifies the archive. | The local original license lists photographers and CC BY 2.0; retain photographer-specific attribution whenever photos are distributed. This is not Oxford 102 Flowers. |
| License text | `docs/THIRD_PARTY_NOTICES.md` and `frontend/public/THIRD_PARTY_NOTICES.txt` reproduce the notices supplied by the Inter, Lucide/Feather, and Meta packages listed here. | The original license and copyright notices are preserved; the public copy is included in frontend builds. |
| Other npm and Python packages | External dependencies specified in manifests and lockfiles, not vendored source in the repository. | Each installed package retains its own license. A Vite production-build module inventory found `@fontsource/inter`, `lucide-react`, `react`, `react-dom`, and `scheduler`; their notices are retained. Recheck the inventory when dependencies or build inputs change. |

The separate `experiment/advanced-image-fidelity` branch describes the NVIDIA
StyleGAN2-ADA license but its report explicitly says its source and weights
were not integrated. References to research papers are citations, not copies
of their source implementations. Source authorship for every historical code
fragment cannot be independently proven solely from the repository.

## Screenshot provenance by path

Commit `73ade4b04f6fbba26326b1c6e1748ddddf8ab8ff` introduced these six
Phase 5 screenshots. The phase report says they were captured from the local
Chrome studio. `after-laptop.png` and `after-studio-desktop.png` visibly show
locally generated animal outputs; `after-analytics.png`, `after-overview.png`,
`after-small.png` and `before.png` show the UI without animal photographs.
All are under `docs/screenshots/phase5/`.

Commit `fd2b0a7c77de08b32d2c6bea4ec412f6f892b335` introduced these fourteen
Phase 5.1 screenshots under `docs/screenshots/phase5_1/`. The phase report
identifies them as local Chrome captures and says displayed images were real
generated outputs:

| File | Visible content |
| --- | --- |
| `analytics.png` | UI and graph |
| `expanded-preview.png` | Generated cat output, model and seed |
| `gallery.png` | Generated cat outputs |
| `models.png` | UI and model metadata |
| `overview.png` | UI and history metadata |
| `settings.png` | UI |
| `studio-empty.png` | Empty UI |
| `studio-four.png` | Four generated cat outputs |
| `studio-one.png` | One generated cat output |
| `studio-sixteen.png` | Sixteen generated cat outputs |
| `viewport-1024x768.png` | Generated cat output |
| `viewport-1280x800.png` | Generated cat outputs |
| `viewport-1440x900.png` | Generated cat outputs |
| `viewport-1920x1080.png` | Generated cat outputs |

All 20 PNGs were individually inspected at original size. No screenshot was
identified as containing an actual AFHQ or Flowers source photograph; this is
based on the visible content, captions and contemporary documentation, not a
pixel-by-pixel comparison with the entire training dataset. No dataset
photographs are committed as separate image files.

## Specific outstanding obligations

1. Confirm whether publishing the eleven screenshots containing AFHQ-trained
   GAN outputs is permitted under applicable rights and the planned use. If
   clearance cannot be established, removing them from the current tree is
   insufficient: both introduction commits remain reachable. A source-only
   public repository created from a clean export, after owner approval, could
   exclude these files while the original repository and all history remain
   private. No history rewrite, branch deletion or new repository is authorized
   by this proposal.
No source-code license is required merely to make the owner's own code visible;
none has been added. No specific unlicensed copied source was identified, and
no legal conclusion about generated outputs is implied.
