# Phase 8.1: Controlled final specialist refinement

## Audit and hypothesis

This branch starts at `98c3dc4`. The Phase 8 super-resolution model remains
a research artifact and was neither trained nor integrated. The selected
Phase 7.1 specialist checkpoints were restored in full, including raw and EMA
generators, discriminator, both Adam optimizers, epoch and TensorFlow RNG. On
CPU, each restored EMA produced exactly the same outputs as its `.keras`
export for eight matched latent vectors. The manifests matched the current
category file lists. Original checkpoint IDs and archive hashes:

| Category | Epoch | EMA SHA-256 | G/D optimizer iterations |
|---|---:|---|---:|
| Cat | 25 | `0ec180778a414456152a8a2cc3c921ae9cb875a3bb65502956653d9361e8610a` | 53,825 / 53,825 |
| Dog | 20 | `dde294c11d32016ebea65ee52d7f7d7fee991926fdbe4204f3ea50bb337a46b6` | 51,690 / 51,690 |
| Wild | 15 | `0c7065727bf979688d87c7feb2d061a71ebb659db3d7ea5c5007dec77833af3d` | 50,205 / 50,205 |

All 14,630 training JPEGs decoded with Pillow without errors; all had RGB
mode and minimum dimensions 512×512. This does not prove ideal framing or
label correctness. A deterministic 16-image training sample per category is
in `artifacts/metrics/phase8-1-audit/`. Inspection showed varied dog views
and, in the wildlife sample, big cats and fox/wolf-like animals; the latter is
not a measured species distribution. No specific corrupted or badly framed
group was established, so no data was removed or altered.

The original generator/discriminator use the existing native 128×128
architecture, three-way labels, RGB bilinear resize with antialiasing and
[-1,1] normalization, fixed DiffAugment, R1 gamma 10 every 16 discriminator
updates, Adam 0.0002 for both networks, and EMA 0.999. The dog epoch-20
mean training logits were +.238 real and −.236 fake (augmented); on a separate
small unaugmented diagnostic the discriminator mean logits were +.565 for 32
train photos, +.637 for 32 validation photos, and +.174 for 32 raw generated
samples. These tiny samples do not establish discriminator balance or absence
of overfitting. The previous limited nearest-neighbor screen and repeated
validation KID likewise cannot rule out memorization. Validation photos have
been reused across prior phases and are not an untouched final test set.

For 32 fixed latent vectors, mean absolute output changes on the [-1,1] scale
between dog epochs 15→20 and 20→25 were .269/.274 for raw weights versus
.135/.136 for EMA. EMA is designed to smooth weights, so this difference is
not proof of excessive learning rate or a cause of facial defects. Together
with visually less stable raw outputs and persistent dog anatomy defects, it
motivated a **testable hypothesis**, not a diagnosed root cause: halving only
the generator learning rate might reduce volatility and improve geometry.
There was no equally specific, evidenced intervention for cat or wildlife, so
neither was trained further.

## Controlled design

Two isolated dog arms started from the exact complete epoch-20 checkpoint.
Before the intervention, byte-level fingerprints of generator, EMA,
discriminator, optimizer variables, counters and RNG matched between arms.
Control retained G/D learning rates 0.0002/0.0002; the candidate changed only
G to 0.0001 after restoring the optimizer state. Both use the same dataset,
category, seed schedule, augmentation, regularization, EMA and architecture.
They continue sequentially through epoch 25 with a 900-second limit per arm,
well under the total 45-minute GPU training budget. Full states, raw/EMA
archives and fixed-seed grids are stored per epoch in separate ignored artifact
directories. The data iterator itself is not checkpointed, so bitwise replay
across processes is not claimed. No architecture, loss, dataset, or stable
application model was changed.

## Training and results

Each arm completed five full epochs (23,695 image presentations). Epoch-loop
time was 107.8 seconds for control and 108.8 seconds for reduced-G, totaling
about 3.6 minutes; this excludes startup, export and evaluation. TensorFlow
allocator peaks were 2,120.9 and 2,114.5 MiB, excluding other allocations.
Losses and gradient norms remained finite. Saved epoch-25 optimizer state was
read back to confirm the actual G/D rates: .0002/.0002 for control and
.0001/.0002 for reduced-G. Full epoch metrics and states are in
`artifacts/checkpoints/phase8-1-dog-{control,reduced-g}/`.

For 32 matched old and new per-image seeds, raw mean absolute output change
from epoch 20 was .268 for control and .229 for reduced-G; EMA change was
.128 and .115 respectively. This shows a smaller output displacement over
these five epochs, not proof of a causal fix for anatomy or of lower
step-to-step volatility. The exact seeds were 42–57 and 88000–88015. Their
native 128×128 PNGs are in `artifacts/metrics/phase8-1-comparison/`, together
with the [blinded grid](../artifacts/metrics/phase8-1-comparison/blind-grid.png)
and a separate answer key. Inspection before opening the key did not find a
consistent meaningful improvement in face geometry, eyes, muzzles or texture.
Colors and poses vary, but some samples retain mixed species characteristics,
uneven eyes, blurred noses and painted or distorted fur. This is an
engineering visual review rather than a formal blinded human study.

The existing MobileNetV2 KID protocol was used on the same previously used
500 dog validation photos; category agreement is a nearest-validation-feature
proxy, not classification accuracy. Feature cosine and the first 32 samples'
nearest-training cosine are limited diagnostics, not proofs of diversity or
absence of memorization. The new 512-vector latent seed 88111 was fixed before
evaluation; seed 77101 reuses a prior 128-vector tuning comparison.

| Model | Seed / count | KID ↓ | Mean pairwise feature cosine | Dog proxy matches | Max nearest-training cosine, 32 |
|---|---|---:|---:|---:|---:|
| Source epoch 20 | 77101 / 128 | .12220 | .39567 | 119 | .79475 |
| Control epoch 25 | 77101 / 128 | .12478 | .39273 | 123 | .79776 |
| Reduced-G epoch 25 | 77101 / 128 | .12974 | .38920 | 119 | .77155 |
| Source epoch 20 | 88111 / 512 | .15159 | .40354 | 470 | .81832 |
| Control epoch 25 | 88111 / 512 | .14428 | .40267 | 476 | .82137 |
| Reduced-G epoch 25 | 88111 / 512 | .15066 | .39767 | 477 | .80025 |

These differences are descriptive on a repeatedly used photo reference set;
they are not a demonstration of photographic realism. Neither the numerical
results nor the matched images justify replacing or registering a new model.
The existing cat-25, dog-20 and wildlife-15 models remain selected for final
human review. No new candidate was promoted. The research EMA archives are:

* Control epoch 25: `artifacts/checkpoints/phase8-1-dog-control/generator-ema-025.keras`,
  SHA-256 `1cd59efff2b70220d8699310c6f3988a3d8035d5ace7e9819d6b851c599594db`.
* Reduced-G epoch 25: `artifacts/checkpoints/phase8-1-dog-reduced-g/generator-ema-025.keras`,
  SHA-256 `05d941a2ac2bd4dad4087747cfb8335ce1fe3d7768aa2d075fc32294f39f491d`.

Both research archives loaded on Windows CPU with correct metadata, produced
exactly repeatable native 128×128 RGB PNGs, matched direct model pixels and
rejected other categories. Their first single-image calls after model load
were approximately .112 and .113 seconds in one run; timings are not
guarantees. Original selected state data/index and EMA hashes, plus the
Phase 8 SR archive checksum, were rechecked unchanged after training.

## Regression verification and limitations

The 19 ML tests and the isolated React production build passed. On a separate
port-8007 staging service, existing batch, direct/API, multiresolution,
specialist, Flowers fixture and Phase 7.1 integration regressions passed,
including 1–16 image batches, exact PNGs, comparison ZIP and JSON exports.
The isolated browser checks passed generation, model switching, gallery,
history, regeneration, downloads, accessibility and offline asset loading.
They exercise registered existing models, not an unregistered refinement arm.
The previously running services were not restarted or modified. Checkpoints,
datasets and generated grids remain local ignored artifacts. Native macOS and
the target ThinkPad were not tested. No subsequent training phase was started.
