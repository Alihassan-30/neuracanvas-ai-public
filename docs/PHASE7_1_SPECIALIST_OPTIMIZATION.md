# Phase 7.1: Extended AFHQ specialists

## Preservation and starting point

This research branch begins at `0c7e9b3`. It preserves the shared 64-pixel
DiffAugment and 128-pixel R1 generators, all three original specialist
identities, Flowers research and the existing application. Failed Flowers
models are not exposed. Ports 8000 and 8001 were not restarted. Local datasets,
checkpoints, and generated grids remain outside Git.

For each category, `specialist_integrity.py` restored the complete
`phase5-5-{category}/state/ckpt-5` into matching raw generator, EMA,
discriminator, both Adam optimizers, epoch and TensorFlow RNG. It verified the
category mapping and compared every original manifest path with the current
category dataset. The restored epoch is 5 in all three cases; optimizer
iterations were 47,235 dog, 47,365 cat and 47,235 wildlife. Original EMA
identities:

| Category | Images/epoch | Epoch-5 EMA SHA-256 |
|---|---:|---|
| Dog | 4,739 | `530d2d65b3640d8de13a88005048142656e045da489613fada660effddb16a35` |
| Cat | 5,153 | `ac00ed6ee11a9ee1f71826a87f28909d37512273230d25917701881d987b2ae3` |
| Wild | 4,738 | `a4d21dec40aa4856ce5688849f1d7db9dd0fe7a93d620e27053edd67a2e8fcb7` |

The source states and generator exports were not overwritten. Continuations
use isolated `artifacts/checkpoints/phase7-1-{category}/` directories. The
generator/discriminator architecture, class IDs cat=0, dog=1, wild=2,
normalization, Adam 0.0002, fixed DiffAugment, R1 gamma 10 every 16 steps,
and EMA 0.999 are unchanged. Category manifests are checked before resuming.
The saved TensorFlow RNG and optimizers are restored, but the dataset iterator
and every process-level random/shuffle state were not captured; these are
epoch-boundary continuations, not claims of bitwise exact replay.

The phase 5.5 held-out report confirms shared/specialist KID of
0.2018/0.2265 dog, 0.0914/0.0997 cat and 0.0759/0.0667 wild (512 outputs,
seed 55672). The same 500-per-class AFHQ validation references have been used
for previous checkpoint comparisons; they are not untouched final test data.
Manual baseline grids use shared epochs 50 and 60 and specialist epoch 5 at
the same 32 latent vectors per category. Before continuation, those samples
already showed soft painted fur, some malformed eyes and muzzles, and
wildlife with blended species features.

## Evaluation protocol

Intermediate screening uses 128 latent vectors per model, seed 77101,
MobileNetV2 KID, feature cosine diversity, nearest-validation category proxy,
and nearest-training screening for the first 32 outputs. Validation feature
caches include image name, size, modification time and extractor-weight
fingerprints; this detects common changes but is not a cryptographic hash of
every image. The extractor is the already installed 96-pixel ImageNet
MobileNetV2 and no pretrained generator was downloaded. The proxy is not a
validated classifier, nearest-neighbor screening is limited, and lower KID
does not establish photographic realism. Native 128-pixel outputs and blinded
grids have separate model answer keys and use identical latent seeds across
models. Repeated validation for selection limits statistical independence.
The independent-latent evaluation seed is fixed in advance at 77102, with 512
generated outputs per selected category when feasible; the reference photos
remain the same previously used validation partition.

The provisional research checkpoints chosen for the independent-latent run are
dog epoch 20, cat epoch 25, and wildlife epoch 15. Dog epoch 20 had the lowest
intermediate KID; cat epoch 25 had the lowest. Wildlife epochs 15 and 25 had
nearly identical KID and similar EMA samples; epoch 15 was preferred for the
independent comparison because the later raw samples showed more distortions.
These are evaluation selections, not automatic deployment approvals.

## Completed training

All three continuations completed epochs 6–25, with a complete state and raw
and EMA `.keras` exports at every epoch. Loop time excludes setup, exports and
evaluation; interruptions and the later resumption are not counted as GPU
training time. The session was resumed on December 16 after the cat epoch-25
checkpoint was already complete. There were no non-finite logged losses or
gradient norms. TensorFlow emitted layout-optimizer warnings.

| Category | New presentations | Loop seconds | Overall images/s | Largest TensorFlow allocator peak MiB | Final optimizer iterations |
|---|---:|---:|---:|---:|---:|
| Dog | 94,780 | 506.8 | 187.0 | 2,423.2 | 53,175 |
| Cat | 103,060 | 491.6 | 209.6 | 2,331.2 | 53,825 |
| Wild | 94,760 | 475.2 | 199.4 | 2,226.4 | 53,175 |

Allocator peaks exclude non-TensorFlow allocations and are not total device
memory peaks. One wildlife-training `nvidia-smi` snapshot showed 5,409 of
8,192 MiB in use, including other allocations; it is not a peak measurement.

| Category | Epoch | G/D loss | G/D gradient norm | Real/fake logits | Images/s |
|---|---:|---:|---:|---:|---:|
| Dog | 10 | .826/1.281 | 2.43/6.94 | .226/-.225 | 217.5 |
| Dog | 15 | .823/1.282 | 2.33/6.95 | .227/-.222 | 210.7 |
| Dog | 20 | .832/1.276 | 2.22/7.11 | .238/-.236 | 234.2 |
| Dog | 25 | .841/1.271 | 2.38/7.31 | .256/-.250 | 184.2 |
| Cat | 10 | .832/1.280 | 2.35/7.11 | .242/-.239 | 242.1 |
| Cat | 15 | .828/1.283 | 2.30/6.90 | .236/-.235 | 243.1 |
| Cat | 20 | .818/1.290 | 1.97/6.79 | .223/-.220 | 235.0 |
| Cat | 25 | .824/1.280 | 2.07/6.75 | .230/-.228 | 271.2 |
| Wild | 10 | .881/1.225 | 2.84/6.47 | .338/-.328 | 247.9 |
| Wild | 15 | .886/1.224 | 2.80/6.51 | .341/-.334 | 231.9 |
| Wild | 20 | .889/1.221 | 2.88/6.68 | .351/-.340 | 224.9 |
| Wild | 25 | .886/1.228 | 2.71/6.69 | .344/-.336 | 273.8 |

Every epoch's loss, gradient norms, logits, time and allocator peak are in
`artifacts/checkpoints/phase7-1-{category}/metrics-{epoch}.json`. The original
epoch-5 logs did not record discriminator logits. Raw and EMA fixed-seed
samples for every epoch are in each run's `samples` directory.

## Checkpoint comparisons

Tuning KID, 128 outputs and seed 77101:

| Category | Epoch 5 | Epoch 10 | Epoch 15 | Epoch 20 | Epoch 25 |
|---|---:|---:|---:|---:|---:|
| Dog | .2149 | .1982 | .1596 | .1222 | .1244 |
| Cat | .0930 | .0754 | .0645 | .0580 | .0529 |
| Wild | .0600 | .0469 | .0407 | .0442 | .0405 |

The independent latent seed 77102 used 512 images per model, with the same
previously used validation photos:

| Category | Model | KID | Mean feature cosine | Category proxy / 512 | Max nearest-training cosine / 32 |
|---|---|---:|---:|---:|---:|
| Dog | shared 50 / shared 60 | .2209 / .1818 | .423 / .411 | 466 / 471 | .818 / .821 |
| Dog | specialist 5 / 20 | .2555 / .1615 | .432 / .404 | 468 / 482 | .801 / .804 |
| Cat | shared 50 / shared 60 | .1079 / .0931 | .591 / .583 | 510 / 510 | .857 / .851 |
| Cat | specialist 5 / 25 | .1120 / .0729 | .592 / .588 | 509 / 512 | .858 / .875 |
| Wild | shared 50 / shared 60 | .0862 / .0697 | .501 / .496 | 496 / 502 | .879 / .867 |
| Wild | specialist 5 / 15 | .0744 / .0551 | .484 / .474 | 486 / 497 | .867 / .861 |

These similarity and nearest-neighbor figures are descriptive, and the
nearest-neighbor screen cannot rule out memorization. The full intermediate
category-proxy, diversity and nearest-neighbor results are in
`artifacts/metrics/phase7-1-{category}-{epoch}/metrics.json`; independent
results are in `phase7-1-independent-*`. The dog epoch-10 report uses the
equivalent existing three-model evaluator; other checkpoints use the cached
single-model evaluator and identical feature and preprocessing functions.

Native-size, fixed-seed blinded comparisons and separate answer keys are in
`artifacts/metrics/phase7-1-blind-{dog,cat,wild}/`. The independent seed
grids and their 32 original native PNGs per model are in the corresponding
`phase7-1-independent-*` directories. Inspection found varied recognizable
subjects but no consistent, compelling visual improvement across the matched
samples over all existing candidates. Dog still has asymmetric eyes and
malformed muzzles; cats have uneven eyes and painted fur; wildlife includes
mixed species features and blurred anatomy. Raw samples were generally less
stable than EMA. These observations are an engineering review, not a formal
blinded human preference study; the separate keys permit further review.

No checkpoint is registered or silently substituted. Lower KID alone does not
establish a meaningful visual improvement. Research selections and SHA-256:

* Dog epoch 20: `dde294c11d32016ebea65ee52d7f7d7fee991926fdbe4204f3ea50bb337a46b6`.
* Cat epoch 25: `0ec180778a414456152a8a2cc3c921ae9cb875a3bb65502956653d9361e8610a`.
* Wild epoch 15: `0c7065727bf979688d87c7feb2d061a71ebb659db3d7ea5c5007dec77833af3d`.

Each candidate was loaded on Windows CPU with its metadata and original class
ID. For seed 42, direct model pixels and generated native RGB PNG pixels
matched exactly, repeat PNGs matched, and unsupported labels were rejected.
Individual measured first-image times including first-call work were 0.203 s
dog, 0.114 s cat and 0.094 s wild after model load; they are not guarantees.
Original source checkpoint data, index and EMA hashes matched their recorded
pre-run values after training. The selected candidate files and full states
remain local; they require separate artifact transfer and are not in Git.

## Further review and verification

* Dog: review canine identity, eyes and muzzle failures on the independent
  grid; if work continues, test a single discriminator-training adjustment
  against a fixed matched control and monitor diversity and anatomy separately.
* Cat: review eye alignment and whisker/fur failures; establish a reliable
  facial assessment before proposing a single controlled training change.
* Wild: inspect species coverage and mixed-species faces in the existing
  dataset and outputs before considering conditioning or sampling changes.

These are proposals only. No semantic classification loss or arbitrary
reconstruction target was added. The 17 ML tests and React production build
passed. A separate staging server passed specialist routing, checksum,
direct/API pixels, native dimensions, repeatability, batches, PNG/ZIP export,
browser generation and regeneration, offline assets, navigation, responsive
checks, and the Flowers fixture. Tests exercised the existing registered
models, not the unregistered research selections. The macOS and target
ThinkPad environments were not tested.
