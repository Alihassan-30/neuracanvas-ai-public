# Phase 9: Interactive latent space explorer

The explorer uses the installed animal GANs; no model was trained, replaced,
promoted, or converted. The stable 64-pixel model and historical IDs are
unchanged. Flowers and the Phase 8 super-resolution artifact are not part of
the explorer. The selected research checkpoints are cat epoch 25
(`0ec180778a41`), dog epoch 20 (`dde294c11d32`) and wild epoch 15
(`0c7065727bf9`); their full hashes remain in the model registry.

## Method and implementation

For seeds A and B, NumPy's existing `default_rng(seed).standard_normal(128,
dtype=float32)` pipeline yields zA and zB. For 0 <= t <= 1, the runtime forms
`(1-t)*zA + t*zB` in float32. It directly returns zA and zB at the endpoints,
and zA throughout when the seeds match. Each resulting vector and the correct
class index are passed through the selected GAN in inference mode. The same
normalization and PNG encoding path used by ordinary generation is shared.
There is no rendered-image blending or resizing.

The backend reuses the registry's checksum-verified, two-instance LRU cache
and inference semaphore. Each image is evaluated individually to maintain
pixel-level consistency across request sizes. Requests are limited to 16
coefficients; the frontend limits sequences to 3–16 frames. The UI debounces
slider requests, cancels obsolete requests and uses a response generation
counter so an older response cannot replace the latest preview. Browser abort
does not necessarily cancel inference already running on the server.

## API and reproduction

`POST /api/interpolate` accepts JSON, for example:

```json
{"model_id":"afhq-specialist-dog-epoch-20","class_name":"dog",
 "seed_a":42,"seed_b":1000,"coefficients":[0,0.5,1]}
```

It returns model ID, loaded archive SHA-256, training epoch, category, seeds,
latent dimension, `linear` method, native image shape, duration and a list of
coefficient/base64 PNG pairs. Seeds are integers in 0–4294967295; each
coefficient must be finite and in [0,1]. The model must support the selected
animal category and have a 128-dimensional latent space. The standard ZIP
endpoint is used for PNG export. The browser JSON export records the same
identity and parameters plus each filename and full-precision coefficient.
Reproduce by sending those coefficients and other settings back to the API,
using an archive with the recorded SHA-256. Pixel identity is verified within
this Windows CPU inference environment; different TensorFlow versions, devices
or kernels can yield small numerical differences.

## Verification and examples

The independent staging service is at `http://127.0.0.1:8007/`. Local native
PNG sequences and contact sheets, using seeds 42 and 1000, are stored under
`artifacts/generated/phase9/`: `cat-sequence.png`, `dog-sequence.png` and
`wild-sequence.png`, with individual source frames and metadata in the
respective category directories. These generated artifacts are not committed.

`tests/backend/verify_phase9.py` checked all three selected specialists at
3, 8 and 16 frames, direct vector interpolation, both endpoints against
direct Keras and existing `/api/generate`, metadata and loaded checksum,
native 128x128 dimensions, identical seeds, invalid inputs, deterministic
repeats and ZIP contents. `verify_phase9_browser.py` exercised all three
models, sequence output, native image dimensions, PNG download links, JSON
export/reproduction, ZIP export, rapid slider updates and a simulated backend
failure in headless Chrome. The Phase 7.1 comparison browser and API tests,
batch tests, direct inference, multiresolution and specialist regressions
passed. All 19 existing ML tests and the React production build passed.

## CPU timings and limitations

On this Windows CPU staging service, an isolated warm run measured the
following server-reported times in seconds (one request per entry; not a
statistical benchmark):

| Model | One frame | 3 frames | 8 frames | 16 frames |
|---|---:|---:|---:|---:|
| Cat | 0.019 | 0.058 | 0.156 | 0.309 |
| Dog | 0.020 | 0.060 | 0.154 | 0.320 |
| Wild | 0.019 | 0.058 | 0.166 | 0.307 |

Model loading, concurrent requests, hardware and browser transport can add
latency. The semaphore serializes inference across users, and rapid changes
can still leave previously started inference running. Linear interpolation is
not guaranteed to preserve realistic anatomy or constant latent norm; the
GAN's existing image-quality limitations remain. The captured sequences are
examples, not evidence of model quality. Native macOS execution has not been
verified in this phase. The staging service is separate from existing services
and is not a production deployment.
