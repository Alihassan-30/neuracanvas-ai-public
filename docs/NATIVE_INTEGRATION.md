# Native-resolution integration verification

The local Windows studio uses the registry in `backend/app/model_registry.json`.
The default is AFHQ DiffAugment epoch 50, native 64×64, SHA-256
`33fe90f21162c48047ceb72fed6691885165b3f7190f7a3347860b43a0fd342a`.
AFHQ High Fidelity R1 EMA epoch 45 is an experimental selection, native 128×128,
SHA-256 `38ea845a58d93d55ed858c8a51bf3bc9ae3c6016d7e266d8fe269c9c20d14d7c`.
Both use 128-dimensional standard-normal latents, class IDs cat=0, dog=1,
wild=2, RGB outputs normalized to [-1, 1], and lossless PNG encoding.

After restarting the Windows server, an independent CPU process loaded both
archives with `compile=False` and compared direct outputs with the running API
for all three classes and seeds 2, 42, 49, 100 and 1000. Every decoded pixel
matched, repeats matched, metadata headers matched, and native PNG shapes were
64×64 and 128×128 respectively. The same checks passed in the separate WSL CPU
inference environment against its own temporary API. This does not establish
bit-for-bit agreement between different operating systems.

Local Windows measurements in one warm run were approximately 0.17 s and
0.15 s to load the 64 and 128 archives in an independent process, and 23 ms
mean API time per request for each model. Timing varies by machine and load.
Headless Chrome checked browser output, captions, model switching, PNG download
dimensions, smooth enlargement, native-size display, and opt-in pixel inspection.
Eleven ML tests and the React production build passed. Native macOS remains
untested. Generated images still show painted textures and occasional facial
distortions; there is no enhancement or sharpening in the pipeline.

Native-size comparison grids for the requested seeds are saved in
`artifacts/generated/native-integration/{cat,dog,wild}.png`. The 64-pixel
images are centered at their actual dimensions; they are not upscaled. Model
archives and generated artifacts are local and excluded from Git.
