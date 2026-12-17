# Local data

- Place the full training split under `raw/afhq/train/{cat,dog,wild}/`.
- `processed/` holds any prepared images. The current trainer resizes and normalizes at load time.
- The local pilot in `samples/afhq-train-pilot/` contains 256 original training JPEGs per class. The selection used four blocks of 64 images per class, one from each quarter of the archive order, with selection seed 3070. The pilot uses only the training split.

AFHQ is by NAVER Corporation and accompanies Choi, Uh, Yoo and Ha, *StarGAN v2: Diverse Image Synthesis for Multiple Domains*, CVPR 2020. The pilot used the original AFHQ release and resized the animal faces to 64 × 64 for training. Dataset files are excluded from Git. [Official dataset and attribution](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq) · [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/)
