#!/usr/bin/env bash
set -eu
cuda_libs=$(python - <<'PY'
import os, sysconfig
from pathlib import Path
print(os.pathsep.join(str(p) for p in sorted((Path(sysconfig.get_path('purelib')) / 'nvidia').glob('*/lib'))))
PY
)
export LD_LIBRARY_PATH="${cuda_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
for category in dog cat wild; do
    python -m ml.gan.evaluation.specialist --category "$category" --run "artifacts/checkpoints/phase5-5-${category}" --output "artifacts/metrics/phase5_5_${category}_early" --epoch 3 --count 512 --seed 55672
done
