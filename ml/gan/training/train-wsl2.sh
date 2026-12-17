#!/usr/bin/env bash
# Use the NVIDIA libraries installed in the active Python environment.
set -eu
cuda_libs=$(python - <<'PY'
import os
import sysconfig
from pathlib import Path

nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
print(os.pathsep.join(str(p) for p in sorted(nvidia.glob("*/lib"))))
PY
)
export LD_LIBRARY_PATH="${cuda_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec python -m ml.gan.training.train "$@"
