#!/usr/bin/env bash
# Recompute the results from the simulated model and check both coordinate systems.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python3 -B - <<'PY'
import numpy, mpmath, matplotlib, platform
print("Python", platform.python_version(), "NumPy", numpy.__version__,
      "mpmath", mpmath.__version__, "Matplotlib", matplotlib.__version__)
PY
for script in finite general local_mc geometry_mc trajectory windows spectrum verify figures; do
  printf '\nRunning %s.py\n' "$script"
  python3 -B "$script.py"
done
