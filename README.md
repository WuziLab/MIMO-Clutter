# Array Size and Phase Diversity in Bistatic MIMO Clutter Estimation

This archive contains the simulated data, numerical results, and code for the letter. It requires no measurements or external services. Each simulated snapshot contains a static channel and one moving point echo. Only the local fits use additive noise.

## Reproduce the results

Use Python 3.12 with Bash. The reference run used Python 3.12.3 on Linux and one BLAS thread. From an extracted copy, create an isolated environment and install the pinned dependencies.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
~~~

To check the included results without running the estimation trials, use

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B verify.py
~~~

To recompute every result, run the following command. This overwrites generated files in `results/` and `figures/`. A separate copy allows comparisons with the distributed files. Keep Python assertions enabled.

~~~bash
bash reproduce.sh
~~~

To redraw only the three figures from saved tables, run `python3 -B figures.py`.

## Outputs

All CSV files are under `results/`. The columns M and N give the receive and transmit element counts. Time is in seconds. Spatial and array-center phases are in radians unless the column specifies degrees. The designations F and U refer to the free rank-one and calibrated ULA models. A denotes the aligned minimum in the information decomposition. In `mc.csv` and the error archive, the scene keys `aligned`, `A`, and `B` match the Table II offsets None, Origin, and Corner. The marked corner is the upper right point in Fig. 1.

| Result | Program | Data |
| --- | --- | --- |
| Fig. 1 and the inverse traces | finite.py | swap.csv |
| Table I and geometry-share quantiles | general.py | arrays.csv, array_summary.csv |
| Table II, two elements per side | local_mc.py | mc.csv, mc_errors.npz |
| Table II, aligned three-by-two case | geometry_mc.py | geometry_mc.csv, geometry_errors.npz |
| Fig. 2 and the small-time limits | trajectory.py, coefficients.py | trajectory.csv |
| Fig. 2 markers and relative spectral gaps | spectrum.py | spectra.csv, gap_grid.csv |
| Fig. 3 and paired differences | windows.py | windows.csv, spacing.csv |
| Fig. 3 accuracy above and below the matching scale | spectrum.py, coefficients.py | scales.csv, scale_summary.csv |

The `case` column of `trajectory.csv` identifies the Fig. 2 trajectory. In `mc.csv`, `unconverged` counts fits that missed the stopping tolerance. In `spacing.csv`, `newly_rejected` counts paths excluded at the given size that passed at two elements per side. Both counts are zero throughout these runs.

The figure files are `figures/swap.pdf`, `figures/time.pdf`, and `figures/spacing.pdf`. In Fig. 2 the high-precision trajectory calculation extends below the plotted interval to check the limit. The relative gap is the second eigenvalue divided by the first, minus one. Its sampled minimum does not establish an exact crossing.

## Interpreting the numerical checks

- Table II uses local fits initialized at the true clutter channel and, for U, true angles. Each NPZ array contains the complex channel error with one draw per row. Keys ending in `_step` contain final update magnitudes. Across fits of the same size the row index identifies the same noise draw. The benchmark uses tangent least squares at the true echo on these draws. The column `linear_ratio` gives its sample variance divided by the population directional CRB. The columns `paired_shift` and `paired_se` give the change from the linear benchmark to the nonlinear fit and its paired standard error, both divided by the same CRB.
- Each row in windows.csv represents one array, path, and spacing. The columns `geometry`, `phase`, and `ula` give the two upper bounds and the direct normalized minimum. In spacing.csv, `geometry`, `phase`, and `exact` are exclusion counts at a fixed noise variance of 1/4000. The comparison column `exact_entry` fixes per-entry SNR at 30 dB. The difference is the two-by-two exclusion rate minus the current exclusion rate. Its paired standard error uses the pathwise indicator differences. Multiply both by 100 for percentage points.
- A prediction is accurate if its relative error is at most 10 percent. In scale_summary.csv, `early_failure` counts inaccurate predictions at or below the matching scale and `late_success` counts accurate ones above it. The same 1000 simulated paths are used at all 17 spacings and three sizes.
- The verifier recomputes the information from the Jacobians in element coordinates. It requires the maximum relative difference in the calibrated minimum to be below 0.001 and checks that both calculations agree on every accuracy and exclusion decision. In the reference environment, the maximum relative difference was 0.0003321 and all decisions agreed across the 51,000 windows.
