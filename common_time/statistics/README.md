# Statistical analysis of the calibrated margin experiment

Run the analysis with Python 3, NumPy and pandas. The input is a single CSV
of evaluation outcomes. No simulator, fitted model or calibration data are
required. The script prints four core tables and an optional kernel audit.
The optional output directory
receives the same tables as CSV files, replacing files with the same names.

    python -B analyze.py eval.csv --out tables

## Design and input

Each row describes one drive. The three method labels denote the calibrated
static margin (`Static`), the calibrated four-axis relative-motion margin
(`Dynamic`), and the calibrated common-time minimax margin (`Swept`).
The last uses $C=\min_{|t|\le 1}\max_{j\le 8}(a_j+t b_j)$. For nonzero
relative displacement, its collision test agrees with testing the four body
axes and an additional axis perpendicular to the displacement.
The scalar value in that method comes from the common-time minimax calculation.

The file must have exactly one row per combination of these four keys.

| Key | Required values |
| --- | --- |
| method | Static, Dynamic, Swept |
| seed | 468000 through 468031 inclusive |
| scenario | highway_cutin, onramp_merge, braking_wave |
| shift | shift_behavioral, shift_multimodal, shift_sensor |

This gives 864 records and 288 matched starts. The analysis rejects duplicate,
missing and unexpected keys, including calibration seeds. It does not choose
parameters or pool the calibration runs with the evaluation.

The seven outcome columns are `min_clearance` (10 Hz minimum in meters),
`near`, `collided`, `goal` (three 10 Hz indicators), `delivered` (delivered
progress ratio), `jerk` (longitudinal RMS jerk in m/s³), and `min50`
(50 Hz minimum in meters). If present, `setting`, `onset` and `weight`
must be constant within each arm. Optional `near50` and `contact50` flags
are checked against `min50`. The separate fixed-setting diagnostic, if run,
must remain outside this file.

## Endpoints

The primary comparison is **Swept minus Static** for the fraction of drives
with `min50 < 0.50` m (N50), including contacts. Dynamic minus Static and
Swept minus Dynamic are secondary comparisons. A negative N50 difference
means fewer near encounters with the first method.

N10 uses the same strict threshold on the 10 Hz grid. C10 and C50 count
contacts at minimum clearance **at or below 0.0001 m**. Geometric overlap
gives zero clearance. The separate zero50 column counts exact zeros as a
numerical check. All other clearance thresholds (0.10, 0.25 and 1.00 m)
use strict inequalities. A drive contributes at most once to each count.
The denser grid rescans the executed trajectory, including the 10 Hz samples.
It does not alter the original termination, goal, progress or jerk values.

## Pairing and uncertainty

The independent resampling unit is one seed. Each seed contributes all
nine scenario and disturbance combinations under all three methods. We
average within-seed paired differences, then average over seeds. For each
of 10,000 replicates we draw 32 indices with replacement from the sorted
seed list using `numpy.random.default_rng(468032)`. All endpoints, strata
and contrasts use the same index matrix. The 2.5th and 97.5th percentiles
of the replicate means give marginal 95% intervals with linear interpolation.

For N50 the script also computes two-sided sign-flip tests. Let $d_s$ be
the signed difference in N50 counts over the nine starts of seed $s$.
Integer dynamic programming counts, among all $2^{32}$ sign assignments,
those whose absolute sum is at least $|\sum_s d_s|$, including ties.
Dividing by $2^{32}$ gives the exact tail probability under independent sign
symmetry of the whole-seed differences. Zero differences contribute both
signs. Identical outcomes give a probability of one. The grouping analyses
are descriptive. Tests and intervals have no multiplicity correction.

## Output

* **summary.csv** gives counts for C, N, G (goals), all strict thresholds
  and exact zero clearance at 50 Hz. D (delivered progress) and J (jerk) are means.
* **contrasts.csv** gives paired changes, intervals and N50 sign-flip
  probabilities. Binary outcomes use percentage points. D and J retain
  their original units. The two discordance columns count starts meeting
  a binary endpoint only for the first or only for the second method.
* **strata.csv** gives N50 counts and changes in percentage points for
  each scenario, each disturbance (96 pairs each) and all nine combinations
  (32 pairs each).
* **agreement.csv** compares Dynamic with Swept on each recorded outcome
  and the two dense-grid indicators. Joint agreement across all seven
  recorded outcomes is shown both exactly and within absolute tolerance
  1e-9. Equal outcomes alone cannot establish identical commands or paths.
  If the two arms selected different settings, this comparison also reflects
  their tuning.
* **kernel.csv** is produced when all six diagnostic counters are available.
  It sums only the Swept arm. `pairs` counts evaluated candidate pairs,
  `raised` counts common-time increases above 1e-8 m, and `rescued` counts
  transitions from a nonpositive four-axis value to a common-time value
  above 1e-8 m. `zero_to_clear` instead checks positive nominal separation
  above 1e-8 m for a nonpositive four-axis value. `steps_scored` counts
  candidate steps and `cost_changed` counts changes above 1e-8 m after
  capping each step's minimum margin at the penalty onset. The counts
  reflect actual evaluations, counting a reused eight-step prefix once per
  computation. They do not count unique traffic encounters.
