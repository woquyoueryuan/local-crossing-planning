# Matched crossing references

From the project root, run `python -B comparison/compare.py` to reproduce the post hoc comparison of Slot with five alternatives.
The file screened.csv contains only synthetic scalar endpoints. For each of 24 seeds (95000 through 95023), the reactive and passive cohorts share a layout. Each planner receives nominal and high-noise conditions. A row is a planner run. The two cohorts are analyzed separately.

- pass_time is elapsed seconds to pass the crossing line on event-free completion. Failed drives receive 16 seconds. pass_ok indicates success.
- near indicates minimum post-command clearance below 0.5 m. collided indicates contact under the 10 Hz evaluation. goal requires event-free completion, adequate progress and lane alignment.
- jerk is per-drive RMS longitudinal jerk in m/s³.

Every difference is Slot minus the named reference. The code averages both conditions for each seed and draws 10,000 paired bootstrap samples of 24 seeds (NumPy seed 20270103). Means of binary outcomes are fractions. Intervals are marginal 2.5th and 97.5th percentiles with no multiplicity correction. This additional calculation uses its own random stream, so interval endpoints can differ slightly from those in the article.

FullWidth and NoSweep share Slot's candidate construction. CEM384, FrenetOpt and MPPI also differ in their objective functions and planning horizons. The latter comparisons describe complete planners on matched starts. They cannot identify the contribution of a single component.

For a full numerical check, run `python -B comparison/verify.py --workers 4`
from the root on Linux. This repeats the 576 closed-loop drives with the
frozen predictor and compares all six fields to screened.csv with absolute
and relative tolerances of 1e-6. The full log of scalar outcomes goes to
results/synthetic/screened_verification.csv. A nonzero exit status indicates
that the verification did not pass.
