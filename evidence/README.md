# Recompute the synthetic comparisons

From the repository root, run

```sh
python -B evidence/recompute.py
```

This independent calculation uses Python 3.10 and NumPy (tested with
2.2.6). The directory can be copied on its own. The script reads the four
CSV files beside it, checks their SHA-256 digests, verifies the complete
paired schedules and recomputes all displayed statistics. Selected estimates
and interval endpoints are checked against rounded reference values. The
command writes only to the console and ends with `PASS` on success.

## What the tables contain

Each row gives one planner's endpoints on one simulated start. Pair on the
design columns in the table, excluding `method`. All seeds are synthetic
random seeds. The files contain no recorded traffic, participant identifiers,
vehicle trajectories, frame histories, or hardware timings. They support
endpoint analysis. Recreating the geometry or changing a planner requires a
new simulation. These small controlled studies do not estimate road risk.

| File | Rows | Design columns | Schedule |
| --- | ---: | --- | --- |
| `crossings.csv` | 432 | panel, seed, shift | Slot, FullWidth and NoSweep on 48 Reactive (`urban`), 48 Passive (`passive`) and 48 perturbed Layout starts |
| `shift.csv` | 864 | panel, seed, scenario, shift | Slot, EnvelopeStatic and Envelope on each of two 144-start cohorts |
| `recovery.csv` | 648 | seed, scenario, shift | EnvelopeStatic, Envelope and Terminal12 on 216 new non-crossing starts |
| `pressure.csv` | 512 | seed, lanes, braking | Slot and NoRear on 256 starts, one or two lanes with a cruising (0) or braking (1) leader |

Reactive and Passive share seeds 95000–95023 under nominal observations and
disturbance C. Interpret each panel separately. Layout uses 94000–94015 under
A–C. Shift 1 (`r4_main`, 93000–93011) and Shift 2 (`fresh_shift`, 96000–96011)
cross four scenarios with A–C. The follow-up uses 274100–274123 with S1, S2
and S4 under A–C. Repeated checks of older starts are excluded. Pressure uses
281000–281063 with four conditions per seed.

The scenarios S1–S4 are `highway_cutin`, `onramp_merge`, `intersection_cross`
and `braking_wave`. Disturbances A–C are `shift_behavioral`,
`shift_multimodal` and `shift_sensor`, respectively.

## Endpoints

- `min_clearance` is minimum sampled rectangle clearance in metres over the
  observed drive at 10 Hz. A near encounter uses a strict 0.5 m threshold
  and includes contact (clearance at most 0.0001 m). The script derives
  both flags and cross-checks `near` and `collided` wherever supplied.
  `below_1m` is a threshold sensitivity check.
- `min50` is the nominal-footprint minimum on a denser 50 Hz grid under
  the same commands. Blank cells for Slot in Shift indicate an unavailable
  measurement. Sampling can still miss contact between grid points.
- `pass_time` is the first 10 Hz time in seconds when the ego centre passes
  5 m beyond the crossing centre. A failed crossing or contact receives
  16 s. `time50` changes only the contact test, assigning 16 s to any drive
  with contact on the denser grid.
- `delivered` is longitudinal progress divided by target speed times
  scheduled duration, with zero assigned on contact or road exit. `goal`
  requires an event-free drive, progress ratio at least 0.60 and final
  absolute lateral error at most 1 m. In the follow-up, `terminal_error`
  gives this error in metres and `lateral_only` identifies failure of only
  the lateral criterion. `jerk` is the drive's RMS longitudinal jerk in
  m/s³. Terminal12 raises the terminal lateral weight from 3 to 12.
- In Pressure, `initial_rear_m` and `initial_front_m` track the original
  follower and leader. Each value gives minimum clearance over the common
  post-command prefix of the pair, even if the vehicles change order.
  `brake_mps` sums the follower's positive speed losses in m/s over that
  prefix. `brake_full_mps` uses the entire observed drive. The general
  clearance and jerk endpoints also use the entire observed drive.

## Reading the estimates

Differences are left minus right. Binary columns show counts, with rate
differences and intervals in percentage points. Continuous columns show
means and mean differences. For example, Reactive Slot minus FullWidth
gives −2.279 s [−3.427, −1.258], a mean saving of 2.279 s.

For each contrast, the script forms within-start differences and resamples
whole seeds with replacement 10,000 times. All conditions associated with
a selected seed stay together. The bounds are the 2.5th and 97.5th
percentiles. The original random streams are retained for reproducibility.

| Comparison | NumPy generator seed | Sampling |
| --- | ---: | --- |
| Crossing primary | 289591 | Multinomial counts |
| Crossing grid audit, both scoring rules | 13779 | Seed indices |
| Shift full panel | 42 | Seed indices |
| Shift excluding S3 | 20270102 | Seed indices |
| Shift grid audit | 13778 | Seed indices |
| Non-crossing follow-up | 13777 | Seed indices |
| Pressure and its subgroups | 27037 | Multinomial counts |

The crossing audit repeats the 10 Hz estimate with the same draws used
for its 50 Hz comparison. Its interval can differ slightly from the primary
interval. The two-sided Shift sensitivity test enumerates all 4,096 sign
assignments to the 12 whole-seed near-count differences, assuming symmetry.
Intervals are marginal. A zero-width interval when all observed differences
are zero does not establish equivalence.
