# Local Crossing Windows and Relative-Motion Margins for Automated Driving

**Synthetic replication · v1.3.0**

This repository contains the C++ planning kernels, Python closed-loop simulator,
two frozen models trained in simulation and compact numerical results for the
paper. The package lets readers check a statistic from paired outcomes, replay
individual decisions, or run a complete synthetic schedule. It has no network
dependency after installation.

## Sensor disturbance study in v1.3.0

The [sensor study](sensor/README.md) adds bounded tracking updates, lane
recovery and progress costs, separate calibration for static and common-time
planning, and paired tests on 576 new starts. The 192 starts with disturbed
measurements are part of that total. The study distinguishes a change to
the complete controller from a change to the clearance score alone.
The previous negative result and all of its synthetic inputs remain available.

On 192 sensor starts the original calibrated static policy had 67 near
encounters, six contacts and 97 goals. The updated common-time policy
had 25, two and 164. The updated static selection had 40, five and 164.
At the same 1.75 m onset as the common-time selection, static scoring
gave 29, three and 163. Comparisons with the original static policy cover
changes to tracking, recovery costs, tuning and the margin itself.

Across all 576 starts the updated common-time and static selections had
68 versus 109 near encounters, six versus 11 contacts and 449 versus
469 goals. The overall goal loss, the three contacts versus none for
the original static policy on perturbed crossings and the timing of
exploratory analyses are part of the result. See the sensor guide for
the reciprocal match and the separate fresh-seed check.

## Common-time study in v1.2.0

The [common-time study](common_time/README.md) tests three ways of scoring
a moving pair. G scores the sampled pose. M subtracts projected half-step
motion on each axis. C minimizes the maximum signed gap across all axes at
a single time. The sign of C is exact under local translation at fixed
headings. Continuous collision detection is established work. The study
asks when the score matters for the control command.

* Among 57,251 decisions with multiple first commands, cost bounds certified
  50,583 unchanged for any intermediate margin at fixed tuning. For 29
  decisions, no shared convex nonincreasing penalty on the static minima
  could recover the C command. The [inverse test](common_time/inverse.md)
  includes 39 exclusion certificates across two reference scores. Ten
  decisions excluded both references. The 29 and ten decisions contain
  15 and three distinct candidate tables, respectively. Shared histories
  can produce repeated decisions.
* No setting met both calibration floors on the six-setting grid. The specified
  shortfall rule selected (1.20 m, 125) for G and M and (0.90 m, 250) for C.
  On 288 held-out starts the 50 Hz near counts were 73, 70 and 90. C minus
  G was +5.90 percentage points (95% paired interval +1.39 to +10.42).
  The independently selected policies differed in tuning as well as geometry.
  The planned M arm at C's setting had 87 near encounters. The subsequent
  exploratory crossover uses the same starts. At equal settings the near
  counts for C versus G were 90 versus 110 and 69 versus 73, with fewer
  goals for C in both comparisons. The ordering depends on calibration.
* On 144 additional crossing starts at identical tuning all three methods
  had the same near and contact indicators. A new command alone does not
  establish a benefit.

## Results you can check

| Comparison | Observations | Result |
| --- | --- | --- |
| Local vs. full-width reservation | 48 reactive and 48 passive crossings per planner | Mean penalized passage time fell by 2.28 s and 2.97 s |
| Perturbed intersections | 48 starts per planner | Near encounters increased from 17 to 33 with local reservations |
| Static vs. relative-motion margins | Two cohorts of 144 starts each | Near encounters fell from 45 to 36 and 55 to 47 |
| Non-crossing follow-up | 216 starts per planner | Near encounters fell from 82 to 67 with three contacts under each policy |
| Static penalty test on separate seeds | 216 starts per planner | Original static, dynamic and calibrated static policies had 80, 64 and 42 near encounters, respectively |
| Restoring rear terms | 256 pressure pairs | Mean minimum clearance changed by +0.049 m to the original follower and −0.100 m to the original leader |

The baseline in the first row is FullWidth. Its time difference does not apply
to other methods. Near encounters include contacts and use a 0.5 m threshold.
These tests do not establish a general reduction in contacts or guarantee safety.

The original static setting is a limited reference. Of three stronger
penalties, a 1.20 m static threshold was selected on earlier seeds. On 216
separate starts the dynamic policy had 10.19 percentage points more near
encounters than this selected reference (95% paired interval 4.63 to 15.74).
Both made contact three times. That comparison favored the calibrated
static penalty on near encounters.

## Quick checks

Run the following commands from the repository root. The first uses only Python's
standard library. The second requires NumPy. The remaining analysis commands use
NumPy or pandas. They read scalar results and do not start a simulator.

    python -B run_synthetic.py verify
    python -B evidence/recompute.py
    python -B disturbance.py
    python -B comparison/compare.py
    python -B margins/analyze.py
    python -B common_time/check.py
    python -B common_time/verify_witnesses.py
    python -B sensor/design.py
    python -B sensor/analyze.py

| File | Purpose |
| --- | --- |
| [Sensor study](sensor/README.md) | Calibration, tracking, effectiveness, stress tests and attribution |
| [Evidence guide](evidence/README.md) | Denominators, synthetic outcomes and whole-seed resampling |
| [Matched references](comparison/README.md) | Exploratory comparison of Slot, FullWidth, NoSweep, CEM384, FrenetOpt and MPPI |
| [Disturbance analysis](disturbance.py) | Post hoc breakdown by behavioral, intent and sensor shift across 432 non-crossing pairs |
| [Screened drive verification](comparison/verify.py) | Re-run all 576 screened drives and check six outcomes per drive |
| [Static penalty calibration](margins/README.md) | Select a stronger static penalty on old seeds and test on a separate set of 216 starts |
| [Grid audit](audit_50hz.py) | Re-execute two specified merges and reconstruct intersample contacts |
| [Core controller](mac_cbf/slot4.cpp) | Candidate generation and local and relative-motion costs |
| [Reference implementation](mac_cbf/frenet_reference.py) | Tracked polynomial lattice |
| [Software citation](CITATION.cff) and [license](LICENSE) | Software version, author credit and MIT terms |

The comparison and disturbance analyses reuse existing drives. Do not sum their
denominators with the original studies. The 432-pair analysis is a post hoc
breakdown excluding scripted crossings. Behavioral shift accounts for 28 of the
31 net reductions in near encounters. This concentration limits generalization
to sensor errors and mid-maneuver changes of intent.

## Running the controllers

Use Linux x86-64 with Python 3.10, a C++17 compiler named g++, and a writable
directory that permits loading local shared libraries. The recorded environment
used Python 3.10.12 and CPU PyTorch 2.14.1+cpu. In a clean virtual environment
with the appropriate CPU wheel available, run the following commands from the
directory containing this file.

    python -m pip install -r requirements.txt
    python -B run_synthetic.py verify
    python -B run_synthetic.py smoke
    python -B audit_50hz.py

The verification command checks all distributed files against SHA256SUMS
using the Python standard library. Smoke uses a single CPU thread and builds
the C++ kernels locally on first use. Keep Python assertions enabled. A run
may take several minutes. All paths are relative to the extracted project.
Generated outputs go under results/ and compiler caches under mac_cbf/.
Rerunning a study replaces that study's generated outputs.

The smoke test runs 16 drives. It compares all 16 against archived synthetic
endpoints in checks.json with absolute and relative tolerances of 1e-6.
Three of the drives also check lane recovery. The test
checks the analytic speed intervals and independently reconstructs pressure
clearance from realized rectangles. For the first nominal reactive crossing
(seed 95000), approximate penalized times in seconds are 6.8 for Slot, 14.4
for FullWidth, 6.7 for NoSweep, 6.5 for FrenetOpt and 6.5 for MPPI. These
are individual examples. Full study means require the complete schedules.
No wall-clock values enter the checks. Changing hardware or numerical
libraries can change close decisions, especially near ties.

The separate grid audit runs the on-ramp merge with sensor shift for seeds 93006
and 93010. It reconstructs held commands with RK4 and interpolates neighboring
poses between observations. Both selected examples have positive minimum
clearance at 10 Hz and contact at 50 Hz. These are outcome-selected examples.
The denser grid is a retrospective scoring check.

## Additional synthetic studies

Run any of the following separately. Each writes one CSV with one row per
executed drive to results/synthetic/. Full runs can take substantially longer.

    python -B run_synthetic.py reactive
    python -B run_synthetic.py passive
    python -B run_synthetic.py layout
    python -B run_synthetic.py shift
    python -B run_synthetic.py fresh
    python -B run_synthetic.py cutins
    python -B run_synthetic.py blocked

| Study | Seeds and conditions | Methods |
| --- | --- | --- |
| reactive, passive | 95000–95023, nominal and sensor shift, 48 starts each | Slot, FullWidth, NoSweep, FrenetOpt, MPPI, CEM384 |
| layout | 94000–94015, three shifts in perturbed intersections, 48 starts | Same six |
| shift, fresh | 93000–93011 or 96000–96011, four scenes and three shifts, 144 starts per method | Slot, EnvelopeStatic, Envelope, CEM384, FrenetOpt, MPPI |
| cutins | 171000–171031, 181000–181023 and 192000–192031, nominal, all 88 starts | Joint, NoExchange, plus Kinematic on the first 32 |
| blocked | 191000–191031, 32 reactive approaches | Joint, NoBurden, Retain |

A contact terminates observation. A near encounter means a minimum clearance
below 0.5 m and includes contacts. Delivered progress is normalized travel
with zero assigned to contact or road exit. The crossing clock stops when
the ego center passes 5 m beyond the crossing center. An unsuccessful
crossing receives 16 s. The cut-in strata use the generator's fixed rule
in mac_cbf/limited6.py. The lower and upper f ranges are [0.46, 0.68] and
[0.78, 1.08]. The blocked panel integrates the negative part of follower
acceleration up to drive termination with linear interpolation and counts
hard braking at or below -3 m/s².

## Pressure and recovery protocols

Run the pressure commands in order. They use 64 whole seeds, 2 widths,
2 leader conditions, and 2 methods, yielding 512 drives. The runner uses two
single-thread workers with Linux fork. The next commands recompute oriented
clearances, audit matched draws and transitions, and bootstrap whole seeds.

    python -B scripts/review_gap_run.py
    python -B scripts/review_gap_measure.py
    python -B scripts/review_gap_check.py
    python -B scripts/review_gap_stats.py

For terminal recovery, the following runs the 108 previous non-crossing
starts and 648 new drives covering 24 seeds, 3 scenarios, 3 shifts and
3 planners. Terminal12 changes only the terminal lateral penalty coefficient.
Use --summary after the full run to regenerate the bootstrap statistics.
The protocol files are in results/review_gap/ and results/review_shift/.

    python -B scripts/review_shift.py --workers 1
    python -B scripts/review_shift.py --summary

The distribution omits the optional comparison of the 108 older starts
against the mixed-site archive. All simulation schedules generate their
own data. No prior drives.csv file is required.

## Models and implementation

The GRU state dictionary in results/revised/predictor.pt is loaded on CPU
with weights_only=True. The 20 values in references.npz are four sets of
five empirical quantiles from 7800 synthetic calibration windows. Only those
numbers are needed at runtime. The migration model in
results/round6/training/seed42/model.npz is a numerical array archive.
The following optional training scripts write separate results/refit/gru/
and results/refit/migration/ outputs. They leave the frozen models intact.

    python -B scripts/train_predictor.py
    python -B scripts/train_risk6.py

The included planner kernels, scenario generators and vehicle models use
the original research source. Synthetic entry points omit file readers and
unsupported study branches. The common episode runner exposes the existing
FullWidth and NoSweep flags alongside Slot. It builds EnvelopeStatic by
turning off only the relative-displacement term in memory. The implementation
of FrenetOpt adapts the polynomial lattice of Werling et al. (2010), and MPPI
uses a project implementation of the sampling approach of Williams et al.
(2018). No external planner source or third-party libraries are bundled.

This archive covers selected simulations. It excludes recorded trajectories,
site adapters, images, manuscript files, raw calibration histories, complete
logs and offline predictor benchmarks. It includes the six-start sensor
timing benchmark. It does not
reconstruct eight-site replay results or estimate real-world collision rates.
