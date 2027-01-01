# Sensor disturbance, clearance and service

This directory extends the [common-time study](../common_time/README.md).
Use Python 3.10, the packages listed at the repository root and a C++17
compiler on Linux. Run commands from the repository root with assertions
enabled. The archived results require no training or private recordings.

## What was compared

The [protocol](protocol.md) records the pre-test decision rule, roles of
the samples and limits of inference. It is a local plan. The four original
files listed in design.sha256 were frozen before selection. A digest checks
their contents but cannot independently date the plan. Both old policies
were rerun on the new test roster while calibration ran. Their outcomes
were examined only after selection.

| CSV tag | Meaning | Onset (m) | Weight |
| --- | --- | ---: | ---: |
| G0 | Previous selected static policy | 1.20 | 125 |
| C0 | Previous selected common-time policy | 0.90 | 250 |
| G | Updated static, independently selected | 1.55 | 200 |
| C | Updated common-time, independently selected | 1.75 | 200 |
| Gmatch | Updated static at the C onset | 1.75 | 200 |
| C_155_200_135_17_F | Reciprocal common-time match in crossover.csv | 1.55 | 200 |

The paper denotes the updated selections by G+ and C+. Only the old static
G0 is the primary comparator. G and Gmatch address the separate question
of how much the margin contributes. Do not read a difference from G0 as
the effect of changing geometry alone. The reciprocal match, selection
stability and symmetric decomposition are exploratory.

The full tag encodes score, onset in centimeters, clearance weight,
lane-recovery weight, progress-shortfall weight and observer (F for
bounded updates, U for the original). In policy.py the observer compares
measured displacement with integrated velocity. It switches on for five
decisions when at least half of eligible neighbors exceed the residual
threshold. The switch can be renewed and requires no scenario or noise
labels. Only the simulator knows the true trajectory. The learned model
still sees the original measurements. The added costs apply when
reranking candidates. The Slot objective and constraints stay fixed.

## Check the archive

    python -I -B run_synthetic.py verify
    sha256sum -c sensor/design.sha256
    python -I -B sensor/development.py
    python -I -B sensor/design.py
    python -I -B sensor/stability.py
    python -I -B sensor/analyze.py --out results/sensor/tables
    python -I -B sensor/crossover.py
    python -I -B sensor/attribution.py --out results/sensor/tables/attribution.csv
    python -I -B sensor/controls.py ablation
    python -I -B sensor/controls.py transfer
    python -I -B sensor/stress.py
    python -I -B sensor/stress_static.py
    python -I -B sensor/scope.py
    python -I -B sensor/confirmation.py
    python -I -B sensor/timing.py

The first two commands check file hashes. The other commands read
archived outcomes. Use the isolated interpreter to avoid unrelated local
modules. The simulator and controls require the installed dependencies.
A short live check is available with the following command.

    python -I -B sensor/stress.py --smoke

## Run the experiments

The following sequence writes only under results. Start in a clean checkout.
The simulation runner reuses complete per-drive checkpoints indexed by
inputs and roster. The commands work with one worker. Increase the worker
count if desired. Run timing separately on a quiet machine.

    python -I -B sensor/development.py --rerun --workers 4
    python -I -B sensor/simulate.py calibration --workers 4
    python -I -B sensor/design.py --rerun
    python -I -B sensor/stability.py --rerun
    python -I -B sensor/simulate.py references --workers 4
    python -I -B sensor/simulate.py test --workers 4
    python -I -B sensor/analyze.py --rerun --out results/sensor/recomputed
    python -I -B sensor/crossover.py --rerun --workers 4
    python -I -B sensor/attribution.py --rerun
    python -I -B sensor/controls.py ablation --rerun --workers 4
    python -I -B sensor/controls.py transfer --rerun --workers 4
    python -I -B sensor/stress.py --rerun --workers 2 --lock results/sensor
    python -I -B sensor/stress_static.py --rerun --workers 2
    python -I -B sensor/scope.py --rerun --workers 3
    python -I -B sensor/confirmation.py --rerun --workers 4
    python -I -B sensor/timing.py --rerun

## Evidence and denominators

* development.csv contains five exploratory configurations on 48 old
  sensor starts. calibration.csv has 864 runs, six settings on 144 starts
  each. selection.csv and selection.json store the complete search and
  the resulting lock. stability.py resamples only these calibration seeds.
* references.csv contains 1,152 drives. test.csv has 1,728. Each of the
  five policies ran on 64 paired seeds with three scenarios and three
  disturbances. The sensor subset is included in the overall estimate.
  crossover.csv adds 576 drives on the same starts.
* analyze.py verifies unique keys, denominators, stopping rules and event
  flags. Its tables give counts, means, paired differences, intervals,
  the exact primary sign-flip test and all 14 criteria. Rates use fractions.
  Near is strictly below 0.50 m and includes contact at or below 0.0001 m.
  The suffix 50 means held-command reconstruction at 50 Hz on the executed
  prefix. The feedback loop and termination checks run at 10 Hz. Delivered
  progress is longitudinal displacement divided by requested distance,
  set to zero on a logged contact or road exit. A goal requires at least
  0.60 delivered progress and terminal lateral error at most one meter.
  The field returned is reserved and always zero. Active counts include
  the trigger decision. Diagnostic counts are zero for the old arms.
* attribution.py reports average fixed-onset score and within-score
  onset effects, plus the change from G0 to G. These three paired terms
  add exactly to C minus G0. It also zeros service at dense contacts.
* ablation.csv holds 384 drives on the 192 sensor starts. Craw restores
  the original observer. Cplain removes both extra service costs.
  transfer.csv adds G and C on 144 earlier crossing starts and reuses the
  archived G0 from common_time/crossing.csv. These are transfer checks.
* [Additional noise cases](stress.md) use 144 starts, 16 independent
  seed blocks and two initial policies. After observing those results,
  we added G and Gmatch on the same starts in stress_static.csv. The
  additional comparisons use the frozen selections. The baseline observer is also evaluated
  on the executed C histories without access to future poses. The
  recorded observations and corrections can be correlated within a drive.
* timing.csv records individual decision times on six shared starts per
  policy. Hardware and host load affect these times. This benchmark
  cannot establish a worst-case bound.

All results are specific to the simulation and frozen choices. A count of
near encounters is a proximity measure. It cannot establish a reduction
in real crashes. The public package excludes third-party replay tracks.

## Crossing scope check

After seeing worse results on perturbed crossings with direct transfer,
we added a separate test on seeds 489000 through 489011. Each contributes
nine non-crossing and seven crossing conditions. At the first decision,
if any observed median heading has absolute sine above 0.5, keep G0 for
this entire drive. Otherwise use C. This check cannot address traffic
that is initially hidden. The code logs the chosen branch and checks the
entire command sequence against G0 when that branch is used. The 192 pairs
in scope.csv are separate from all earlier tests. A blank passage time
means the scenario has no crossing. Binary differences use fractions.

## Fresh comparison at the static onset

The [follow-up protocol](confirmation.md) freezes both policies at the
independently selected static setting after inspecting the reciprocal
match. The comparison in confirmation.csv uses 64 additional seeds,
576 paired starts and 1,152 new drives. This check is separate from
the original study. All three studies retain their own denominators.
