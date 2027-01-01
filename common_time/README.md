# Common-time margin experiments

Start from the root of the release. Use the CPU environment in the main
README. Keep Python assertions enabled. No external data are needed for the
studies below. The recording-based replay is separate and is not distributed.

## Check archived results

    python -B run_synthetic.py verify
    python -B common_time/check.py
    python -B common_time/statistics/analyze.py common_time/eval.csv --out results/common_time/tables
    python -B common_time/command.py
    python -B common_time/crossing.py
    python -B common_time/crossover.py
    python -B common_time/inverse.py
    python -B common_time/verify_witnesses.py
    python -B common_time/duplicates.py
    python -B common_time/geometry/sweep_check.py --header common_time/common_time.h

The geometry check uses an independently constructed convex hull, direct
line intersections and the compiled scoring function. It rewrites the
deterministic geometry/summary.csv. The other analysis commands read
already simulated endpoints.

## Run the policies

    python -B common_time/run.py --workers 4
    python -B common_time/command.py --workers 4 --rerun
    python -B common_time/crossing.py --workers 4 --rerun
    python -B common_time/crossover.py --workers 4 --rerun
    python -B common_time/export_costs.py --workers 4
    python -B common_time/inverse.py --workers 2 --rerun
    python -B common_time/verify_witnesses.py --rerun
    python -B common_time/duplicates.py --rerun
    python -B common_time/statistics/analyze.py results/common_time/eval.csv --out results/common_time/tables
    python -B common_time/check.py --rerun

These commands require Linux fork, g++ and local shared-library execution.
Use an empty results/common_time directory for a new full run. The calibration
and evaluation runner can resume an ordered CSV prefix in that directory.
It checks the input manifest before resuming. The command and crossing reruns
replace their own outputs. The default one-worker setup is slower. Frozen
models and the original slot4.cpp are never overwritten.

## Design

* The protocol in protocol.md specifies selection and the primary comparison.
  calibration.csv has 1620 drives. choice.json records the three settings.
  eval.csv is a different set of 864 drives. Pair within a seed across all
  nine cells before computing uncertainty. The abbreviations Static, Dynamic
  and Swept denote the paper's G, M and C margins, respectively. Swept here
  denotes the common-time score, independent of the crossing window switch.
* The command audit and fresh crossing study are specified in crossing.md.
  commands.csv contains 360 drives with three scores computed simultaneously.
  Only C acts. Commands that share a first acceleration and yaw rate are
  grouped even if their continuations differ. Every comparison is within a
  state. Neither the state counts nor kernel counts are independent trials.
  crossing.csv contains 432 separate closed-loop drives, each following its own
  command history, including matched reactive and passive responses.
* For the 50 Hz metric the simulator stops at the usual 10 Hz event or
  horizon. Off-grid contact is assessed retrospectively. Read statistics/README.md
  for exact event thresholds, denominators and the randomization test.
* The method uses the maximum over eight signed affine lines minimized at
  one common time. It returns a lower bound on distance when separated. Its
  exact contact sign applies to the assumed translating rectangles only.
  A more accurate geometric score need not change a control command or
  improve a closed-loop driving outcome.

## Additional analyses

The planned matched.csv adds 288 runs of M at the setting selected for C.
After observing the primary outcome we completed the three-by-two table
on the same starts. crossover.csv adds 576 runs of G at the selected C
setting and C at the selected G setting. These are exploratory and do not
modify the primary comparison. The script reports the two settings in
grid order, 1 for (0.90,250) and 2 for (1.20,125).

See [inverse.md](inverse.md) for the separate post hoc exclusion test and
its exact rational checks. When counting kernel work the shared prefix of
eight steps contributes once when computed. Cached uses add no new pairs.

## Local timing

    python -B common_time/timing.py

This one-thread timing check uses six synthetic starts shared by the three
methods at setting 2. Rotate the order across starts. The intervals include
prediction, feedback and planning, including the first call but excluding
compilation and the simulator step. C includes the diagnostic counters.
Machine load and software affect timings. Results are written locally.
