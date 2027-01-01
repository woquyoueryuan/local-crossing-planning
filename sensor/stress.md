# Additional sensor perturbations and observer checks

This local exploratory design was written before running these cases. There is no search or selection on the stress panel. The reference G0 uses static clearance with onset 1.20 m, weight 125 and the original observer. C is the full common-time policy selected by the separate calibration in design.py. We require the calibration table and both selection files to reproduce the same lock before simulation.

## Schedule and pairing

Use seeds 488000 through 488015 inclusive. For each seed use highway cut-in, on-ramp merge and braking wave, three perturbations and both policies. This gives 144 paired starts and 288 drives. No case is dropped. Both policies use the usual 10 Hz feedback, 160-step horizon and 10 Hz contact stopping rule. The separate 50 Hz check reuses the held commands and interpolated neighbor poses on the executed prefix. Near means clearance below 0.50 m, including contact at or below 0.0001 m. Goal, delivered progress and jerk retain the 10 Hz definitions.

Only the environment alters measurements. The first perturbed observation used by a controller is at tick 45, or 4.5 s. Time intervals include the left endpoint and exclude the right endpoint. The initial observation history is unchanged.

* For scale06 and scale14, multiply the original sensor disturbance by 0.6 and 1.4 respectively, after the original clipping and including the occasional position outlier. Apply this to x, y, speed and heading from tick 45 onward. The two conditions use identical underlying random draws.
* For bursts, apply the original clipped disturbance at unit scale in [4.5, 7.5) and [10.5, 13.5) s. Add a fixed +0.45 m bias in the road y coordinate to each neighbor in both intervals. The first interval uses the original sensor generator seeded by [seed, 6143]. The second uses an independent generator seeded by [seed, 6143, 2]. In the gap and after the second interval return to the original light observation noise. Keep the observer memory throughout.

The base simulator advances its nominal measurement stream even on noisy ticks. The driver process uses the same random stream across all six runs of a seed and scene. The script checks driver generator states on their common prefix, both underlying streams for the two scales and the sensor streams within each paired run. Traffic reactions may diverge with ego actions. No controller receives the perturbation label, clock, seed, scenario, future trajectory or true neighbor poses.

## Tracking

On each C decision, an independent copy of the original observer processes the same transported median measurements as the active observer. It never scores a candidate or issues a command. Only after a drive ends, compare both sets of track estimates against the simulated poses at the corresponding decision times 0 through steps minus one. A track observation counts once. Record the sum of Euclidean position error, absolute lateral error, absolute speed error and absolute wrapped heading error in degrees for each observer. Divide by the number of track observations within each phase. These are conditional errors on C histories. G0 has no shadow records.

Classify decisions by the current measurement as clean or noisy. Clean includes initial history, normal pre-onset ticks and every recovery interval. Also show the recovery subset separately. A raw trigger occurs when at least half the available tracks exceed the innovation threshold of 0.45 m. Report its rate and the active fraction, which includes the four subsequent decisions unless renewed. Trigger denominators count decisions. Track errors and trigger counts are descriptive and depend on the executed prefixes.

Compare C minus G0 across all paired starts and by perturbation. Average within each of the 16 whole seeds before a paired percentile bootstrap with 10000 draws and NumPy default_rng(488016). Intervals are marginal 95 percent and conditional on the frozen selection. These cases are a sensitivity study, without multiplicity adjustment. The two policies differ in tracking and service costs as well as the clearance score.

## Commands

Run from the package root with Python assertions enabled.

    python -B sensor/stress.py
    python -B sensor/stress.py --smoke
    python -B sensor/stress.py --rerun --workers 3 --lock sensor

The first command validates the archived sensor/stress.csv and summarizes it. For a newly generated calibration, use the directory containing calibration.csv, selection.csv and selection.json as the lock directory. The full run writes results/sensor/stress.csv and compares against the archive if present. Smoke uses the first C configuration in design.py, one independent seed 488999 and one merge scene. It checks all perturbations and compares an instrumented and uninstrumented C drive. It writes no stress table and uses no selection outcomes.
