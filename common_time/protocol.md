# Common-time comparison

This local protocol was written before running the comparison, after the
previous static-strength results. It is not an external preregistration.

* Compare Static (zero translation), Dynamic (previous axiswise half-step)
  and Swept (minimum over one shared continuous time of the maximum signed
  support residual). Both moving arms use exactly 0.05 s, half the 10 Hz
  interval. The physical time span is fixed. Each arm receives the same six
  pairs in the same order: onset in {0.90, 1.20, 1.50} m crossed with weight
  in {125, 250}, onset outermost. No other planner component changes.
* Select within each arm on seeds 467000 through 467009 (90 starts each).
  The nine cells per seed are highway_cutin, onramp_merge and braking_wave
  under shift_behavioral, shift_multimodal and shift_sensor. Prefer mean
  delivered progress >= 0.89 and at least 60% goals, then fewest 50 Hz
  contacts, fewest 50 Hz near encounters, highest progress, lowest jerk
  and grid order. If no setting meets both floors, minimize the sum of the
  positive shortfalls first. Selection floors apply only to calibration.
* Freeze all choices before opening 468000 through 468031 (288 further starts
  per arm, same cells). If Dynamic and Swept choose different settings, also
  evaluate Dynamic at the Swept choice to isolate the formula at fixed tuning.
  Keep this diagnostic separate from the three-arm comparison.
* Primary endpoint: paired difference in 50 Hz near rate, Swept minus Static.
  A near encounter is minimum clearance strictly below 0.5 m, including
  contact (<= 1e-4 m). Reconstruct held inputs and interpolate neighbor poses
  without allowing the 50 Hz scorer to feed back. Keep 10 Hz stopping rules.
  Average the nine differences per whole seed. Bootstrap 32 seeds with
  replacement 10000 times (NumPy default_rng 468032, percentile 95%).
  Use an exact two-sided whole-seed sign flip under within-seed exchangeability.
  Additional contrasts, endpoint thresholds, contact, delivered progress,
  goals and RMS longitudinal jerk are exploratory. Report trade-offs even if
  the primary contrast is favorable. No claim of equivalence from ties.
* Count common-time corrections on the evaluated candidate pairs for Swept
  (post-filter and G < 3 m, including repeated prefix work), strict sign
  changes and changes to the candidate-step penalty, tolerance 1e-8 m.
  These are descriptive kernel counts, not independent encounters.
