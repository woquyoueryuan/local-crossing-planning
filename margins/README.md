# Can a stronger static penalty explain the change in near encounters?

This exploratory design was fixed locally before simulating the stronger
policies. It was motivated by the results on earlier seeds. It is not a
public preregistration. The three comparisons use the same scenario generator
and frozen forecasting weights. No recorded data are used.

1. Fit on 108 previously used starts (93000 through 93011, S1, S2, S4,
   disturbances A, B and C). The archived dynamic and original static policies
   use a 0.90 m threshold and a weight of 125. Simulate three stronger static
   penalties (1.05 m, 125), (1.20 m, 125) and (0.90 m, 250). Set only the
   projected displacement to zero in each static arm. Preserve all other costs,
   the speed cap, the progress floor and the 384 base candidates with the same optional second speed tier.
2. Among those three alternatives, prefer no increase in contacts over
   the dynamic policy and an absolute mean delivered progress difference
   of at most 0.005. This tolerance is a selection heuristic. Rank eligible
   alternatives by fewest near encounters, then by smallest absolute difference
   in mean delivered progress, then by list order. If none qualifies, minimize
   excess contacts, then absolute progress difference, then near count and
   list order. Always report the calibration outcomes.
3. Freeze this choice and evaluate it with both original policies on 24
   separate seeds (395800 through 395823), nine non-crossing starts per
   seed. No retuning or reranking uses these starts. Report all 216
   paired starts. The primary contrast is the 10 Hz near rate (minimum
   clearance below 0.5 m including contacts) for dynamic minus selected
   static. Report contacts, goals, mean delivered progress and longitudinal
   jerk alongside the primary contrast. Report near counts by A, B and C.
   Draw 10000 paired samples of the 24 whole seeds, retaining all nine
   starts per seed (NumPy default_rng, seed 395824). Intervals are marginal
   2.5th and 97.5th percentiles, conditional on the selected comparator.

From the root, use `python -B margins/run.py --workers 4` to re-execute the
324 calibration drives followed by 648 evaluation drives. The output is
written to results/margins/. Use `python -B margins/analyze.py` to check
the supplied scalar outcomes, or add `--rerun` to use the regenerated files.
