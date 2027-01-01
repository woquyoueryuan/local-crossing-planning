# Sensor robustness and service preservation

Local design after version 1.2. The former seed panels 467000 and 468000
are development data only. The frozen version 1.2 comparators are G0
(static, 1.20 m and 125) and C0 (common time, 0.90 m and 250).
Generate their new test drives in advance to amortize simulation. Do not
inspect the outcomes until both new policies have been selected and locked.
No evaluation outcomes enter policy development. This is not external
preregistration.

* For selection use only 486000 through 486015. Each configuration sees
  all 16 seeds by three noncrossing scenarios and three disturbances.
  Fix the new static and dynamic families, a common search budget and
  the selection rule before opening the calibration outcomes.
* Test on 487000 through 487063, all nine combinations per seed (576
  starts per policy, including 192 with sensor shift). Test the selected
  common-time controller against G0. The primary outcome is 50 Hz near
  rate (strictly below 0.50 m, including contact) on sensor shift. Require
  a negative estimate and a two-sided exact whole-seed sign flip below
  0.05. For a joint success also require no observed decrease in mean
  delivered progress or goal fraction, no increase in the number of
  contacts or near events, on the sensor panel and overall. Require the
  95% paired lower bounds for both service outcomes to exceed -0.02
  delivered progress and -0.05 goal fraction, on both panels. These are
  study-specific absolute tolerances. They are not safety standards.
* Secondary comparisons include C0 and a static control with the new
  perception and planning rules. Report these even if they favor static
  scoring. Decompose tuning effects by testing the updated static policy
  at the updated common-time setting if the selected settings differ.
  Include steps, longitudinal jerk, speed, off-grid events, and scenario
  and disturbance breakdowns. For percentile intervals use 10000 draws
  of whole paired seeds, default_rng(487064). Use the same 10 Hz stopping
  rules and offline 50 Hz scorer as version 1.2. Conditional on calibration.
  Near and contact counts do not give real-world risk or equivalence.

## Selection and controls fixed before running calibration

The redesigned scores G and C use identical tracking, candidate library
and service terms. Each tries onsets of 1.35, 1.55 and 1.75 m with
weight 200. The endpoint preference has weight 135 and the predicted
progress shortfall weight is 17. These are engineering choices informed
by exploratory work on the earlier 468000 roster. No policy sees the
shift, onset time, episode time remaining, scenario, seed or true tracks.

The floors for mean delivered progress and goal rate are 0.89 and 0.60
on both the full panel and its sensor subset. Minimize total positive
shortfall across the four constraints first. Among feasible settings or
when tied, minimize the average of the overall and sensor risk scores.
Each risk is the near rate plus twice the contact rate. Contacts thus
count three times including their near status. The integer objective in
design.py is this average multiplied by 288. Resolve ties by fewer
contacts overall, fewer sensor contacts, more goals overall, higher
overall delivered progress, lower mean longitudinal jerk and smaller
onset in that order. Exact equality is used. Report any shortfall.

For exploratory attribution, on the 192 sensor test starts rerun the new
C with the original observer, then with both additional service terms
disabled, one ablation at a time. Keep the C setting fixed. Additional
checks on other noise distributions and recordings are exploratory.
