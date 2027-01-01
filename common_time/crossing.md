# Crossing transfer and command audit

This is a separate exploratory comparison at the previous static setting of
1.20 m and weight 125. All three margins retain these values. It is independent
of model selection on the non-crossing calibration panel.

The command audit evaluates 360 previously used starts. Use seeds 95000 to
95023 in nominal and sensor shift in both response modes, 94000 to 94015
under the three shifts in perturbed layouts, and 395800 to 395823 over nine
non-crossing cells. At every tick, execute only the common-time policy.
Within the top admissible priority tier, compute the virtual static, axiswise
and common-time rankings using the same state, trajectories and cost weights.
Record how often a strict upper/lower separation proves the first command
unchanged, both with and without grouping by identical commands. Use a
1e-8 cost cushion. A matching first command need not give the same next
internal target. Rows are paired within a tick, not independent policy drives.

After designing this audit, we fixed a separate closed-loop crossing test
on previously unused layouts to assess actual transfer. Use seeds 469000
to 469023 under nominal and sensor shift in both reactive and passive
screened traffic. Use 469100 to 469115 under shifts A, B, C in perturbed
layouts. Each of 144 starts gets all three policies. Each controller evolves
on its own history. Report 50 Hz near encounters and contacts, 10 Hz
penalized passage time, task completion and longitudinal jerk. Pair
common-time minus each reference within each cohort and resample whole
seeds (10000 draws, default_rng 469124). Do not pool the two response
modes as independent layouts. This protocol is local and exploratory.
