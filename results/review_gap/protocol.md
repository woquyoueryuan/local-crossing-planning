# Two-sided gap audit protocol, fixed before running the new simulation

This is a follow-up mechanism experiment after examination of earlier Slot results.
The treatment is restoring both rear guidance and the rear gap cost in Slot relative
to NoRear. Do not tune the controller, resample starts, or drop failed drives.
Keep this study separate from the earlier Shift and replay panels.

## Reactive pressure experiment

Use all seeds 281000 through 281063, each in four conditions, with paired noise and
common initial states across methods. Compare a 3.7 m and a 7.4 m road strip
(ego lane y = 0, additional lane at y = +3.7 m), each with a cruising or a braking
leader. The two background vehicles start in the ego lane, facing forward with
their desired speed equal to their starting speed. Ego starts at 18 m/s and targets
22 m/s. Sample independently in order from uniform intervals using the standard
simulator RNG for that seed: front bumper gap [6,24] m, rear gap [3,15] m,
front speed [14,19] m/s, rear speed [19,25] m/s, braking onset [1,3] s
(drawn in all conditions). Use unmodified nominal following, process noise,
observation noise, ego kinematics, lead_brake rule and Slot / NoRear planners
for 80 steps (8 s) or until contact. This stress design intentionally enriches
fast followers. It does not estimate traffic frequencies or field risk.

Primary endpoint: paired difference (Slot minus NoRear) in minimum realized
Euclidean rectangle clearance to the original follower over the common
post-command prefix at 10 Hz, including contact frames. Keep the original leader
and follower IDs even if the ego passes. Report the analogous leader metric,
observed follower braking (sum of positive successive speed losses on the
common prefix, directly integrating the realized discrete step accelerations),
contact, near, goal, terminal absolute lateral error, jerk and progress.
Retain any background collisions and disclose counts. Report simple paired
means across all starts, resampling 64 entire seeds with replacement 10000 times
(percentile intervals, RNG seed 27037); condition summaries are descriptive.
