# Frozen sensitivity schedule for longitudinal progress and lateral recovery

Test the dynamic-versus-static term on new starts outside scripted crossings.
Keep S1, S2 and S4 and all A/B/C disturbances. Use seeds 274100 through
274123 inclusive (24 seed blocks, 216 drives per arm). No exclusions.
The existing model and references remain frozen. Use EnvelopeStatic and
Envelope exactly as in the previous comparison, plus one diagnostic arm
with the terminal squared lateral position coefficient changed from 3 to
12 throughout Envelope, including its Slot anchor. No changes to lateral
goals, time budget, driving scenario, or evaluation. Do not replace the
original planner or tune coefficients after inspection. The diagnostic
comparison is exploratory. In addition, replay Envelope on the original
108 non-crossing starts (96000 through 96011) to validate observed
endpoints against archived data and measure terminal errors directly.

Compare near drives, contact, goal and its failure categories, delivered
progress, lateral error, and longitudinal jerk on all assigned starts.
Use 10000 paired seed bootstrap replicates with seed 13777. No correction
for multiple comparisons. This is a local protocol, not preregistration.
