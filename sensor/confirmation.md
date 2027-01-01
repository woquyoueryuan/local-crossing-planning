# Independent check after the reciprocal match

This design follows inspection of the 487000 results. The original
comparison and all negative findings remain in the report. The question
here is whether a change to geometry alone at the selected static onset
replicates on another set of starts. We freeze both policies at the static
selection in selection.json, without further tuning. Keep both service
weights, the tracking rule and all common candidate and stopping rules.

Use all 64 seeds from 490000 to 490063, S1, S2 and S4 with the same three
disturbances for 576 new paired starts including 192 with sensor shift.
No adaptive stopping, re-selection or further search. Compare C minus G
on near events below 0.50 m at 50 Hz overall, using a two-sided whole-seed
sign flip (threshold 0.05). Require fewer events and no observed increase
in contacts or decreases in mean delivered progress and goal fraction
overall and in the sensor subset. Check lower bounds above -0.02 progress
and -0.05 goals on both panels. Separately report proximity on sensor
shift. Use paired percentile intervals from 10,000 whole-seed draws,
default_rng(490064). This is a local follow-up protocol, without external
preregistration. It does not change the initial policy selection.
