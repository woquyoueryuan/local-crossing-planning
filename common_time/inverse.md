# Can reference margins reproduce a first command?

This diagnostic was designed after the same-state command audit. Only the
272 drives with at least one G or M disagreement against C were repeated.
Each repeated drive had to agree with the original command counts and
scalar outcomes. This adds no independent starts. At agreement the original
reference penalty is already an example, so the search only concerns
disagreements. The current target, priority, candidates, and traffic are fixed.

For each surviving rollout, export its base cost B (including the speed cost),
an indicator of the issued first command, and the 35 G and M minima. Set
the minimum to 3 metres above the cutoff and when no pair was evaluated.
Use the paper's rational discounts (1750 - 31 k)/1750 at k = 1,...,35.
The variable penalty is a single convex nonincreasing function of that
minimum, identical for all candidates and steps in a decision.

For each continuation z of the C command, seek a mixture of different-command
rivals with strictly smaller base cost and no greater weighted sum of
positive parts of (threshold minus minimum). Test every threshold in z
and 3 m. Between consecutive knots of z the difference is convex. The
paper proves that this finite test characterizes exclusion, allowing ties.
Mixtures can vary with the continuation. They never control the vehicle.

The solver tries single rivals and then linear programming. It rounds
nonnegative masses to integers, normalizes by their sum, and checks
the inequalities with integer arithmetic on the exported binary64 inputs.
The base cost advantage must exceed 1e-6. Failure to verify a certificate
leaves the decision unresolved. This yields a lower bound on exclusions.
Alternative optimal mixtures can differ across solver versions.

## Inspect the archived witnesses

    python -B common_time/inverse.py
    python -B common_time/verify_witnesses.py

The second check uses only the standard library and independently evaluates
the archived inequalities with fractions. In inverse.csv the episode number
is the zero-based row of commands.csv and the tick is zero-based. Support is
the largest number of rivals in any one mixture for the decision, or zero
if unresolved. In witnesses.jsonl each line is a pair of an episode_tick_method
key and a list of [target, rivals, integer masses] triples. Cost records
store B first, then the 35 margins. Exact duplicate target records are
merged. The small file suffices to check the inequalities. To regenerate
group membership, decisions and all candidates, use the full procedure.

## Reproduce from the planner

    python -B common_time/export_costs.py --workers 4
    python -B common_time/inverse.py --rerun --workers 2
    python -B common_time/verify_witnesses.py --rerun

The short verification refers to the exported numerical inputs. It does
not certify bitwise stability of every floating-point operation, a full
trajectory, or policies with other features, weights over time, action
sets or eligibility rules. An exclusion gives no ordering of safety.

## Repeated decision records

Run "python -B common_time/duplicates.py" to inspect tables.csv and add
--rerun after the full procedure to regenerate it. Each row gives the
episode and tick, number of candidates and SHA-256 of the ordered candidate
matrix stored as 75 little-endian float64 entries per row in C order.
Columns contain the base cost, same-command indicator, two disagreement
flags, candidate index and both sets of 35 minima. Shared early histories
can cause repetitions across response modes or shifts. Of 1140 logged
decisions, 928 have different tables. G and M exclusions cover 15 and
three different tables. Distinct tables are not independent trials.
