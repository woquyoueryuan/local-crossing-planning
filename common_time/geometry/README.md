# Shared-time separation for translating rectangles

This small benchmark checks three geometric scores against the same continuous motion. The paths are synthetic. The test has no driving policy, traffic simulator, learning, route filtering or recorded traffic data.

## Reproduce

From this folder, run `python3 -B sweep_check.py`. The only dependency outside the Python standard library is NumPy. Verification used Python 3.10 with NumPy 1.21.5 and 2.2.6 and one numerical thread. The script writes `summary.csv` next to itself and checks seven analytic examples. The default run needs no compiler or external source tree.

To test a copy of the planner's C++ function as well, run `python3 -B sweep_check.py --header ../common_time.h`. This optional Linux check requires g++ with C++17 support. Supply a trusted header that exports `interval_test(p,h,q)` for arrays of four signed offsets, summed projection radii and signed half displacements. This check exercises the scoring function in isolation. It compiles a temporary library in this directory and reports its input digest.

The reference C++ header SHA-256 was `35de6fea1ce13d6ba6492158d9da7c0b6a50767bf368724632b1f7b7aeb5e9f8`. Both runs produced a summary with SHA-256 `56b318c7a18078a156e3b3626037808a95016c8c78a36a46ec750f0a1a4112e3`. Minor floating-point differences are possible on other platforms.

## Interface and meaning

Use `G, M, C, Q = scores(d, r, yaw, half)` with float64 NumPy arrays. The first three inputs have shape (N, 2). The relative centre at normalized time t is d + t r for −1 ≤ t ≤ 1. Each yaw row gives two fixed headings in radians. Each row of half gives the two half lengths and half widths in vehicle order, (L1, W1, L2, W2). All distances are in metres.

Let P be the Minkowski difference of the two centred rectangles and h its support function. Use both signs of the body axes to obtain eight unit normals nⱼ and lines with intercept aⱼ = nⱼ·d − h(nⱼ) and slope bⱼ = nⱼ·r.

* G is the largest intercept, the static projected gap at the midpoint.
* M = maxⱼ (aⱼ − |bⱼ|) lets each projection reach its minimum at a different time.
* C = minₜ maxⱼ (aⱼ + bⱼ t) enforces one common time. The dual takes the maximum of M and all (bⱼ aₖ − bₖ aⱼ)/(bⱼ − bₖ) with bⱼ > 0 > bₖ. Zero slopes contribute through M. To see why, fix a trial upper bound on the eight lines. Each constraint clips the allowed time interval from one side. The bound must accommodate each individual line and every lower time limit must be no greater than every upper time limit. These are precisely the terms in the maximum.
* Q adds to M the candidate |n·d| − h(n), with n a unit vector perpendicular to r. If r vanishes, Q = G. The normal set is complete for P plus the segment from −r to r. Its edge directions come from the two rectangles and that segment.

M ≤ C ≤ G. Both C and Q are positive for separation, zero at contact without interpenetration and negative if the interiors overlap at any time. For a separated path of minimum Euclidean clearance D, D/√2 ≤ C ≤ Q ≤ D. If the path penetrates, Q ≤ C < 0 and −C is the maximum instantaneous penetration depth. The sign applies to fixed headings and linear relative translation only.

Two axis-aligned unit squares have P = [−1,1]². With d = (1.2, −1.2) and r = (0.4, 0.4), M = −0.2, C = 0.2 and Q = 0.2√2. With d = (0,0) and r = (0.6,0.6), Q = −√2 and C = −1. With d = (2,2) and r = (0.4,0.4), C = Q = 0.6 and D = 0.6√2. Thus even the extra normalized axis need not return Euclidean distance.

## Checks and counts

The primal check evaluates the maximum of all eight lines at every nonparallel pair intersection clipped to [−1,1] and at both endpoints. Independently, the sign check builds the convex hull of the 16 corner differences translated to both endpoints, then uses ray crossings and the minimum point-to-edge distance. Neither oracle samples time. The largest absolute discrepancies of the Python dual and C++ kernel from the primal were each 3.553 × 10⁻¹⁵ m across 236,728 intervals. Both C and Q agreed with all three sign classes of the hull oracle at a 10⁻⁹ m tolerance.

The fixed schedules appear in [protocol.md](protocol.md). Each rectangle pair has half dimensions (2.30, 0.90) and (2.20, 0.95) m. The radial set uses uniformly random midpoint bearings and uniform radial offsets. The tangency set uses one exposing normal per triplet and offsets the supporting translation by ±10 µm and zero. These cases deliberately emphasize a change of separating axis.

The path set has 360 crossing configurations, with each direction equally likely to be left or right. The agents travel at initial speeds uniform in [12,22] m/s and would reach the crossing at constant speed at times τ and τ + lag. Here τ is uniform in [1.3,2.7] s and lag is uniform in [−1,1] s. The ego acceleration grid generates 17 paths from each shared initial state. The other agent travels at constant speed. Every method evaluates exactly the same 35 straight chords per candidate through positions sampled at 10 Hz. A path's reported score is the minimum over its chords. Statements of exactness refer to these chords. The underlying quadratic ego trajectory can deviate within an interval.

| Set | Cases | Truly separated | M false positives | C or Q false positives |
| --- | ---: | ---: | ---: | ---: |
| Radial boundary | 16,384 | 2,727 | 226 | 0 |
| Constructed triplets | 6,144 | 2,048 | 2,048 | 0 |
| Complete candidate paths | 6,120 | 3,496 | 154 | 0 |

All three tests had zero false negatives. A false positive means the geometric test predicts contact or penetration on a separated path. M is used as a soft margin in the controller, so this count does not measure candidate rejections. The rates depend on the chosen geometric distributions. Paths within one configuration share initial states.

In [summary.csv](summary.csv), group is the absolute relative heading in degrees for radial and path rows, and the signed offset in metres for tangent rows. Rows marked all aggregate the groups. FP and FN denote false positives and false negatives. A suffix gt or lt denotes a strict numerical comparison beyond the sign tolerance. All counts for path rows refer to complete paths.

## Related methods

The sign checks draw on established continuous collision detection.
Eberly, *Dynamic Collision Detection using Oriented Bounding Boxes*, sections 2.2 and 2.3,
treats the additional separating axes associated with relative velocity.
Redon, Kheddar and Coquillart (Computer Graphics Forum 2002, doi:10.1111/1467-8659.t01-1-00587)
describe limitations of requiring a single separating axis over a time interval.
This benchmark tests the values of the signed margins and their implementations.
