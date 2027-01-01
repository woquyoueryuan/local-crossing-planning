# Geometry test design

This is a deterministic numerical check of translating rectangles. The counts describe constructed cases and do not estimate safety in traffic. No trajectory is selected, trained or dropped. All methods use the same geometry. The generator uses separate NumPy PCG64 seeds 314159, 314160 and 314161 in the order below.

* Radial cases use 2,048 examples at each relative heading of 0, 0.5, 15, 30, 45, 60, 89.5 and 90 degrees. Random rays start within 0.6 m of the static configuration boundary. The half displacement has independent direction and length uniform from 0 to 2 m.
* Tangencies use 2,048 random support points of the static configuration polygon with a supporting translation line. Signed normal offsets of -0.00001, 0 and 0.00001 m yield 6,144 cases. These intentionally concentrate on the extra facet.
* Path tests use 360 synthetic crossing configurations, 60 per crossing angle of 15, 30, 60, 90, 120 and 150 degrees. Each offers the same 17 acceleration choices from -2 to 2 m/s². Both agents have fixed headings. Use the chords of their sampled relative positions over 35 successive 0.10 s intervals and label the entire path positive for contact if any chord intersects. These paths are separate from the driving studies and have no feedback or noise.

Compare M, C and Q to the signed Euclidean distance from the relative centre to the convex hull of 32 swept corner sums. Treat absolute values within 1e-9 m of zero as tangent. Count a nonpositive score as a predicted intersection. Verify C against direct minimization over all pairwise breakpoints and interval endpoints. Record the worst numerical error and all false positives and false negatives. Use no sample exclusions or parameter fitting.
