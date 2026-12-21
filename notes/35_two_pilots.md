# Finite separation with just two pilot labels

Improves the predefined grid calculation in 33. During exploratory analysis of the two-type family, an exact two-pilot rule emerged. It is simpler and stronger than the asymptotically growing pilot, but is tailored specifically to this example. This follows the 33 experiment and should be described as such. Use the same b=√2−1 and the same two-type shift family with two equally sized groups of N cases. Centered scores are in [−1,1] and all formulas here are in these units.

Select one uniform pilot per group. A full answer reveals a coordinate and a sign. Let u,v denote the two unknown fractions of coordinate one. Let X,Y be the indicators for coordinate one on the two respective pilots. Allocate a fresh uniform-within-group draw to group one with probability p=1−1/√2, 1/2 or 1/√2 according as X+Y is 0,1,2. Draw the remaining B−2 indices i.i.d. with replacement, retaining the possibility of drawing the pilots again. Duplicate answers are paid for only once. Divide the centered score by twice its group's sampling probability. The mean of these draws is unbiased for the corpus score conditional on the pilot. Multiplying it by √(B−2)/(1+√(B−2)) gives a minimax-style shrinkage rule.

The first coordinate's second moment, averaged over the pilot, is

    M₁(u,v) = (u E[1/p]+b² v E[1/(1−p)])/4.

The second is M₁(1−v,1−u). This does not require the signs to be balanced. In the degree-(2,2) Bernstein basis on [0,1]², writing z=√2, M₁ has coefficient matrix

        0             (3z−4)/8       3/2−z
        (2+z)/8       3/8            (10−5z)/8
        1/2           1−3z/8         1/2 .

Every entry is at most 1/2. The basis forms nonnegative weights summing to one. Thus the worst-coordinate RMSE of the shrunken estimator is at most

    √(1/2)/(1+√(B−2)) .

This matches the sharp C at leading order while using exactly two pilot attempts, regardless of n or B, for this particular problem.

Conversely any batch allocation has identical expected sample counts across the two priors, one per objective, in which all units have that objective's coordinate. Conditional on each type's own sign mean, signs are i.i.d. with independent Beta(a/2,a/2) laws for plus probability. Select the maximizing concentration a from 26 for N and B/2. Grant the objective index to the estimator after selection. Every log is uninformative. With l distinct queries from that type, the expected posterior variance of its *finite* sign mean is

    g(l)= a (N−l)(N+a) / [N²(a+1)(a+l)] .

Indeed the unseen fraction squared times a/[(a+1)(a+l)] is the uncertainty in the common sign parameter. Another (N−l)a/[N²(a+1)] comes from residual sign noise. This is decreasing convex in l. The two types are conditionally independent, so after averaging the coordinate-specific lower bounds, Jensen at B/2 yields worst-case root MSE ≥

    √(1+b²)/2 ⋅ r(N,B/2)

for positive even B<2N. In particular take N=4096 and B=64. This is strictly greater than the upper bound achieved by the two-pilot procedure. Only two questions and four endpoint categories are required. Gram matrices, pilot coefficients and the exact inequalities should be tested with rational/symbolic arithmetic. The strict guarantee is a *worst-case* one. The one-batch estimator can win on a given corpus.
2026-12-15T04:55:42+00:00
