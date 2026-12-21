# 282 | Match every pair of assignments in the evolving agent

17 December, 00:15 UTC. After viewing the primary 7B contrast in 272. This is a derivation and a diagnostic, not another independent experiment. Keep new controller development on the development data. Verification of a numerical identity on 272 is allowed by that protocol.

Let W be a fair choice of practice at the start of the stream. Let z=X+2Y record which of the two pages arrived before the current request ended. A memory read is mandatory, and the only decision is which of the two keys to supply. This can be defined when a key has no examples. The identical unassisted context then replaces a read, as in 272. The controller probabilities are h_λ(z)=1/2+λ(Y−X)/2 for the first key. Put V(w,z,r) for subsequent success given weight policy, evidence and key. Let D_w(z)=V(w,z,1)−V(w,z,2). A two-program contrast has P−Q=δ(1,−1,−1,1). Hence

    A(w) = gap(w,+1) − gap(w,0)
         = δ/2 [D_w(1)−D_w(2)]
         = δ/2 J_w.
    J_w = s_1 n_2 + n_1 s_2 − d_1 r_2 − r_1 d_2.

J is exactly the assignment contrast at fixed W in 274/275. The equality holds for any pair of writers even when the two calls are dependent, using the potential joint outcomes in the first line. The product formula requires the factored responses. For a perfect forecast with δ=1/4, the primary test statistic in 272 is half the contrast for the two direct parity assignments of 274. A wrong forecast just changes the observable-from-the-log δ. The ranker and hit are common to W. There are no independence assumptions on approaching the new task.

### Realizable compound policies

In each policy, toss a fair coin for W at training. For each request toss a fresh fair coin for P or Q. In policy +, choose the missing-key rule (λ=1) for W=1 and P, and for W=0 and Q. Use λ=−1 in the other cases. Reverse λ to get policy −. Then W paired with search, W paired with read rule, and search paired with read rule are jointly uniform under either policy. The practical statement is stronger. The laws of (W, stopped log), (stopped log, key), (W, key) all agree including conditioning on current service length under any singleton hit. Here the log includes every bit observed in the search up to termination. The first equality follows from independent search, the second from averaging W, and the last by the matching of individual exposures at each length and the affine form of h. The two policies can use exactly one model, one deployed bank and one observed log each. Payloads and W can covary under this law, and a retrieved payload need not be matched jointly with the log if it changes with W. Expected input tokens match when separated into a function of W and pages and a function of W and key.

The actual difference in expected success is [A(1)−A(0)]/2, since gap(w,1)−gap(w,−1)=2A(w). A difference in differences is not itself an achievable percentage-point gain. There is no optimized choice based on measuring a held-out outcome. The two policies give away mean performance to tighten controls.

### A sharp solution for a fixed search

Fix a law p_z on the observable, finite log in one stratum. For example, take a common mixture of P and Q and condition on the actual terminating identity and length. Let W and key be binary. Every pair of the three assignments has the product law of its marginals with W and key fair. The two complementary designs have first-key probabilities 1/2±t_z/2 for W=1, and 1/2∓t_z/2 for W=0. Conversely all feasible designs take the first form. We need |t_z|≤1, sum p_z t_z=0. If F_z=D_1(z)−D_0(z), the maximum possible separation is

    (1/2) min_m sum_z p_z |F_z−m|.

Subtracting m from every F is free. Choose t by the sign of F−m, splitting the ties so its mean is zero. This works for any weighted median. If the key can use only a compressed observation r(z), replace F by its conditional mean there. Conditional balancing at several service lengths works one length at a time. The construction depends only on the observable stratum and a prediction of F. The best possible separation computed from the true F is diagnostic only. For a single W, an analogous formula with D_w gives the maximum gain over a random key at fixed key probabilities. For arbitrary finite W and key alphabets the sharp width under equal, unspecified pair projections is twice the best uniform error of any pair-additive approximation, by LP duality. At fixed uniform pair margins the formula differs, as above.

Use a current self-test to predict D and F. The loss from optimizing the wrong F for the matched two-policy separation is at most sum p_z |F_z−predicted F_z−c| for every stratum-specific constant c. A mistake in the absolute level of value is free. This follows by optimality under the prediction and |t_z−t'_z|≤2. The entire procedure can be evaluated without assuming that the observed correlation belongs in the weights. Compare to a fixed read for the missing page and random read, and recheck with no-op generations. Initial test on development only. The actual matched combination using P and Q and λ=±1 has no knowledge of the terminal hit in advance and uses no future test labels.
