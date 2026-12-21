# One missing pair changes the order at fixed first-grade frequencies

## Result

For the sparse regime and the local class in 39, suppose each type permits all pairs of its two finite endpoint alphabets. Its first symbol is a uniformly random endpoint, including the side. More generally the two positive side probabilities can be different and known, if constant within each type. Then at all feasible m

    Q(m) ≤ min{√k, 6(√log k + 2)} C(m).

The factor 6 is an upper bound from rounding, with room for improvement. In squared risk, the worst ratio over complete pairs at fixed first-symbol frequencies has order log k. A lower bound is β_k² even on a single type. Removing one pair from the support raises the worst ratio to exactly k. Neither conclusion requires a growing-with-n result. Take the fixed-problem limits first. This sharp order distinction is interesting even independently of the exact global constant.

## Proof by fractional matching

In one type let r,c be the two endpoint probability marginals. Delete zero-probability rows and columns, as no witness can use them. The energy constraints now read row and column sums ≤r and ≤c. Each column of Y (a matrix indexed by the pairs s=(i,l)) has zero row and column sums. All side-probability factors cancel.

For a common-law witness, the energy constraints imply row and column sums of the matrix of Euclidean norms ‖Y_s‖ are at most r,c by Cauchy–Schwarz. Conversely any such matrix of norms can be extended to a probability table with exactly these margins by adding an independent coupling of its deficits, normalized to the total deficit. This step uses completeness. Taking the extension as ν ensures Σ_j Y_sj²/ν_s≤‖Y_s‖, as required.

For each metric replace f_j by its double centering g_j under r⊗c, subtracting the two conditional means and adding the grand mean. For a nonnegative direction z, write

    W(z) = max_{P∈F(r,c)} Σ_s P_s ‖z⊙g_s‖.

This is a maximum-weight fractional matching. It also dominates the value against every nonnegative subcoupling. It is at most four times the common-law support K(z), where K includes maximization over the law with the prescribed margins. Indeed choose T_s=P_s z⊙g_s/‖z⊙g_s‖ (zero if needed). Pairing T against z⊙g is the same as pairing its transpose-centering T' against z⊙f. Explicitly T' replaces T by

    T'_{il} = T_{il} − r_i Σ_a T_{al} − c_l Σ_b T_{ib} + r_i c_l Σ_ab T_{ab}.

This has zero row and column sums, and the row and column sums of its norms are at most 4r and 4c by the triangle inequality. Thus T'/4 is common-law feasible by the previous paragraph. In particular W(z)≤4K(z) simultaneously for all directions.

Fix batch witnesses ν_j,Y_j. For a state s and metric j write y=|Y_sj|, v=ν_j(s), e=y²/v. With γ=2/3, set

    p=min(1,γ² y²/v²),      a=y/√p=max(v/γ,y) for y>0.

Set p=a=0 if y=0. Then a√p=y, ap≤γe and a≤v/γ+γe/4 by max(1,t)≤1+t²/4. The last bound implies that a for any ONE j has row/column sums bounded by (1/γ+γ/4) times the corresponding marginal. The ap bound implies that Σ_j ap has sums bounded by γ times the marginals.

Independently draw U_j uniform on (0,1) across metrics, **shared across all states and types**. Set z_j=x_j/√U_j, using the maximizing unit direction x in Q(m). Propose mass a_sj at s for each j with U_j≤p_sj. Let R_i,C_l be the total proposed mass at row i or column l respectively divided by the corresponding marginal. Accept proposed mass divided by max(1,R_i,C_l). This produces a feasible subcoupling by summing the accepted amounts across j. Conditional on U_j, at any state, the expected denominator is at most

    1/γ+γ/4 + 2γ = 3,

since the own-j load is deterministically at most the first two terms, that sum is ≥1, and expected loads of other metrics at each incident endpoint are at most γ. The conditional expectation of its reciprocal is at least 1/3 by Jensen. Each accepted amount sees reward at least z_j |g_sj|. Integrating U_j^(-1/2) on (0,p] therefore gives

    E W(z) ≥ (2/3) Σ_sj x_j |g_sj| |Y_sj| ≥ (2/3) Σ_sj x_j f_sj Y_sj.

The second step uses the zero row and column sums of every Y_j. Average over the types, use the common direction z in the definition of C(m), and combine with W≤4K. This proves Q(m) ≤6 E‖z‖₂ C(m). For U≥1/k Jensen bounds the contribution to the expected Euclidean norm by √log k. For the remainder the expected one-norm is 2Σ_j x_j/√k≤2. The sharp √k general bound follows from 39.

## Lower example with a single type

Take the finite amplitudes a_tj and weights w_t of 32 and include t as a tag in *both* endpoint alphabets. Each alphabet consists of the disjoint union over t of 2k symbols. The marginal at each symbol with tag t is w_t/(2k). Give score zero to pairs with unequal tags, allowing every such pair. Within tag t use the signed shift scores of 30. For any common witness and x, sum the bound ‖Y_s‖₂ max_j x_j a_tj over the row block t. This gives at most w_t max_j x_j a_tj. Equality follows by putting the tag masses on balanced signed shifts for the maximizing coordinates, and taking Y to be the corresponding signed masses. For the batch lower bound let law j in block t have weight w_t and be uniform on the two shifts for j. For each t choose coefficients d_tj≥0 of unit Euclidean norm, and set Y_sj=d_tj ν_j(s) sign(s) in the block. Conditional means vanish, and summed conditional energies equal one at each symbol. Taking d_t proportional to (x_j a_tj)_j gives Σ_t w_t ‖x⊙a_t‖, hence Q(m)≥D of 32. The examples there yield β_k as a limit. Uniform margins are possible as well by approximating each weight by a rational number and cloning whole tags with weight equal to the reciprocal of their common denominator.

## Check and interpretation

The matching proof needs a product completion and double centering. Neither may be used on a graph with missing pairs. The contrast is between two suprema over problems. For a **single** table, allowing the missing pair in 39 with the very same scores actually changes the squared ratio from k to one, proved in 41. There is no claim that the optimal constant in the logarithmic upper bound is β_k. A useful generalization would quantify which incomplete supports still admit inexpensive completion.
2026-12-15T05:41:43+00:00
