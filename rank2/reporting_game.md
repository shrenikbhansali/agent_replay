# How much information does a rounded table add?

## Experiment and scope

Fix the same $T$ slots for every prompt. Order scores from best to worst. The mean grade at rank $i$ is $x_i$. Tie blocks contribute their average. With $w_{ki}=\binom{T-i}{k-1}/\binom{T}{k}$, accuracy on a uniform $k$-subset is $F_k=w_k x$. The pass fraction $F_1$ is known. All accuracies refer to a fixed population and a common scoring rule. These are exact subset means before rounding. Neither sampling noise over questions nor the randomness in approximate replay estimates is included unless explicitly budgeted. A table with Monte Carlo estimates needs an additional simultaneous tolerance term.

Allow arbitrarily many equally weighted questions. All rational $x\in[0,1]^T$ are feasible. For even $T$ and $\sum_i x_i=T/2$, realize the profile with exactly $T/2$ passes and $T/2$ failures on each prompt. Indeed, a vector in the box summing to an integer is in the convex hull of the binary vectors of that sum. A nonbinary vector has at least two noninteger components, so it can be split by opposite perturbations in those coordinates. For rational inputs this produces rational weights and clearing denominators gives a finite population. Any such word can be realized by distinct scores on fixed identities sharing those grades. Partial score ties only convexify the forward prediction.

## A sharp scalar guarantee

Fix a set $S$ of budgets, including 1, with error tolerances $\epsilon_s$ and $\epsilon_1=0$. For nearest rounding of percentages to two decimal places use $\epsilon=1/20000$ in probability units. The following expression is the smallest possible worst-case absolute error for recovering $F_k$ from this table alone, taking the supremum over populations, with the known pass fraction also varying. The same worst error already occurs in the limit at $F_1=1/2$.

$$
B_k(S)=\min_a \left\{\tfrac12\|w_k-\sum_{s\in S}a_sw_s\|_1+\sum_{s\in S}\epsilon_s|a_s|\right\}
=\max_{\substack{\|z\|_\infty\le 1/2\\ |w_s z|\le\epsilon_s,\ s\in S}}w_k z .
$$

For any coefficients, output $1/2+\sum_s a_s(\widehat F_s-1/2)$. The triangle inequality proves the first bound. Dualizing the box-constrained maximum proves equality, as in [Ettehad and Foucart](https://foucart.github.io/publi/OR_Uncertainty_v2.pdf). The two profiles $x^\pm=\frac12\mathbf1\pm z$ can yield identical reports centered at one half while their accuracies differ by $2w_kz$. For literal rounding assume one half is a grid point. Shrink $z$ toward zero to avoid ambiguity at half steps. With rational tolerances a rational optimizer exists, and rational contraction gives finite examples. Thus the nonlinear minimax error equals that of the best centered linear rule. For the whole curve in sup norm take the maximum of $B_k$. The same $z$ need not maximize losses at every budget.

## Exactly incorporating *every* balanced pairing

Now add the entire indexed family of pairwise reports for one balanced stratum $P=N=T/2$, under strict scores. Use the [exposure and pooling conditions](identified.md). Exact $F_2$ comes free from the uniform average of file totals, so include $2$ in $S$ with zero tolerance. Write $R_c$ for cyclic shift by $c$ ranks. Let

$$
D=\operatorname{conv}\{(I-R_c)y:\ y\in\{0,1\}^T,\ \sum y_i=P,\ 0\le c<T\}.
$$

**Theorem.** The minimax error with the additional family of reports is
$$
B_k^{\rm files}(S)
=\frac12\max_{\substack{d\in D\\ |w_s d|\le 2\epsilon_s,\ s\in S}}w_k d
=\min_a\left\{\tfrac12 h_D(w_k-\sum_{s\in S}a_sw_s)+\sum_{s\in S}\epsilon_s|a_s|\right\}.
$$
Here $h_D(v)=\max_c\{\text{sum of the $P$ largest entries of }v-R_c^\top v\}$. A convex program with $O(T^2)$ variables suffices. Use $a_c\in[0,\lambda_c]^T$ with $\sum_i a_{ci}=P\lambda_c$, $\sum_c\lambda_c=1$, $d=\sum_c(I-R_c)a_c$. This follows from the fixed-sum box decomposition above. The second equality follows by linear programming duality.

**Upper bound.** By the [circular word lemma](stratum_audit.md), two arrays with identical observations have words equal up to rotation, independently by row. Thus their profile difference lies in $D$. Every pair of compatible tables obeys the displayed tolerances, and midpoint recovery costs at most half the diameter. A constructive estimate needs no enumeration of consistent arrays. For the residual $v=w_k-\sum a_sw_s$, each row's circular word is determined. Take the midpoint between the minimum and maximum of $v\cdot y$ over its cuts, average those midpoints and add $\sum a_s\widehat F_s$. The residual error is at most $h_D(v)/2$ as any two cuts differ by a rotation. Add the table error to get the claimed rule.

**Lower bound with fixed identities.** Write any rational $d\in D$ as a rational convex combination of the generators. Realize each generator by the two possible orders $y,R_c y$ of the same slots. Add a twin row with orders $1-R_c y,1-y$ in the respective worlds, an inverse rotation of a complemented word. Both words have $P$ passes. In each row fix pass/fail identities and transport them through the rotation. Differences in every indexed file are constant across assignments on that row. Their pooled sum vanishes because $w_2d=0$ and the grade counts are fixed. The mean profiles are now exactly $\tfrac12\mathbf1\pm d/2$, so the same central printed table works, again with rational shrinkage if needed. Equal-weight finite populations attain the supremum arbitrarily closely. This proof uses a fixed choice of budgets. It does not give an adaptive lower bound after an initial complete family of reports.

**Comparison.** Always
$$
\tfrac12 B_k(S)\le B_k^{\rm files}(S)\le B_k(S).
$$
The second inequality is immediate. For any admissible $z$ in the table-only game, write $\mathbf1/2+z$ as a mixture of balanced words. Pair each such word with a uniformly random rotation of itself. Then $d=z\in D$ since averaging rotations gives the all-half vector. Its reports are admissible, proving the first inequality. Consequently even an entire family of indexed file totals can save at most a factor two in *worst-case reconstruction error* beyond exact $F_1,F_2$ and any fixed other table entries. A particular observed report may still eliminate all ambiguity. A single repeated-edge grid and mixed-grade tie averages need separate assumptions for the rotation lemma. The lower construction itself uses strict scores.

## Necessary size even for adaptive reports

Suppose a reader knows $F_1$ and adaptively requests at most $m$ other budgets before estimating the curve. Test an even pool size with all prompts balanced. Let $I$ contain $r=m+1$ budgets and take any rational $T\times r$ matrix $A$ with zero column sums. Set $M=\|A\|_{\infty\to\infty}$ and $\eta=\|W_I A-\mathrm{Id}\|_{\infty\to\infty}<1$ (maximum absolute row sums). Then no deterministic rule, even with exact answers, can guarantee worst-case error below $(1-\eta)/(2M)$.

Indeed, answer every request with $1/2$. The selected $m$ rows of $WA$ have a common nonzero rational null vector $b$ with $\|b\|_\infty=1$. The two balanced profiles $\frac12\mathbf1\pm Ab/(2M)$ reproduce this transcript and differ by at least $(1-\eta)/M$ somewhere in $I$. Rationality gives finite realizations. If the population size is announced in advance, take a common denominator across the finitely many possible sets of requests and replicate the rows to that size. This is a lower bound over arbitrary finite sizes, without a limit on the denominator. It assumes the chosen budget identities themselves convey no extra information about the hidden profile. It does not apply to selecting the display *after* seeing all the values as an additional coding channel.

The [width certificates](evidence/reporting/) can be verified using only Python integers and fractions with
~~~bash
python3 -B -m rank2.width rank2/evidence/reporting/width_{32,64}.json
python3 -B -m rank2.short_table rank2/evidence/reporting/short_{32,64}.json
~~~
The LP search and exact verifiers are separate. Approximate inverse quality and every bound follow from the stored rational matrices irrespective of how nodes were chosen. These are certificates of sufficiency or impossibility, with no optimality claim for the numerical search.
