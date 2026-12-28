# Technical follow-up: How much dependence can change a leaderboard?

The central claim is that a single shared random bit, combined with target-informed but individually uniform assignments, can turn an extremely improbable championship into a likely outcome without changing any model's expected accuracy.

## 1. Assessment and attempted falsification

The additional evidence substantially strengthens the case. In particular, the prompt-level bound and the single-bit construction address complementary weaknesses of the earlier result: whether coordination must extend across prompts, and whether it requires elaborate optimization against competitors.

I find the new mathematical arguments sound. **I cannot independently verify the reported numerical instances**, since neither the new implementation nor the underlying arrays are enclosed.

### Prompt-independent upper bound

The proposed argument is valid. Comonotonic coupling maximizes the sum of the row surpluses in convex order within each prompt. Independent addition preserves convex order, so the convolution of these extremal prompt sums dominates every admissible total surplus in convex order. Applying the convex function \((z-c)_+\) gives the claimed bound.

Two qualifications matter:

- The maximizing within-prompt coupling can differ by rival. This is legitimate for upper bounds followed by a union bound, not evidence of simultaneous attainability.
- The reported 0.035621% is an upper bound, not an estimated worst-case probability. It excludes majority reversals under prompt independence without establishing their actual frequency.

This is considerably more informative than the earlier experiment with one particular prompt-shared uniform variable.

### Single-bit construction

For a row with \(n\) options, let \(a\) options strictly exceed the target-score cutoff and \(b\) equal it. The fraction of each cutoff option allocated to the high branch is

\[
r=\frac{2n-3a}{3b}.
\]

Writing \(u_j\) for the allocation fraction (one, \(r\), or zero), the conditional probabilities are \(3u_j/(2n)\) and \(3(1-u_j)/n\). Their mixture is exactly \(1/n\). This remains correct for completely tied rows and when \(3\nmid n\).

The crucial independence is **conditional on the branch**. Unconditional convolution would be incorrect. Nor are the twelve rival-failure events conditionally independent; the proposed maximum/union sandwich correctly avoids that assumption.

**Most decisive new numerical consistency check:** The reported interval has width \(9\times10^{-14}\). Consequently, the high-branch sandwich must have width at most \(1.35\times10^{-13}\). Moreover, its championship probability must exceed 47.5%, even allowing certain victory on the low branch. Thus on the high branch the sum of all individual failure probabilities except the largest must be at most \(1.35\times10^{-13}\). This is an unusually strong, readily falsifiable implication. I would request the twelve conditional failure probabilities for both branches.

The previous equality argument also survives scrutiny: the reported mean deficit implies an approximately 349-decision conditional deficit on optimal-law losses, consistent with the 325-decision minimum. That conclusion concerns the exact optimizer, not necessarily the new single-bit law.

## 2. Remaining concerns and eight-page priorities

**Major — Interpretation.** The new construction removes rival-score access during assignment and removes file optimization. It does not remove deliberate targeting, knowledge of correctness, or cross-prompt coordination. Runner-up selection itself uses published competitive information. These distinctions should appear in the abstract.

There is a useful analytical negative control: independently scramble the target ordering within every row before applying the branch rule. Averaged over those scramblings, each branch recovers independent uniform assignment exactly. Thus shared randomness alone need not produce the effect; its alignment with target performance is essential to this explanation.

**Major — Independent numerical provenance.** Exhaustive permutation enumeration addresses the earlier support concern. The shared parser and quota decoder remain common failure points. The new experiment is particularly valuable because it bypasses the quota decoder entirely. I would prioritize an independent reconstruction from released comparison records through the option-score arrays, explicitly documenting the four error cases.

**Moderate — Scope and selection.** Report the complete task-panel matrix, including the six results below 1%, and disclose how the two-thirds parameter was selected. A common, untuned parameter is substantially more compelling than a retrospectively selected favorable example.

I would organize the paper around four increasingly informative regimes:

| Assignment regime | GPQA result as reported |
|---|---:|
| Independent uniform rows | Runner-up overtakes leader ≈1.4 ppm |
| Arbitrary dependence within independent prompts | Any strict overtake ≤0.035621% |
| Single shared bit, target-informed | Runner-up championship ≈65.006% |
| Unrestricted coupling | Exact maximum 83.686% |

Label the differing events explicitly. Retain the all-target theorem and sharp certificates; compress deterministic reachability into motivation and separate the renewal work.

**Oral potential is high.** The strongest outstanding-paper case would combine independently reproducible certificates with a precise evaluation-design lesson: marginal auditing cannot replace auditing the randomization procedure. I would not require another benchmark. A demonstrated practical audit or prevention mechanism would strengthen the case further. Nothing presented establishes actual curator misconduct.

**Technical assessment:** Soundness 4/5, conditional on numerical verification; excitement 4.5/5 for the separation between regimes; confidence 4/5 in the mathematics; reproducibility 3/5 given the absent inputs. I would currently advocate the technical contribution for conference-level consideration, with stronger advocacy after independent reproduction.

## 3. Independent executable check

The following uses integer-weight polynomial convolution with Python arbitrary-precision integers. It computes exact rational bounds without floating-point arithmetic, simulation, optimization, or the original certificates. A surplus of zero counts as failure. I have not executed it.

```python
import numpy as np
from fractions import Fraction

def check(rows, target):
    assert len(rows) == 512 and target == 10
    branches = ([], [])

    for x in rows:
        assert x.ndim == 2 and x.shape[1] == 13
        assert np.issubdtype(x.dtype, np.integer)
        assert np.all((0 <= x) & (x <= 5))
        x = x.astype(np.int64)
        n = len(x)
        assert 1 <= n <= 120
        t = x[:, target]
        cut = np.sort(t)[-((2*n + 2)//3)]
        a = int(np.count_nonzero(t > cut))
        b = int(np.count_nonzero(t == cut))
        r = 2*n - 3*a
        assert 0 < r <= 3*b

        high = np.where(t > cut, 3*b, np.where(t == cut, r, 0))
        low = 3*b - high
        assert high.sum() == 2*n*b and low.sum() == n*b
        for branch, w in zip(branches, (high, low)):
            w = w // np.gcd.reduce(w)
            branch.append((x, w))

    def bounds(branch):
        D = 1
        for _, w in branch:
            D *= int(w.sum())
        failures = []

        for j in range(13):
            if j == target:
                continue
            p = np.array([1], dtype=object)
            offset = 0
            for x, w in branch:
                h = np.zeros(11, dtype=np.int64)
                np.add.at(h, x[:, target] - x[:, j] + 5, w)
                nz = np.flatnonzero(h)
                lo, hi = int(nz[0]), int(nz[-1])
                offset += lo - 5
                q = np.array(h[lo:hi+1].tolist(), dtype=object)
                p = np.convolve(p, q)
            assert sum(p) == D
            failures.append(sum(p[:max(0, 1-offset)]))

        return (Fraction(max(0, D-sum(failures)), D),
                Fraction(D-max(failures), D))

    H, L = map(bounds, branches)
    return tuple((2*h + l)/3 for h, l in zip(H, L))
```

The returned interval should lie inside the published interval if its endpoints were conservatively rounded. Exact object convolution may be slow, but it provides a deliberately different arithmetic verification path. A discrepancy would warrant comparing branch-specific failure counts before drawing conclusions about the construction itself.