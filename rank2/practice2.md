# Can a reader choose a judge at an omitted budget?

**One direct match beyond PickGap.** Abdaljalil, Serpedin and Kurban's [December 2026 preprint](https://arxiv.org/abs/2612.10757v1) reports eight exact finite-pool expectations for each of three judging rubrics. The best rubric changes between K = 2 and 4. At the only intervening budget, K = 3, either rubric can win even after accounting for reported top-score frequencies. This is a small ambiguity in quality points. The authors compare scaling under rubric changes. Selecting a rubric at the omitted budget is our use of the table. I found no further peer-reviewed table meeting all these criteria in this targeted screen.

## What to audit

[§7](https://arxiv.org/pdf/2612.10757v1#page=7) and [Appendix J.5–6](https://arxiv.org/pdf/2612.10757v1#page=21) fix 20 open-ended prompts, 256 responses per prompt, independent quality measurements, and the same GPT-4o-mini judge with three five-level rubrics. [Sampling](https://arxiv.org/pdf/2612.10757v1#page=22) is without replacement with uniform resolution of score ties. [Equations 11–12](https://arxiv.org/pdf/2612.10757v1#page=23) use the difference of two hypergeometric probabilities for each score block. [Equation 13 and Table 8](https://arxiv.org/pdf/2612.10757v1#page=24) average the conditional expectations equally over prompts. Use only their **Predicted** columns.

| K | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lenient | 27.27 | 27.47 | 27.50 | 27.51 | 27.51 | 27.51 | 27.51 | 27.51 |
| Moderate | 27.96 | 29.04 | 29.56 | 29.75 | 29.86 | 29.92 | 29.93 | 29.93 |
| Strict | 27.75 | 29.16 | 30.90 | 32.83 | 34.61 | 36.09 | 37.34 | 38.56 |

The [quality parser](https://github.com/sabdaljalil2000/best-of-n-judges/blob/5c90f00a35c933380408497b0143bfc763ed3025/srl/tasks.py#L209-L252) bounds grades in [0,100]. Divide quality by 100 for the reader. In [practice2.json](practice2.json), percent signs implement this conversion. Interpret reported gaps in **quality points**. Each input interval assumes ±0.01 points, a full unit of the last place. The paper gives no explicit rounding guarantee. The input leaves singleton means and profile shape unconstrained. Moderate leads Strict by at least 0.19 at K = 2 and trails by at least 0.10 at K = 4.

The **Observed** columns use [random replays](https://github.com/sabdaljalil2000/best-of-n-judges/blob/5c90f00a35c933380408497b0143bfc763ed3025/srl/experiments/e_nq_bar_sweep.py#L157-L179). At K = 4 they favor Moderate over Strict 29.60 to 28.08. This illustrates replay uncertainty. The authors also report prompt bootstrap intervals for gains. Their [public verification script](https://github.com/sabdaljalil2000/best-of-n-judges/blob/5c90f00a35c933380408497b0143bfc763ed3025/verify_nq_prediction.py#L24-L39) checks a pooled calculation. The exact protocol here relies on Appendix J.6. No cache reconstruction or claim about new prompts is involved.

## How much selection practice is documented?

- [Zhang et al., ICLR 2025, Appendix B](https://proceedings.iclr.cc/paper_files/paper/2025/file/214308a2d5e3f83ef9ad2739e1cbc46d-Paper-Conference.pdf#page=16) explicitly select Gemma verifier checkpoints by held-out verification accuracy and [evaluate best-of-16](https://proceedings.iclr.cc/paper_files/paper/2025/file/214308a2d5e3f83ef9ad2739e1cbc46d-Paper-Conference.pdf#page=17).
- [Mire et al., Findings NAACL 2025, p. 5](https://aclanthology.org/2025.findings-naacl.417.pdf#page=5) use high RewardBench performance to choose 17 reward models for a bias audit.
- [Gorinski et al., Findings EMNLP 2023, pp. 7–8](https://aclanthology.org/2023.findings-emnlp.28.pdf#page=7) select checkpoints by greedy validation. Table 1 reports MBPP pass@1,10,100 using 200 samples. Ours scores 25.5, 45.9, 58.7 against 24.5, 45.4, 58.9 for Ours+All (0.2). This compares generators by success of **any** sample, a distinct oracle selection problem.
- [Orlanski et al., Eq. 1](https://arxiv.org/pdf/2506.10056v2#page=2) give the finite rank formula. [Table 1](https://arxiv.org/pdf/2506.10056v2#page=5) compares rankers and throughput at a single K = 64.

This documents real use of individual scores for screening and fixed-budget comparisons. The screen provides no prevalence estimate or evidence of deployment via simultaneous selection over unreported K. It does not establish any erroneous decision by the authors.

## Two finite witnesses for Table 8

The following synthetic panels share all grades, all Lenient and Moderate scores, and every rubric's tie sizes. They satisfy each printed Predicted cell within 0.004 points, all [Table 7](https://arxiv.org/pdf/2612.10757v1#page=23) statistics on the frequency of score 5 at displayed precision, and the five reported point gains on [p. 24](https://arxiv.org/pdf/2612.10757v1#page=24) under nearest rounding. Both have exact singleton quality 6861/256. We impose neither replay outcomes nor bootstrap intervals.

| K = 3 | Lenient | Moderate | Strict |
|---|---:|---:|---:|
| A | 27.42316 | **28.57794** | 28.52526 |
| B | 27.42316 | 28.57794 | **28.59156** |

Each tuple below gives a multiplicity of consecutive prompts, score block sizes from highest to lowest, and block quality totals across those prompts, omitting the largest block. Strict supplies totals for A and B. Assign scores from 5 down, except on the first Strict prompt where scores start at 4, following Table 7's single zero. The prose on p. 22 indicates all prompts attain the maximum. This conflicts with the one Strict prompt reported to lack a 5 on p. 23. The witness follows the numerical table. Each prompt totals 6861. Divide each supplied total by its multiplicity, giving one extra point to each of the first r prompts when the remainder is r. The largest block gets the balance.

**Joint realization.** For each prompt, start with 52 grades of 100, 171 of zero, one of 61 and sixteen pairs summing to 100. This gives 256 slots totaling 6861. For each supplied block in each of L, M, Strict A and Strict B, give it a distinct pair whose first grade equals that prompt's block total modulo 100. At most sixteen pairs suffice. Fill each such block using its first grade, as many 100s as the quotient by 100, then zeros. The code verifies the available counts for each rubric separately. That rubric's largest block receives every leftover slot. Unused pairs can be (0,100). All four score assignments can thus coexist on the same slots.

For a block spanning ranks a+1 through b, multiply its mean by the probability of avoiding the first a ranks minus that of avoiding the first b. Run this exact arithmetic check beside `practice2.json`.

```python
import json
from math import comb
from fractions import Fraction as Q
from statistics import median

L = [
    (1, [34,222], [921]),
    (2, [85,171], [4676]),
    (4, [174,82], [8087]),
    (2, [200,56], [1761]),
    (1, [204,52], [821]),
    (1, [205,51], [804]),
    (9, [247,9], [2988]),
]
M = [
    (1, [8,16,28,204], [456,893,2719]),
    (3, [17,49,62,128], [556,445,14479]),
    (2, [41,129,55,31], [3308,6409,196]),
    (3, [75,132,25,24], [9002,6237,226]),
    (1, [125,39,92], [121,279]),
    (1, [126,130], [5161]),
    (9, [214,21,21], [15049,573]),
]
S = [
    (1, [1,255], [72], [54]),
    (1, [1,255], [25], [3]),
    (3, [2,18,55,181], [230,1964,4749], [209,173,10817]),
    (3, [6,250], [952], [153]),
    (2, [13,16,129,98], [654,1677,4916], [1126,100,639]),
    (6, [16,32,62,72,74], [3771,5319,10097,10812], [6927,5767,1196,12707]),
    (4, [105,45,90,16], [4525,8993,1893], [13302,1137,6209]),
]
def check(groups, name, alt=0):
    top = []
    def weight(a,b,k):
        return Q(comb(256-a,k)-comb(256-b,k), 20*comb(256,k))
    cells = table[name]
    F = dict.fromkeys([1,3,*map(int,cells)], 0)
    for n,w,*variants in groups:
        top += [w[0]] * n
        sink = w.index(max(w))
        z = variants[alt].copy()
        z.insert(sink, n*6861-sum(z))
        a = 0
        for width,total in zip(w,z):
            for k in F:
                F[k] += weight(a,a+width,k) * Q(total,width)
            a += width
        assert a == 256
        for i in range(n):
            ones = zeros = 0
            for j,total in enumerate(z):
                if j == sink:
                    continue
                v = total//n + (i < total%n)
                assert 0 <= v < 100*w[j]
                ones += v//100
                zeros += w[j]-1-v//100
            assert ones <= 52 and zeros <= 171
    if name == "Strict":
        top[0] = 0
    assert len(top) == 20 and F[1] == Q(6861,256)
    for k,(a,b) in cells.items():
        center = (Q(a[:-1])+Q(b[:-1]))/2
        assert abs(F[int(k)]-center) < Q(4,1000)
    pooled, med, counts = {
        "Lenient": (768,799,[0,0,0]),
        "Moderate": (497,490,[1,0,0]),
        "Strict": (111,57,[10,5,1]),
    }[name]
    assert abs(Q(sum(top),5120)-Q(pooled,1000)) < Q(1,2000)
    assert abs(Q(median(top))/256-Q(med,1000)) < Q(1,2000)
    assert [sum(x<r for x in top) for r in (16,4,1)] == counts
    print(name, float(F[3]))
    return F[256]-F[2], F[3]

with open("practice2.json") as f:
    table = json.load(f)["models"]
(l, l3), (m, m3) = check(L,"Lenient"), check(M,"Moderate")
for alt in (0,1):
    s, s3 = check(S,"Strict",alt)
    assert l3 < min(m3,s3) and (s3 < m3 if alt == 0 else s3 > m3)
    for gain,p in zip([l,m,s,s-l,s-m],["0.24","1.97","10.82","10.58","8.85"]):
        assert abs(gain-Q(p)) < Q(5,1000)
```
