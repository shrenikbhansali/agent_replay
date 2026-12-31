Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

What Can a Reward Model Leaderboard Certify About Best-of-K?
Anonymous ACL submission
Abstract
001
A practitioner comparing reward models wants
002
the one that selects the best answer from K
003
candidates. What can a benchmark establish
004
at a budget it omits? We characterize what
005
remains known after disclosing aggregate ac-
006
curacy under every equal-exposure pairing of
007
correct and incorrect answers. On 1,043 Col-
008
lege Math questions, all 24 rankings of four
009
judges at K = 64 remain possible even after
010
disclosing the first sixteen selection accuracies
011
to two decimals in percent. Yet eleven well-
012
placed accuracies suffice to recover the whole
013
curve within 0.05 percentage points given the
014
pass rate. We prove ten cannot guarantee this
015
precision, even with adaptive queries. Our au-
016
dit combines printed means and score frequen-
017
cies to certify winners at 246 of 247 omitted
018
budgets in a published rubric comparison. In
019
a masked test on two MATH panels, moving
020
five columns certifies near-optimal choices at
021
28 and 29 of 31 budgets, up from 20 on both.
022
Simple interpolation already picked the right
023
models there. We distinguish this gain in assur-
024
ance from the cost of actually choosing by a
025
pair score.
026
1 Introduction
027
Sixteen consecutive columns on a leaderboard
028
show precisely the same result for two judges. At
029
every budget from one answer to sixteen, each
030
judge selects a correct answer half the time, to
031
the displayed precision. Every pairing of correct
032
answers with errors also produces exactly the same
033
number of wins for the two judges. One of them
034
always solves the question given all 64 answers.
035
The other always fails.
036
Figure 1 shows such a benchmark. The example
037
relies on a familiar property of selecting the highest-
038
scoring answer. A few mistakes near the top matter
039
much more when more candidates compete. Less
040
obvious is how to decide when a leaderboard rules
041
out mistakes like these.
042
1 16 32 48 64
Candidates per question (K)
0
25
50
75
100
Accuracy
(%)
Printed
50.00%
Judge A
Judge B
Figure 1: Four questions suffice. The two strict rankings
on each question receive identical credit under every
perfect matching of passes to failures. All first sixteen
subset means round to 50.00%. At 64, the choice be-
tween judges costs 100 percentage points. Appendix A
gives all four questions in 128 bits plus a rotation rule.
This matters even for careful evaluations. Bench- 043
marks for reward models measure how often the 044
judge prefers a passing answer in a pair, how well 045
it selects from a larger pool, or both (Frick et al., 046
2025; Malik et al., 2026; Liu et al., 2025). Papers 047
often compare a few pool sizes (Hosseini et al., 048
2024; Wang et al., 2026). A reader using another 049
size must decide whether the published winner will 050
serve. On one set of MATH problems, two evalu- 051
ation rules using exactly the same scored answers 052
differ by 3.22 percentage points in the resulting 053
held-out accuracy. On another, the difference is 054
only 0.27 points. 055
We study the information available to that reader. 056
The target is the expected grade of the highest- 057
scoring candidate in a uniformly sampled subset of 058
a fixed pool. Scores need only order the candidates. 059
Grades may come from a task-specific checker or 060
a separate measure of quality. Results apply to the 061
same pools and question weights. 062
We start with a deceptively rich disclosure, the 063
score of each judge under every assignment of op- 064
ponents at fixed exposure. We show exactly what it 065
reveals about the order of the grades. The obstruc- 066
tion persists for real benchmark totals even when 067
1
the hypothetical changes to the underlying scores
068
are sparse.
069
Next we turn the question around. Which
070
columns would let a reader safely choose? We
071
give a sharp lower bound for the number required,
072
a constructive recommendation and a certificate a
073
reader can check for a table already in print. When
074
the full scores exist, computing and sharing the
075
complete curve is straightforward. Our designs
076
concern what goes into a short table and what can
077
be inferred when only that table survives.
078
Finally we measure when the distinction matters
079
empirically. Actual reversals are much rarer than
080
our constructions might suggest. We test predic-
081
tions before revealing omitted budgets, quantify
082
prompt uncertainty and isolate the choice of sum-
083
mary from the cost of collecting scores.
084
2 What all pair scores reveal
085
A question has T candidate slots. Each has a grade
086
in [0, 1] and a scalar score from each judge. Draw
087
a uniform K-subset without replacement. Choose
088
its highest-scoring slot. We average over a uniform
089
tie priority independent of grades. Duplicate texts
090
retain their slots. A fixed total priority works as
091
well if used consistently.
092
The known forward calculation. For a single
093
judge let xi be the mean grade at descending rank i,
094
averaging within tie blocks and then over questions.
095
Its expected grade is
096
FK = wKx, wKi =
(︁T−i
K−1
)︁
(︁T
K
)︁ . (1)
097
When rank i wins, all other selected slots come
098
from below it (Hosseini et al., 2024; Gui et al.,
099
2026; Wang et al., 2026). Thus FT = x1 and F1
100
is the judge-independent mean grade over slots. In
101
reverse rank order W = (wKi) is triangular with
102
nonzero diagonal. Knowing the complete curve
103
and knowing x are equivalent.
104
The inverse problem. Specialize to binary
105
grades and strict scores. Fix R ≥ 2 equally
106
weighted questions each with P passes and N =
107
T − P failures, both positive. A file pairs slots
108
of opposite grades. On each question every pass
109
appears L/P times and every failure L/N times
110
for a common multiple L. All assignments of these
111
copies are allowed, independently across questions.
112
This includes all perfect matchings at P = N = L.
113
Give a reader the sum of wins for each indexed 114
file, with all slot identities and grades. The pairing 115
is known for each total. Individual wins and per- 116
question contributions are hidden. This idealized 117
disclosure is much richer than a single equally ex- 118
posed file. It need not contain the scores from a 119
test that gives different slots unequal exposure. 120
Write y for one question’s grade sequence in 121
descending order and [y] for that sequence up to 122
rotation. Let C(y) count wins on its complete P by 123
N grid. The scores are free to vary across judges 124
and questions, subject to agreeing with the disclo- 125
sure. 126
Theorem 1 (identification). The average of a 127
common function f(y) is determined for every pos- 128
sible disclosure if and only if 129
f(y) = aC(y) + b([y]) 130
for a constant a and some function b. In particular 131
the only rank weights giving determined averages 132
are affine in rank. Among FK this leaves precisely 133
F1 and F2. 134
Proof. First, the reader knows the sum of grid 135
counts by averaging all file totals. To recover the 136
circle [y], let Aij be the win of pass i against failure 137
j and qi =
∑︁
j Aij. Swap two opponents on one 138
question. Each rectangle can be tested since after 139
reserving those two pairs the remaining copies can 140
be paired arbitrarily. Summing such differences 141
over ℓ reveals 142
∑︂
ℓ
(Aij − Aiℓ − Ahj + Ahℓ) 143
= N(Aij − Ahj) − (qi − qh). 144
Thus qi − qh is known modulo N. Exactly N − qi 145
failures precede pass i. The residues place every 146
pass into the gaps between consecutive failures 147
around a circle, up to the origin. With a singleton 148
grade class there is only one circle. 149
Conversely, moving the top slot to the bottom 150
changes every file by −L/P for a pass and L/N 151
for a failure. Both are L/(PN) times the change 152
in C. Rotating the labeled order therefore realizes 153
any collection of cuts preserving the pooled grid 154
count. This specializes the relation between cy- 155
cle imbalances and source-to-sink moves (Pretzel, 156
1986; Develin et al., 2016). 157
This proves sufficiency. For necessity, rotate a 158
leading pass to the bottom on one question. On 159
another undo such a rotation of any other word 160
2
beginning with a pass. File changes cancel. The
161
increment in f must then be the same d1 for every
162
step moving a pass. Likewise obtain d0 for failures.
163
Around the circle Pd1+Nd0 = 0, so f−(d0/P)C
164
is invariant.
165
For linear weights move a member of a grade
166
with at least two slots. The tail contains both grades.
167
Swapping a pass and a failure in any two tail posi-
168
tions leaves the increment unchanged, forcing all
169
successive weight differences to agree. Conversely
170
C =
∑︁
i(T − i)yi −
(︁P
2
)︁
. The two-slot case is
171
immediate. Equation 1 completes the proof. □
172
What generalizes. With heterogeneous counts,
173
disclose totals separately by count stratum. On
174
each mixed question best-of-two adds
(︁P
2
)︁
within-
175
pass wins to C and divides by
(︁T
2
)︁
. Hence
176
the weight of mixed-pair accuracy C/(PN) is
177
PN/
(︁T
2
)︁
. Averaging this accuracy equally over
178
mixed questions, as in a mean within-question
179
AUC, can select another judge. The formula sur-
180
vives half credit for ties. The circle characterization
181
needs strict orders or a common fixed priority (Ap-
182
pendix A).
183
2.1 What this permits on real answers
184
On College Math (Tang et al., 2024; Liu et al.,
185
2025), fix 1,043 questions, 64 responses per ques-
186
tion and four judges. Keep every indexed pair total
187
by pass count and source, and even the observed
188
F1, . . . , F16 of each judge rounded to two decimals
189
in percent. Can the judges be ordered by F64?
190
Every one of the 24 orders is compatible. For
191
each judge we find an alternative score array in
192
each of four disjoint accuracy intervals. Assign
193
the intervals bijectively in the desired order. The
194
closest adjacent accuracies are separated by at least
195
0.295 points. Each alternative changes at most 120
196
of 66,752 scalar scores per judge, at most one per
197
question, preserving all ties. This is sparse in scores
198
but can touch 11.5% of questions. Without requir-
199
ing the sixteen printed values, 102 edits suffice for
200
1.90-point separation.
201
The search cuts only between distinct scores and
202
moves the shorter side to the other end. Moving
203
a prefix with i passes and j failures changes ev-
204
ery file’s mean on this question by j/N − i/P.
205
This holds with ties intact. A mixed-integer search
206
enforces zero aggregate change per stratum and
207
membership in every displayed rounding bin. We
208
independently check the resulting orders by exact
209
counts (Appendix G). Changes may be large in
210
score units. These are compatible arrays, with no 211
probability attached and no requirement that chang- 212
ing a checkpoint’s parameters realize them. 213
3 How to choose the reported budgets 214
Consider a publisher with all scores. It can release 215
x, or equivalently all T means. If only a few num- 216
bers per judge will appear in print, which ones best 217
protect a reader using an unknown budget? This 218
concerns columns in a table. Obtaining all scores 219
and grades can be expensive. 220
3.1 Accuracy and decisions 221
Assume F1 is given exactly. We ask for m ad- 222
ditional budgets S ⊆ {2, . . . , T}. At each, the 223
report ˆ︁
Fs is within e of its true value. For percent- 224
ages rounded to two decimals, e = 1/20000. We 225
want the smallest worst-case absolute error at every 226
budget and allow arbitrary mixtures of questions. 227
Bounds are in probability units unless marked as 228
percentage points (pp). 229
Theorem 2 (recovery and choice). Let D = S ∪ 230
{1} and v(c) = wk −
∑︁
s∈D csws. The minimax 231
error for the whole curve is maxk Bk, where 232
Bk = min
c
{︄
1
2∥v(c)∥1 + e
∑︂
s∈S
|cs|
}︄
(2) 233
= max
z
wkz subject to 234
∥z∥∞ ≤ 1
2, w1z = 0, |wsz| ≤ e (s ∈ S). 235
For J ≥ 2 judges with independent permissible 236
scores on common balanced pools of even width, 237
the minimax loss relative to choosing the best judge 238
at k is 2Bk for a deterministic reader and 2(1 − 239
1/J)Bk in expectation for a randomized one. 240
Proof. The scalar duality is a specialization of 241
optimal recovery with noisy information (Ette- 242
had and Foucart, 2021). Estimate Fk by 1/2 + 243
∑︁
s∈D cs( ˆ︁
Fs − 1/2). Applying the residual to 244
x − 1/2 and bounding the report errors gives (2). 245
Linear program (LP) duality yields the maximum. 246
The profiles 1
21 ± z have indistinguishable reports 247
centered at 1/2. For literal rounding, shrink z 248
slightly toward zero to avoid boundaries. Hence 249
the error is a supremum under either convention. 250
Any rational profile is realizable by a finite mix- 251
ture of binary lists. For these two profiles and even 252
T, each question can have exactly T/2 passes. Ver- 253
tices of the box with this sum are binary since two 254
fractional coordinates can be perturbed in opposite 255
3
T m Error (pp) Worst K
32 5 1.581763 32
32 9 0.053711 4
32 10 0.022237 7
64 10 0.050428 9
64 11 0.030805 5
Table 1: Exact minimax designs for rounded accuracies
given F1. Worst absolute errors are rounded up. Each
displayed size has a unique best fixed grid.
directions and one is impossible. Clear denomina-
256
tors and rank the same labeled slots strictly. The
257
lower example can require many questions.
258
Choosing the largest estimate loses at most 2Bk.
259
Place the high profile on the judge selected least
260
often, the low profile on all others. This gives
261
both lower bounds. A matching randomization
262
assigns probability proportional to the excess of
263
each estimate over a threshold chosen so that the
264
excesses sum to 2Bk (Appendix B). □
265
The all-half transcript also proves that determin-
266
istic adaptive requests cannot reduce worst-case
267
curve error. Follow that transcript, then apply the
268
lower bound to the resulting grid. This excludes
269
a publisher who sees the values first and uses the
270
locations themselves to encode extra information.
271
If all pair files are also available. The error can
272
improve, but in the worst case by at most a factor
273
two beyond free exact F1, F2 for any fixed grid on
274
balanced binary pools. The sharp formula replaces
275
the residual norm by a maximum over rotations
276
(Appendix B). For example, even with every in-
277
dexed file and rounded powers of two up to 64,
278
worst-case error at K = 50 exceeds 3.85 pp. The
279
following table-only results require no pair reports.
280
3.2 The optimal table
281
Theorem 3 (column count). To guarantee ab-
282
solute error at most 0.05 pp for every K requires
283
exactly eleven rounded values at T = 64 and ten
284
at T = 32. For 64 the unique best eleven locations
285
are
286
2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63.
287
For 32 the best five are 2, 5, 10, 20, 30.
288
Table 1 gives the certified errors. A reader taking
289
the best estimate on the eleven-column grid loses
290
at most 0.062 pp at any desired budget. The grid
291
omits 64 itself. Its last report nearly isolates rank
292
one, and adjacent observations help remove the
293
contribution of rank two.
294
How to prove optimal placement. There are 295
over 127 billion ten-column choices at 64. We can 296
reject entire ranges at once. In reverse rank order 297
W has nonnegative minors (Gessel and Viennot, 298
1985). This gives an ordering result for exact obser- 299
vations. Moving a reported budget toward a target 300
without crossing any other report can only decrease 301
or preserve the target’s worst error. A proof us- 302
ing the signs of interpolation coefficients and LP 303
witnesses is in Appendix C. 304
The result can fail with rounding. Instead con- 305
sider a range of ordered grids with a common 306
omitted k in a gap. Move each observation as 307
close as possible to k within the range. An exact- 308
observation lower bound b at this closest grid works 309
throughout the range. To restore rounding, pick a 310
perturbation h with zero mean, ∥h∥∞ ≤ 1/2 and 311
|wsh| ≤ e for every possible report in the range. 312
Then 313
Bk ≥ (1 − 2∥h∥∞)b + |wkh|. 314
Indeed, scale the noiseless witness for each grid 315
and add ±h with matching sign. The result satisfies 316
all constraints of Theorem 2. 317
Splitting unresolved ranges recursively gives a 318
proof with 497 leaves for ten columns and 1,582 for 319
eleven. Rational predictors bound the error above 320
at every k. All leaves match or exceed this bound 321
somewhere, with equality confined to the proposed 322
grid. Two separate programs check the certificates 323
by exact arithmetic. 324
3.3 How to read an existing table 325
Given the actual reported numbers, compute the 326
minimum and maximum of wkx over [0, 1]T sub- 327
ject to all supplied intervals, separately for each 328
judge. Include F1 only if known. Denote these end- 329
points by Lj, Uj. A deterministic reader chooses a 330
judge j minimizing 331
ρj = max{0, max
i̸=j
Ui − Lj}. 332
A tolerance on this bound gives a rule for abstain- 333
ing. Separate boxes can be conservative when 334
judges share additional restrictions. For each end- 335
point our tool returns a feasible profile and a ratio- 336
nal dual bound of equal value. The verifier needs 337
no optimizer. Incompatible inputs suppress deci- 338
sions. 339
If entries come from sampled subsets, rounding 340
alone is insufficient. Use simultaneous intervals for 341
the exact subset means. On any event on which all 342
4
the supplied intervals cover, all resulting guarantees
343
hold together. We compare uncertainty sources in
344
§5.1.
345
4 What readers can certify
346
4.1 Tables already in print
347
We use the printed values alone in two recent
348
preprints. Both give exact finite-pool expectations.
349
We allow one unit of the last place in either direc-
350
tion and assume a common protocol across bud-
351
gets.
352
Choosing a rubric. Abdaljalil et al. (2026, Ta-
353
ble 8) compare Lenient, Moderate and Strict rubrics
354
for selecting high-quality responses on 20 prompts.
355
Each has 256 candidates. We use the columns la-
356
beled Predicted, which integrate subset draws and
357
score ties for each prompt. We allow 0.01 point of
358
error on the 0–100 quality scale and supply no F1.
359
The table reports eight powers of two. Moderate
360
wins at two, Strict from four onward at the reported
361
sizes. What about the other 247 sizes?
362
Strict wins at every size from six through 256.
363
This follows for any rank profiles in the stated box
364
reproducing the printed values. The tightest early
365
separation is at six. Strict scores at least 29.8149
366
and Moderate at most 29.7977. The box calculation
367
certifies 245 of 247 omitted winners, leaving only
368
three and five candidates unresolved.
369
One additional decision. A second table in the
370
same paper gives the median frequency of the high-
371
est Moderate score. At least half the prompts
372
tie 125 or more candidates at the top. Moreover
373
each rubric uses only five score levels, so within a
374
prompt the expected grade by rank has at most five
375
constant blocks. We optimize a weighted sum of
376
the missing and printed means over all such profiles
377
by dynamic programming (Appendix D). This cer-
378
tifies a Strict lead of at least 0.0258 quality points
379
at five, settling 246 of 247 missing choices.
380
At three, explicit panels of the original dimen-
381
sions give opposite winners even with common
382
grades, the same tie sizes and the reported fre-
383
quency statistics. They agree to the stated precision
384
on all 24 printed expected qualities. No rule seeing
385
only these summaries can always choose correctly.
386
We infer winners conditional on the cached pools.
387
The paper also reports random replays, which can
388
disagree even at a displayed budget.
389
Changing a prompt. Wang et al. (2026, Table 7)
390
give 15 differences in selection accuracy caused by
391
Panel First Powers Even Design Ten
M1 7 20 25 28 31
M7 7 20 25 29 31
L-G 10 31 28 31 31
L-M 8 23 26 30 31
Table 2: Budgets with a certified choice within 0.1 pp
of best, out of 31. The first four rules use five rounded
columns each, the last uses ten. All receive the exact
pass rate. L-G and L-M are the smaller Llama panels.
changing the wording presented to the judge. The 392
candidate pools are fixed at 64, and K = 4, 16, 64 393
are reported. Optimize over a rank-wise difference 394
in [−1, 1] with F1 difference zero. This time the 395
table certifies only 22 of 900 missing signs. For 396
Sky-Qwen3 on Algorithm, the loss at 16 is 4.22 397
pp. Losses at 15 and 17 must exceed 0.96 and 1.16 398
pp, respectively. At 32 the outer interval spans 399
both signs. The difference between these audits 400
reflects the actual gaps, the locations and how much 401
structure each table supplies. 402
4.2 A masked test on four panels 403
Do the designs that protect against the worst case 404
help on real scores? We specified the primary 405
comparisons before examining joined outcomes 406
from three additional generation settings in a public 407
archive of verifier scores (Borobia et al., 2026b,a,c). 408
This is prospective analysis of existing data. We 409
knew earlier source results and the literature. We 410
first revealed only exact F1 and rounded powers 411
of two, locked decisions for every budget, then 412
opened all other results. 413
Two new question sets. We use two disjoint sam- 414
ples from MATH (Hendrycks et al., 2021), after 415
screening for overlap with the earlier panels. The 416
first has 1,000 questions, Qwen2.5-1.5B-Instruct 417
responses and four judges. The second has 733 418
questions, Qwen2.5-Math-7B responses and two 419
judges. We call them M1 and M7 after generator 420
scale. The two judge fields share Qwen’s 7B pro- 421
cess reward model (PRM) and a Skywork 8B judge. 422
Pool composition and decoding also change. Each 423
question has 32 slots. Secondary checks use Llama- 424
3.2-3B on smaller subsets of earlier GSM8K and 425
MATH questions, with two judges (§F). 426
Outcome. Count budgets K = 2, . . . , 32 at 427
which a reader can certify loss at most 0.1 pp. Each 428
receives five columns. Compare the first five, pow- 429
ers of two, a near-uniform grid (2, 10, 17, 24, 32) 430
5
2 5 10 15 20 25 30
Candidates (K)
0
1
2
3
Loss
bound
(pp) Powers of two
Design
Figure 2: Worst compatible loss bounds on M1. Each
curve shows the upper bound on regret after choosing a
judge from five rounded means and F1. Filled marks at
the bottom indicate reported budgets. The true loss of
both recommendations is zero throughout.
and our grid (2, 5, 10, 20, 30), originally found by
431
local search. We proved optimality for worst-case
432
curve recovery only after this test. Decision cover-
433
age was never guaranteed to improve.
434
The prespecified comparison with powers of two
435
succeeds on both new sets (Table 2), including
436
on each half separately. The denominator includes
437
measured budgets and is the complete set of choices
438
from two to 32. Ten columns certify all choices.
439
Yet simple linear interpolation in either K or log K
440
already selects a true winner at every budget on
441
these four panels. We found no hidden one-point
442
loss by a common leader of the reported powers of
443
two. The gain here is assurance.
444
Figure 2 illustrates the trade-off. At 25 answers
445
on M1 the powers leave open a loss of up to 3.25
446
points in the relaxed profile model. The designed
447
grid certifies an optimal choice. At three answers
448
the powers give the smaller bound. If the user
449
knows this is the budget of interest, printing its ac-
450
curacy directly is preferable. For a new population,
451
tighter arithmetic bounds may matter much less
452
than the width of a prompt interval.
453
5 When the decision changes
454
A different question arises when choosing by a pair-
455
wise score. We distinguish changes in the selected
456
judge from the resulting change in expected grade.
457
How often do curves cross? We examined 16
458
fixed panels from PPE, AceMath, RewardBench 2
459
and the verifier archive (Appendix F). Among 589
460
within-panel judge pairs, 525 maintain a weak or-
461
der for all K ≥ 2. Only two of the 64 crossing
462
pairs reach a one-point margin in both directions.
463
No reversal clears an approximate 95% prompt-
464
bootstrap band simultaneous over all pairs and bud-
465
gets within its panel. Judges recur, and the panels 466
are a convenience sample. 467
Even small early differences can matter for the 468
final choice. On PPE IFEval (Frick et al., 2025; 469
Zhou et al., 2023), the leader among 13 judges 470
changes from Nemotron at two to Skywork at three 471
and InternLM at eight. Nemotron trails by 4.71 pp 472
at 32 (Figure 3A). Keeping 510 complete question– 473
generator rows excludes two with scoring errors. 474
Restoring the archive’s fill gives 4.49 pp. Adding 475
three competitors eliminates this loss. On a sep- 476
arate four-task prediction test, the leader at two 477
stays ahead or tied throughout on three tasks. Our 478
stability prediction fails on GaoKao, where it falls 479
behind at eight and loses up to 1.52 pp. 480
A change we could anticipate. From earlier 481
MATH data we predicted growth in PRM’s advan- 482
tage over Skywork from two to 32. It grows by 483
5.37 pp on M1 and 3.10 pp on M7, with paired 484
98.75% prompt bootstrap intervals [2.78, 8.15] and 485
[0.73, 5.49]. We also predicted that PRM would 486
lead at every budget from two on all four new pan- 487
els. It did, though the M1 margin at two was only 488
0.09 pp. 489
On M1 the mean AUC of the 739 questions con- 490
taining both grades favors Skywork by 1.02 pp. 491
Accounting for the frequency of mixed pairs re- 492
verses the sign at K = 2. The PRM advantage 493
reaches 5.46 pp at 32. Exploratory paired 95% in- 494
tervals for PRM minus Skywork are [−2.49, 0.49] 495
on AUC and [3.22, 7.68] at 32. We cannot estab- 496
lish a population AUC advantage. A prespecified 497
prediction about AUC on questions with at least 498
seven slots of each grade also failed. 499
Same scores, different decision. After seeing 500
this contrast, we compared selection rules using 501
both directions of a fixed split into halves. For each 502
virtual laboratory we shuffle selection questions 503
and score all distinct answers of mixed rows up to 504
a hard call cap. The rules see identical completed 505
rows. One averages AUC, one averages F32. We 506
evaluate the selected judge by F32 on the opposite 507
half, averaging directions equally. 508
At a cap of 1,536 reads times the number of 509
judges, changing the summary gains 3.22 pp on M1 510
and 0.27 pp on M7. The intervals in Figure 3C de- 511
scribe sensitivity to resampling the observed ques- 512
tions. They do not adjust for selecting this exam- 513
ple. F8 is already competitive. Spending the same 514
budget across more questions can help pair evalua- 515
tion, and our earlier prospectively specified scoring 516
6
2 4 8 16 32
Candidates (K)
56
59
62
65
Accuracy
(%)
Nemotron
Skywork
InternLM
A IFEval leaders
AUC 2 4 8 16 32
Metric or K on M1
−1
1
3
5
Gap
(pp)
Best-of-K
B PRM − Skywork
384 1,536 6,144
Call cap per judge
0
2
4
6
Gain
over
AUC
(pp)
C Selecting by full slate
M1
M7
Figure 3: Measured choices. A Three judges lead at different budgets on PPE IFEval. B On M1, averaging pair
credit equally over mixed questions favors Skywork. Uniform subset accuracy favors PRM. C Both panels in the
matched-score experiment use an identical sample of scores for each decision rule within a trial. Points show the
gain in held-out best-of-32 accuracy from choosing by F32 instead of AUC. Bars show exploratory paired bootstrap
intervals.
trial showed no advantage for direct selection (Ap-
517
pendix H).
518
5.1 Shape assumptions and prompt noise
519
Perhaps a competent judge orders candidates so
520
that the mean grade falls with rank. This could sub-
521
stantially tighten bounds. Of the 120 judge–panel
522
profiles, only 16 satisfy the restriction exactly. The
523
first two means of 116 nevertheless admit a mono-
524
tone profile even with the pass-count histogram
525
fixed. Within this relaxed population class we de-
526
rive sharp simultaneous bounds (Appendix E). The
527
median half-range at full budget is still 16.2 pp. On
528
the 16 monotone examples it is 9.25 pp.
529
For comparison, the unrestricted median worst
530
half-range on actual rounded powers is 3.94 pp. In
531
only eight cases is this larger than the approximate
532
simultaneous prompt band for that field. Uncer-
533
tainty over new questions can easily dominate the
534
residual information loss of a short release. Report-
535
ing the whole curve will still leave this uncertainty.
536
6 Related work
537
Evaluating reward models. Prior work ques-
538
tions the use of pairwise accuracy for selecting
539
reward models (Wen et al., 2025; Zhou et al., 2025).
540
Dorner et al. (2026) characterize fresh-draw selec-
541
tion using a full ROC curve and show that arbitrar-
542
ily close early performance can coexist with oppo-
543
site limiting outcomes. Tail calibration can warn
544
of finite-budget failure (Gui et al., 2026). Wang
545
et al. (2026) study prompt changes under the same
546
finite-pool semantics. We take the forward formula
547
as given and ask the inverse question at fixed finite
548
budgets, including the information retained by all
549
indexed pair totals. 550
Reconstructing missing metrics. Sampled rec- 551
ommendation metrics can change an ordering 552
(Krichene and Rendle, 2020). Related limits for 553
pass@k use polynomial approximation and bino- 554
mial mixtures (Dewasurendra, 2026; Singh and 555
Singh, 2026), and discovery extrapolation uses LPs 556
(Gravel and National Heart, Lung, and Blood In- 557
stitute (NHLBI) GO Exome Sequencing Project, 558
2014). Our feasible variables are bounded grades 559
at each rank. We build on optimal recovery (Et- 560
tehad and Foucart, 2021) and positive minors in 561
discrete moment problems (Prékopa, 1990; Subasi 562
et al., 2009). The new design step is an exact search 563
over sets of noisy rank measurements using order 564
properties of their noiseless counterparts. 565
7 Conclusion 566
For a known deployment budget, compute the ex- 567
pected grade at that budget. For reuse across bud- 568
gets, release the mean grade at each rank or the 569
complete curve, including the pass rate, tie policy, 570
pool sizes and prompt uncertainty. When readers 571
have only a short table, some choices can be proved 572
safe. The omitted budget, the locations of the re- 573
ported columns and the margins all matter. In one 574
published comparison nearly every missing winner 575
is recoverable. In another nearly every missing sign 576
remains uncertified. 577
Limitations 578
The target is conditional on a fixed benchmark. 579
New generators, model updates, larger future pools 580
and altered prompt distributions require further as- 581
7
sumptions. The same candidate must receive the
582
same score regardless of which other candidates
583
enter a subset. The forward formula excludes ma-
584
jority voting, listwise reranking and arbitrary draws
585
with replacement. A single greedy completion need
586
not have mean grade F1.
587
Our theoretical optima count columns, fix their
588
display precision and assume exact knowledge of
589
the pass rate. They allow arbitrarily many ques-
590
tions, independent model rankings and unrestricted
591
grade patterns. Compact coding schemes, shar-
592
ing individual comparisons and side information
593
about the judges define other experiments. Round-
594
ing after an exact expectation differs materially
595
from rounding an estimate based on a few simu-
596
lated draws. Publisher-side guarantees do not fix
597
annotation errors or generalization. Computing x
598
directly is cheap after scoring and is our preferred
599
machine-readable release.
600
The empirical comparisons reuse public bench-
601
mark outputs, with some related model and gener-
602
ator families. Error handling, grading, ties, trun-
603
cation and duplicate strings can affect small gaps.
604
Bootstrap intervals are approximate, particularly
605
for discontinuous winner selection. The masked-
606
release exercise uses a small number of fields. The
607
most favorable decision contrast is exploratory. We
608
do not infer the prevalence of such gains, or claim
609
benchmark designers manipulated opponents.
610
Ethical considerations
611
The constructions allow an informed evaluator to
612
change ranks while preserving stated constraints.
613
We use aggregate checks and synthetic examples
614
to expose this risk. The intended safeguards in-
615
clude fixing assignment and sampling policies be-
616
fore scoring, releasing uncertainty and recording all
617
ranks needed for audit. Our public materials avoid
618
prompt text, per-item scores and links to private
619
data.
620
References
621
Samir Abdaljalil, Erchin Serpedin, and Hasan Kur-
622
ban. 2026. Best-of-N selection with discrete
623
judges: Exact analysis and rubric design. Preprint,
624
arXiv:2612.10757. Preprint, version 1. Appendix J.6,
625
Tables 7 and 8.
626
Allen Institute for AI. 2025a. reward-bench-2-results.
627
Hugging Face dataset, revision b19c703.
628
Allen Institute for AI. 2025b. RewardBench 2 Evalua-
629
tion Dataset. Hugging Face dataset, revision 7ff0885.
630
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten 631
Bosma, Henryk Michalewski, David Dohan, Ellen 632
Jiang, Carrie Cai, Michael Terry, Quoc Le, and 633
Charles Sutton. 2021. Program Synthesis with Large 634
Language Models. arXiv:2108.07732. 635
Hector Borobia, Elies Seguí-Mas, and Guillermina 636
Tormo-Carbó. 2026a. Quantized reward-model veri- 637
fiers in Best-of-N: candidate pools and verifier scores. 638
Hugging Face dataset, revision eaa2378. 639
Hector Borobia, Elies Seguí-Mas, and Guillermina 640
Tormo-Carbó. 2026b. Quantized reward-model ver- 641
ifiers in Best-of-N mathematical answer selection: 642
accuracy, memory and value retention. Manuscript 643
submitted to Neurocomputing. 644
Hector Borobia, Elies Seguí-Mas, and Guillermina 645
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code, 646
analysis plans and analysis scripts. GitHub reposi- 647
tory, tag v1.0-submission. 648
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, 649
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias 650
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro 651
Nakano, Christopher Hesse, and John Schulman. 652
2021. Training Verifiers to Solve Math Word Prob- 653
lems. arXiv:2110.14168. 654
Mike Develin, Matthew Macauley, and Victor Reiner. 655
2016. Toric partial orders. Transactions of the Amer- 656
ican Mathematical Society, 368(4):2263–2287. 657
Pahan Dewasurendra. 2026. Extrapolation Is an As- 658
sumption: Sharp Limits for Pass@k Forecasting. 659
Preprint, July 24. 660
Florian E. Dorner, Yatong Chen, André F. Cruz, and 661
Fanny Yang. 2026. ROC-n-reroll: How verifier im- 662
perfection affects test-time scaling. In International 663
Conference on Learning Representations. 664
Mahmood Ettehad and Simon Foucart. 2021. Instances 665
of Computational Optimal Recovery: Dealing with 666
Observation Errors. SIAM/ASA Journal on Uncer- 667
tainty Quantification, 9(4):1438–1456. 668
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, 669
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua 670
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How 671
to Evaluate Reward Models for RLHF. In Interna- 672
tional Conference on Learning Representations. 673
Ira Gessel and Gérard Viennot. 1985. Binomial deter- 674
minants, paths, and hook length formulae. Advances 675
in Mathematics, 58(3):300–321. 676
Simon Gravel and National Heart, Lung, and Blood 677
Institute (NHLBI) GO Exome Sequencing Project. 678
2014. Predicting Discovery Rates of Genomic Fea- 679
tures. Genetics, 197(2):601–610. 680
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and 681
Maolin Wang. 2026. Whether or Where? Tail Cal- 682
ibration Signals Finite-Budget Reward Hacking in 683
Best-of-N Selection. arXiv:2610.34375. 684
8
Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu,
685
Zhen Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie
686
Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan
687
Liu, and Maosong Sun. 2024. OlympiadBench: A
688
Challenging Benchmark for Promoting AGI with
689
Olympiad-Level Bilingual Multimodal Scientific
690
Problems. In Proceedings of the 62nd Annual Meet-
691
ing of the Association for Computational Linguistics
692
(Volume 1: Long Papers), pages 3828–3850.
693
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul
694
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja-
695
cob Steinhardt. 2021. Measuring Mathematical Prob-
696
lem Solving With the MATH Dataset. In Proceedings
697
of the Neural Information Processing Systems Track
698
on Datasets and Benchmarks, volume 1.
699
Arian Hosseini, Xingdi Yuan, Nikolay Malkin, Aaron
700
Courville, Alessandro Sordoni, and Rishabh Agar-
701
wal. 2024. V-STaR: Training verifiers for self-
702
taught reasoners. In First Conference on Language
703
Modeling. Also available as arXiv:2402.06457,
704
doi:10.48550/arXiv.2402.06457.
705
Kevin Jamieson and Ameet Talwalkar. 2016. Non-
706
stochastic Best Arm Identification and Hyperparame-
707
ter Optimization. In Proceedings of the 19th Interna-
708
tional Conference on Artificial Intelligence and Statis-
709
tics, volume 51 of Proceedings of Machine Learning
710
Research, pages 240–248.
711
Zohar Karnin, Tomer Koren, and Oren Somekh. 2013.
712
Almost Optimal Exploration in Multi-Armed Bandits.
713
In Proceedings of the 30th International Conference
714
on Machine Learning, volume 28 of Proceedings of
715
Machine Learning Research, pages 1238–1246.
716
Walid Krichene and Steffen Rendle. 2020. On Sampled
717
Metrics for Item Recommendation. In Proceedings
718
of the 26th ACM SIGKDD International Conference
719
on Knowledge Discovery and Data Mining, pages
720
1748–1757.
721
Aitor Lewkowycz, Anders Andreassen, David Dohan,
722
Ethan Dyer, Henryk Michalewski, Vinay Ramasesh,
723
Ambrose Slone, Cem Anil, Imanol Schlag, Theo
724
Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy
725
Gur-Ari, and Vedant Misra. 2022. Solving Quantita-
726
tive Reasoning Problems with Language Models. In
727
Advances in Neural Information Processing Systems,
728
volume 35.
729
Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai
730
Fan. 2024. MARIO: MAth Reasoning with code
731
Interpreter Output – A Reproducible Pipeline. In
732
Findings of the Association for Computational Lin-
733
guistics: ACL 2024, pages 905–924.
734
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji-
735
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang
736
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork-
737
Reward-V2: Scaling Preference Data Curation via
738
Human-AI Synergy. In International Conference on
739
Learning Representations.
740
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and 741
Lingming Zhang. 2023. Is Your Code Generated 742
by ChatGPT Really Correct? Rigorous Evaluation 743
of Large Language Models for Code Generation. In 744
Advances in Neural Information Processing Systems, 745
volume 36. 746
Zihan Liu, Yang Chen, Mohammad Shoeybi, Bryan 747
Catanzaro, and Wei Ping. 2025. AceMath: Advanc- 748
ing Frontier Math Reasoning with Post-Training and 749
Reward Modeling. In Findings of the Association for 750
Computational Linguistics: ACL 2025, pages 3993– 751
4015. 752
LMArena. 2024. ppe-result-data. Hugging Face dataset, 753
revision e12638f. 754
LMArena. 2026. PPE: Scoring implementation. 755
GitHub repository, revision d10a92f. 756
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob 757
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and 758
Nathan Lambert. 2026. RewardBench 2: Advancing 759
Reward Model Evaluation. In International Confer- 760
ence on Learning Representations. 761
Albert W. Marshall, Ingram Olkin, and Barry C. Arnold. 762
2011. Inequalities: Theory of Majorization and Its 763
Applications, second edition. Springer. 764
NVIDIA. 2025. AceMath-RewardBench. Hugging 765
Face dataset, revision 4dcc58e. 766
András Prékopa. 1990. The discrete moment problem 767
and linear programming. Discrete Applied Mathe- 768
matics, 27(3):235–254. 769
Oliver Pretzel. 1986. On reorienting graphs by pushing 770
down maximal vertices. Order, 3(2):135–153. 771
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack- 772
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju- 773
lian Michael, and Samuel R. Bowman. 2024. GPQA: 774
A Graduate-Level Google-Proof Q&A Benchmark. 775
In First Conference on Language Modeling. 776
Pranav Singh and Prashant Singh. 2026. What 777
Fixed-Rollout pass@k Evaluations Can Identify. 778
arXiv:2609.09245. 779
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.2- 780
1B. Hugging Face model card, revision b755d39. 781
Skywork AI. 2025b. Skywork-Reward-V2-Qwen3- 782
1.7B. Hugging Face model card, revision e51ea3e. 783
Ersoy Subasi, Mine Subasi, and András Prékopa. 2009. 784
Discrete moment problems with distributions known 785
to be unimodal. Mathematical Inequalities & Appli- 786
cations, 12(3):587–610. 787
Yuhe Sui and Yingzhi Tang. 2026. Certify the Decision, 788
Not Every Score: Exact Top-k Selection from Few 789
Evaluations. arXiv:2610.14996. 790
9
Zhengyang Tang, Xingxing Zhang, Benyou Wang, and
791
Furu Wei. 2024. MathScale: Scaling Instruction Tun-
792
ing for Mathematical Reasoning. In Proceedings of
793
the 41st International Conference on Machine Learn-
794
ing, volume 235 of Proceedings of Machine Learning
795
Research, pages 47885–47900.
796
Xiaoyang Wang, Tianrui Wang, and Christo-
797
pher C. Yang. 2026. The Harm Audits Can’t
798
See: How Reward-Model Bias Reaches Users.
799
arXiv:2612.02240.
800
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni,
801
Abhranil Chandra, Shiguang Guo, Weiming Ren,
802
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max
803
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang
804
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More
805
Robust and Challenging Multi-Task Language Un-
806
derstanding Benchmark. In Advances in Neural In-
807
formation Processing Systems, volume 37.
808
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu,
809
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and
810
Le Sun. 2025. Rethinking Reward Model Evaluation:
811
Are We Barking up the Wrong Tree? In International
812
Conference on Learning Representations.
813
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng
814
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong,
815
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui,
816
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com-
817
prehensively Benchmarking Reward Models in LLM
818
Alignment. In International Conference on Learning
819
Representations.
820
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha
821
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and
822
Le Hou. 2023. Instruction-Following Evaluation for
823
Large Language Models. arXiv:2311.07911.
824
A Examples and the observation model
825
Reproduce Figure 1. Read the two hexadecimal
826
integers
827
8D707E905E5B845E
828
87607EA05ED7814F
829
as 64-bit strings, most significant bit first. For each
830
string y, write r for its left rotation by eight slots.
831
Make two questions. Judge A’s grade orders are
832
y, 1 − r and judge B’s are r, 1 − y. Every word
833
has 32 passes. On the first question move the first
834
eight labeled slots to the bottom, and on the second
835
move the last eight to the top. Each moved block
836
contains four passes. The change on every perfect
837
matching is zero on each question. Each top grade
838
for A is one and each for B is zero.
839
For an integer check let ai be the sum of A’s four
840
bits at position i and
841
dk =
64
∑︂
i=1
(ai − 2)
(︃
64 − i
k − 1
)︃
.
842
Check 5000|dk| <
(︁64
k
)︁
for k = 1, . . . , 16. A’s 843
accuracy is 1/2 + dk/(4
(︁64
k
)︁
), and B’s is its com- 844
plement. The maximum departure from half on this 845
prefix is 0.004988 pp or less. Only the displayed 846
means are equal at all these budgets. 847
Many good ranks do not remove the ambiguity. 848
Take T = 4d and three questions. For each of the 849
following words replace a bit by d distinct slots of 850
that grade. The first two words are 1100, 1010. The 851
third can be either 1001 or 0110. The difference is 852
a balanced rotation preserving all matching totals. 853
Mean grades in the four blocks are (1, 1
3, 1
3, 1
3) or 854
(2
3, 2
3, 2
3, 0). Both are nonincreasing and have AUC 855
3/4. The full-budget gap is 1/3. 856
Mixed-grade ties. With two passes scored 5 and 857
1 and three failures scored 4, 3 and 2, half of the 858
comparisons are wins for any equal-exposure file. 859
Tying all five scores gives the same half-credit re- 860
port. The expected top grade changes from 1 to 2/5. 861
Tied credits can therefore break the circular-word 862
lemma. For the constructions we need only the for- 863
ward fact that a rotation at a tie boundary shifts each 864
file by the same amount. Moving one complete tied 865
block is equivalent to moving its members with a 866
strict internal priority and restoring their ties. Their 867
internal pair outcomes are unchanged and cancel. 868
A single file can itself be unstable. A different 869
experiment keeps all scores fixed and changes the 870
pairing. We reconstructed the GPQA subtest of 871
PPE (Frick et al., 2025; LMArena, 2024, 2026; 872
Rein et al., 2024). It has 512 question–generator 873
rows with five mixed comparisons each, giving 874
unequal exposure across the 32 slots. Keep pass- 875
ing slots fixed. Permute the failing ones within 876
each side of the display on a row while preserving 877
the histogram of unordered slot-pair multiplicities. 878
Ties favor the right-hand answer under the release 879
rule. This defines a sensitivity analysis of that file, 880
outside the equal-exposure model of Theorem 1. 881
Among 13 scalar judges all 13! rankings are fea- 882
sible. For each potential leader a base file gives it a 883
lead of 139 wins over twelve tied rivals. For each 884
rival eleven distinct row changes add a win to it 885
alone, with these 132 rows disjoint. Allocate from 886
eleven changes down to zero for any requested or- 887
der. The minimum lead is then 128/2560 = 5 pp. 888
This is sharp. The minimum, over ordered pairs, 889
of the sum of the largest possible row differences 890
is 139. Rank that pair first and last. A strict order 891
requires a spread of at least eleven from second 892
10
to last. The provided checker enumerates the row
893
choices and verifies the switches and bound.
894
This construction needs score-dependent
895
choices. Under independent uniform draws over
896
legal assignments per row, convolution of integer
897
gap distributions and a union bound over rivals
898
give probability at most 1.514 × 10−6 of any strict
899
overtake of the released leader. This motivates
900
separating existence from typical decision loss.
901
Neither this rematching nor the hypothetical
902
equal-exposure disclosure is PPE’s direct selection
903
evaluation.
904
B Recovering a curve and selecting a
905
judge
906
Randomization in Theorem 2. Write B = Bk
907
and let cj estimate judge j within B. If B = 0
908
choose a maximizer. Otherwise choose τ so that
909
∑︁
j(cj − τ)+ = 2B, and take pj = (cj −
910
τ)+/(2B). Against any true best judge i the ex-
911
pected loss is at most
912
ci −
∑︁
j pjcj + 2B(1 − pi)
913
≤ τ −
∑︁
j pjcj + 2B
914
= 2B(1 −
∑︁
j p2
j ) ≤ 2B(1 − 1/J).
915
The error on i enters with weight 1 − pi. This
916
explains the improvement over simply taking the
917
largest center. On a particular table the randomized
918
robust rule minimizes over the simplex the maxi-
919
mum over i of (1 − pi)Ui −
∑︁
j̸=i pjLj. This is
920
sharp when endpoint choices for different judges
921
are jointly feasible, and conservative otherwise.
922
Compatibility with every indexed file. Use a
923
common even T, P = N = T/2, strict rankings
924
and a fixed display grid. Include 1, 2 as free exact
925
reports. The first follows from class counts, the
926
second from the complete indexed table. Give the
927
remaining locations tolerance es and set e1 = e2 =
928
0. Let Rc be rotation by c and define
929
D = conv{(I − Rc)y},
930
over all 0 ≤ c < T and balanced binary words. For
931
difference vector d the exact minimax error is
932
Bfile
k = 1
2 max
d∈D
wkd subject to
933
|wsd| ≤ 2es (s ∈ D). (3)
934
Indeed two admissible arrays have difference in D
935
by Theorem 1’s proof. Maximize this difference
936
and divide by two for the midpoint bound.
937
For attainability, realize any rational mixture us- 938
ing the two orders y, Rcy on the same slots. Add a 939
twin with orders 1 − Rcy, 1 − y, a reverse rotation. 940
This centers the profiles at 1
21 ± d/2. Changes 941
on any row are constant across assignments. The 942
constraint w2d = 0 makes these changes cancel 943
in the aggregate since every question has the same 944
counts. Both arrays now admit the same all-half nu- 945
merical table. Rational shrinkage deals with literal 946
rounding. This also supplies a common two-valued 947
transcript for the decision lower bound. 948
To evaluate the LP, put mixture mass λc on ro- 949
tation c. Write d =
∑︁
c(I − Rc)ac, 0 ≤ aci ≤ λc, 950
∑︁
i aci = Pλc,
∑︁
c λc = 1. Sufficiency follows 951
by the fixed-sum vertex argument. In the dual of 952
(3) replace the norm in (2) by the support function 953
hD(v), the largest sum of P entries of v − R⊤
c v 954
maximized over c. The resulting predictor uses 955
the midpoint of the range of the residual on each 956
observed circle, averaged over questions, plus the 957
linear combination of reports. The maximum range 958
over circles equals hD(v). 959
For the same exact F1, F2 and other tolerances, 960
1
2Bk ≤ Bfile
k ≤ Bk. Indeed any table-only witness 961
z gives a mixture of balanced words with mean 962
1/2 + z. Use these words and their uniform ro- 963
tations, whose mean is 1/2. This gives d = z in 964
(3). At T = 64, k = 50, with powers of two and 965
free exact F1, F2, the primal and dual certificates 966
put 100Bfile
k strictly between 3.85904 and 3.85905. 967
The comparison is for worst-case transcripts. An 968
actual file need not be ambiguous. 969
C Verifying the optimal designs 970
We give the proof underlying the small certificates 971
for Theorem 3. In this section columns run in 972
reverse rank order j = 0, . . . , T −1. After positive 973
row scaling, W becomes the upper Pascal matrix 974
Pij =
(︁j
i
)︁
with zero-based row index i. It is totally 975
nonnegative (Gessel and Viennot, 1985). Indeed 976
P = exp U for the upper shift with Ui,i+1 = i + 977
1. Every minor of I + U/n is nonnegative since 978
only the ordered matching can contribute. Apply 979
Cauchy–Binet to (I + U/n)n and pass to the limit. 980
A common signed extremizer. Fix reported 981
rows D, including 1. For any row v, minimize 982
the norm of v −
∑︁
s∈D csws in ℓ1. There is a min- 983
imizing choice interpolating v on |D| columns J 984
with positive determinant. The set of minimizers 985
is a nonempty compact polytope by full rank. At 986
an extreme point, if fewer than |D| independent 987
11
residual coordinates vanish, perturb the coefficients
988
along a nonzero direction preserving those zeros.
989
The objective is locally affine along this line. Both
990
small displacements would remain optimal, a con-
991
tradiction.
992
Write RJ (v) for the residual interpolating on
993
such a basis, a linear function of v. Put σ(u) =
994
(−1)|{s∈D:s>u}|. With u and j appended last,
995
RJ (wu)j =
det W(D,u),(J,j)
det WD,J
.
996
Thus all σ(u)RJ (wu) have the same weak sign in
997
each coordinate, determined by sorting j into J.
998
Choose a minimizing basis J for the sum v =
999
∑︁
u/
∈D σ(u)wu. Denote the noiseless radius at u
1000
by bu. Duality gives
1001
max
∥z∥∞≤1/2, WDz=0
vz = 1
2∥RJ (v)∥1
1002
= 1
2
∑︂
u/
∈D
∥RJ (wu)∥1
1003
≥
∑︂
u/
∈D
bu.
1004
The reverse inequality follows by maximizing sep-
1005
arately. Hence one witness attains every signed
1006
maximum, allowing zero minors.
1007
Moving a report. Replace s in D by s′ strictly
1008
between s and target k without crossing another
1009
reported row. Use the new common witness z′,
1010
negated if necessary to maximize wkz′. Then wsz′
1011
has weak sign given by the parity of the new num-
1012
ber of reports strictly between s and k. In the old
1013
minimizing interpolant of wk, Cramer’s rule shows
1014
cs has weak sign given by the old parity, by replac-
1015
ing row s with row k and sorting. These parities
1016
are opposite. Thus
1017
bk ≥ (wk −
∑︁
d∈D cdwd)z′ = b′
k − cswsz′ ≥ b′
k.
1018
Move the innermost locations first on each
1019
side. The conclusion concerns noiseless re-
1020
ports. With rounding, take T = 15, tar-
1021
get 11 and all other budgets observed except
1022
6. Moving the observation at 5 to 6 in-
1023
creases the radius from 28624961/260988000000
1024
to 34775239/316725500000 at the paper’s toler-
1025
ance.
1026
Certificate format. A node represents ordered
1027
integer locations ai ≤ si ≤ bi with strictly in-
1028
creasing endpoint tuples. Split one coordinate at an
1029
integer, propagating order constraints toward ear- 1030
lier or later coordinates. In a leaf, bi < k < ai+1, 1031
with sentinels 1, T + 1. The closest locations are 1032
b1, . . . , bi, ai+1, . . . , am. Store a noiseless witness 1033
at those locations and optionally a second direction 1034
covering every possible observation in the leaf. The 1035
inequality in §3 gives an exact lower bound. Only 1036
validity of each witness is needed. For the pro- 1037
posed optimum store a rational coefficient vector at 1038
every budget and check (2) by summing absolute 1039
residuals. Partition coverage, the unique binding 1040
leaf and every numerical comparison use integer 1041
or rational arithmetic. A second implementation 1042
counts increasing tuples by dynamic programming 1043
and reconstructs the null vectors by a different elim- 1044
ination procedure. 1045
The optimal remaining locations in Table 1 1046
are (2, 3, 5, 7, 12, 19, 29, 42, 54, 63) at (T, m) = 1047
(64, 10), (2, 3, 5, 7, 10, 16, 21, 28, 32) at (32, 9) 1048
and (2, 3, 4, 6, 9, 13, 18, 24, 29, 32) at (32, 10). 1049
Deleting columns cannot improve the minimax 1050
guarantee. The exact optima at consecutive counts 1051
therefore prove both thresholds. 1052
D Tightening a real table 1053
A five-level judge. The eight Predicted means 1054
for each rubric in Abdaljalil et al. (2026) use fixed 1055
scores, common candidate qualities and uniform 1056
tie priority. The Observed columns use random 1057
replays. We only use the expected values as interval 1058
constraints. Their quality scale runs from 0 to 100. 1059
In this section use original quality points. Within 1060
a prompt the mean-grade profile for one rubric is 1061
constant on at most five consecutive blocks. Its 1062
average over prompts can have many more blocks. 1063
For target K = 5, bound a compet- 1064
ing rubric minus Strict from above. The 1065
lists below give coefficients in millionths on 1066
2, 4, 8, 16, 32, 64, 128, 256, 1 in order. Use the first 1067
list for Lenient or Moderate, and the second for 1068
Strict. 1069
−94728 750185 446976
−176489 91374 −44650
16801 −3846 16495
117390 −783022 −421900
159682 −80547 38702
−14422 3284 −16495
1070
Let the coefficient vectors after scaling be a, b. Use 1071
residuals r = w5 −
∑︁
akwk and s = −w5 − 1072
∑︁
bkwk. The singleton terms cancel exactly. Each 1073
printed cell contributes its coefficient times the 1074
12
printed mean plus 0.01 times the absolute coef-
1075
ficient.
1076
For a residual r let H(r, h) be 100 times the
1077
maximum of r · y over binary words with at most
1078
five runs and first run of length at least h. This
1079
bounds the residual for a prompt whose top tie
1080
block has size at least h. Indeed a profile divided
1081
by 100 is an average of binary words obtained by
1082
thresholding at a common uniform level, which
1083
can only merge blocks. Compute H by scanning
1084
bits, keeping the last bit and number of changes,
1085
forbidding a change on the first h positions.
1086
For Lenient versus Strict, adding H(r, 1) +
1087
H(s, 1) to the cell contributions gives an upper
1088
bound below −1.7654. For Moderate, the reported
1089
median top-score frequency is 0.490. Even allow-
1090
ing 0.001 of display error, at least ten prompts have
1091
a top block of size 125 or larger. Replace H(r, 1)
1092
by (H(r, 1) + H(r, 125))/2. This gives an upper
1093
bound below −0.0258. Thus the protocol and ta-
1094
ble settle the five-candidate decision. Assuming
1095
nearest rounding, using ±0.005 on all eight means
1096
instead would suffice even without the median.
1097
Why three is genuinely different. The supple-
1098
ment gives two explicit synthetic panels using the
1099
same 20 sets of 256 integer qualities. They sat-
1100
isfy all 24 printed expectations within 0.004 points,
1101
the score-five frequency statistics of Table 7 to
1102
displayed precision, and the five reported point
1103
gains. We use the table’s single Strict prompt
1104
without a score of five. We do not impose replay
1105
outcomes or bootstrap intervals. The two panels
1106
have the same score block sizes, the same Lenient
1107
and Moderate assignments and F1 = 6861/256.
1108
At three draws, Lenient scores 27.42316, Moder-
1109
ate 28.57794, and Strict scores either 28.52526 or
1110
28.59156 (rounded). Thus the unresolved winner
1111
can change even with a known singleton mean and
1112
common grades.
1113
For replication, the construction records block
1114
sizes and quality sums, which suffice because the
1115
selection probability of ranks a + 1 through b is
1116
[
(︁256−a
k
)︁
−
(︁256−b
k
)︁
]/
(︁256
k
)︁
.
1117
Each prompt’s common multiset uses 52 grades
1118
of 100, 171 zeros, one 61 and sixteen pairs sum-
1119
ming to 100 apiece. For each rubric assignment,
1120
represent every block other than its largest by the
1121
quotient in hundreds, one pair member equal to the
1122
remainder and enough zeros. There are at most four
1123
such blocks per assignment and four assignments
1124
total, so distinct pairs suffice. Check supply of 1125
hundreds and zeros separately for each assignment. 1126
Assign all remaining items to its largest block. This 1127
verifies simultaneous realization on common slots. 1128
A difference table. For Wang et al. (2026) write 1129
d for one rank profile minus the other. Common 1130
grades imply
∑︁
i di = 0. Optimize with x = (d + 1131
1)/2, F1 = 1/2 and reports (1 + ys)/2 where ys 1132
is a printed difference expressed as a probability. 1133
Transform the tolerance of 0.01 pp by the same 1134
factor of two. This method certifies 22 positive 1135
and zero negative omitted signs. It allows more 1136
profiles than those arising from the actual prompts, 1137
so a failure to certify does not establish a possible 1138
reversal under their full protocol. 1139
E What monotonicity buys 1140
Suppose x1 ≥ · · · ≥ xT and the distribution of 1141
passes P per question is known. Set ci = Pr(P ≥ 1142
i) and let Zi, Ci be prefix sums of x, c starting 1143
at zero. The convex hull of possible profiles be- 1144
fore imposing order is the convex hull of permuta- 1145
tions of c. Indeed its support in direction v is v↓c, 1146
achieved by placing each question’s passes at the 1147
largest coordinates of v. By majorization (Marshall 1148
et al., 2011), feasibility with order is concavity of 1149
Z, Zi ≤ Ci, and equality at T. The exact F2 fixes 1150
the area
∑︁
i<T Zi =
(︁T
2
)︁
F2. 1151
For the simultaneous upper envelope keep the 1152
first h coordinates of c and replace the rest by their 1153
average, h = 0, . . . , T − 1. These profiles have 1154
nondecreasing areas covering the two extremes. 1155
Interpolate two successive profiles to hit the desired 1156
area. For the lower envelope instead keep the last 1157
h coordinates and average the leading block. Both 1158
constructions are mixtures of permutations of c. 1159
Let Z+ be the upper construction mixing h−1, h 1160
retained coordinates. For any competitor Z, the 1161
difference Z+−Z is nonnegative through h−1 and 1162
convex from h through T where it vanishes. Once 1163
negative, it cannot become positive again. It has 1164
zero sum, so all its prefix sums are nonnegative. For 1165
the lower solution, Z−Z− is concave on [0, T −h], 1166
starting at zero, and nonpositive afterward. The 1167
same prefix argument applies. Two summations 1168
by parts pair these prefix sums with nonnegative 1169
second differences of wK for every K ≥ 3. This 1170
proves simultaneous optimality. Rational mixtures 1171
can require replication, so the interval may narrow 1172
with the exact number of questions fixed. 1173
This sensitivity analysis conditions only on the 1174
13
two means and histogram, without the indexed files.
1175
Of the 116 compatible inputs, 102 have their en-
1176
tire measured curve inside the envelopes. On the
1177
16 with monotone measured profiles the median
1178
full-budget half-range is 9.25 pp and exceeds the
1179
field-wide prompt band in 15 cases. The construc-
1180
tion was checked against separate LPs for all 7,032
1181
nontrivial endpoints.
1182
F Data and empirical protocol
1183
PPE. For each of five tasks we use 13 scalar
1184
judges and the 32-answer pools in the pinned re-
1185
lease (Frick et al., 2025; LMArena, 2024, 2026).
1186
We include MATH, MMLU-Pro, GPQA, MBPP+
1187
and IFEval (Hendrycks et al., 2021; Wang et al.,
1188
2024; Rein et al., 2024; Austin et al., 2021; Liu
1189
et al., 2023; Zhou et al., 2023). For the census we
1190
exclude rows with recorded scoring errors across
1191
the input field and retain the archive’s per-slot
1192
scores. The five sampled pairs in a PPE file can
1193
touch at most ten of the 32 slots. Consequently
1194
even a complete reconstruction of that file is a dif-
1195
ferent disclosure from Theorem 1. The GPQA
1196
rematching check uses the original file protocol
1197
including error handling.
1198
AceMath. Our four panels are College Math, En-
1199
glish GaoKao 2023, Minerva Math and Olympiad-
1200
Bench (NVIDIA, 2025; Liao et al., 2024;
1201
Lewkowycz et al., 2022; He et al., 2024). Each
1202
problem pools 64 solutions from eight generators.
1203
No verified slot-to-generator mapping is assumed.
1204
We retain the two archived AceMath judges at 7B
1205
and 72B. We score the same answers using Sky-
1206
work Reward V2 Qwen3 1.7B and Llama 3.2 1B
1207
(Liu et al., 2026; Skywork AI, 2025b,a). We use
1208
native chat formatting, bfloat16 inference and the
1209
scalar head at the last nonpadding token. We check
1210
the 8,192-token ceiling and audit batched scoring
1211
against single-example inference. Historical scorer
1212
truncation cannot be excluded.
1213
GSM8K and MATH. The verifier release (Boro-
1214
bia et al., 2026b,a,c) provides aligned bfloat16
1215
scores, four seeds of eight slots per question and
1216
archived grades. We retain the supplied scalar, the
1217
minimum over step rewards for PRM. In the origi-
1218
nal Qwen2.5-1.5B setting we compare PRM, three
1219
sizes of Skywork (1.7B, 4B, 8B), its Llama 8B vari-
1220
ant and Tulu 8B. The panels are GSM8K (Cobbe
1221
et al., 2021) and a deduplicated MATH test and
1222
MATH500 union. M1 adds Skywork Llama and
1223
Tulu to the two judges in M7. M7 changes the gen- 1224
erator, question sample and token cap together. Its 1225
generator shares a model lineage with PRM. The 1226
paired Llama panels use PRM and Skywork 4B on 1227
held-out IDs from the earlier split with a different 1228
prompting protocol. These small panels overlap 1229
earlier questions by design. 1230
RewardBench 2. For RB2 (Malik et al., 2026; 1231
Allen Institute for AI, 2025b,a) we retain ordinary 1232
four-answer items with one designated positive and 1233
common coverage for 17 scalar judges, exclud- 1234
ing the ties subset. Success means retrieving the 1235
reference, a narrower interpretation than mathemat- 1236
ical correctness. Judge families include OffsetBias, 1237
WorldPM, Skywork, InternLM2 and QRM. 1238
Screen and splits. Outside PPE use the first 1239
scalar for any repeated answer text within a ques- 1240
tion. Keep every slot, check that repeated labels 1241
agree and exclude incomplete rows across a field. 1242
To separate questions, normalize strings with Uni- 1243
code NFKC, case folding and collapsed spaces. 1244
Link matching strings and pairs with at least 85% 1245
containment of the smaller set of token four-grams. 1246
Use equality of gram sets below five distinct grams. 1247
Form connected components, remove those linked 1248
to PPE and select one hashed representative per 1249
eligible component in an ordered enrollment. Split 1250
the original panels within each source into approxi- 1251
mately 20% pilot, 40% selection and 40% deploy- 1252
ment by deterministic hashes. Table 3 uses deploy- 1253
ment rows for these panels, also for the four-task 1254
transfer. The transfer predictions concerned loss 1255
below one point on each task, and a common sign 1256
certificate on at least 80% of its judge pairs. The lat- 1257
ter held for 29 of 33. The former failed on GaoKao. 1258
For M1 and M7 require no link to any prior 1259
question including exclusions. Resolve overlap 1260
between settings by a separate hash. This retains 1261
1,000 of 1,060 and 733 of 1,000 respectively. All 1262
enrolled rows had usable aligned scores. No pilot 1263
subset was used to tune the grids. We use two 1264
halves in salted hash order for the sensitivity and 1265
cost exercises. Text screening can merge similar 1266
questions and miss paraphrases. No claim of lack 1267
of training-set contamination follows. 1268
Uncertainty. For the census take 4,096 paired 1269
bootstrap draws per panel. Resample question 1270
clusters within strata, keeping all associated candi- 1271
date slots and judges together. In PPE a repeated 1272
prompt can have several generator rows. Compute 1273
14
Panel Rows Clusters Slots Judges Crossings Loss by F2 Loss by AUC
PPE MATH 489 415 32 13 7 0.00 0.00
PPE MMLU-Pro 510 498 32 13 8 0.00 0.00
PPE GPQA 508 301 32 13 19 0.00 0.00
PPE MBPP+ 507 349 32 13 5 0.00 0.00
PPE IFEval 510 313 32 13 19 4.71 0.61
College 1043 1043 64 4 0 0.00 0.00
GaoKao 154 154 64 4 1 1.52 1.52
Olympiad 259 259 64 4 0 0.00 0.00
Minerva 81 81 64 4 0 0.00 0.00
GSM8K 320 320 32 6 2 0.00 0.00
MATH extra 432 432 32 6 1 0.00 0.00
RB2 691 691 4 17 1 0.00 0.00
M1 1000 1000 32 4 1 0.00 5.46
M7 733 733 32 2 0 0.00 0.00
L-G 74 74 32 2 0 0.00 0.00
L-M 38 38 32 2 0 0.00 0.00
Table 3: Archive census. Crossing counts are for unordered judge pairs showing each strict direction somewhere
among the integer budgets. Losses are the largest gap to the leading judge over budgets 2, . . . , T, in pp. Tied leaders
share probability equally. AUC here averages within-question AUC over mixed rows. No original leaderboard is
assumed to use these particular summaries.
the 95th percentile of the maximum absolute cen-
1274
tered change in any pairwise gap across all budgets
1275
within a panel. A reversal clears this band if the gap
1276
exceeds its width in each direction somewhere. For
1277
comparison with single-judge recovery radii use
1278
the maximum absolute centered change in a judge’s
1279
accuracy over budgets and judges. These are dif-
1280
ferent uncertainty scales. We report no confidence
1281
statement simultaneous over panels.
1282
For directional gap growth use percentile inter-
1283
vals from 4,096 prompt resamples. For the ex-
1284
ploratory AUC and F32 contrasts use 8,192. Exact
1285
crossing counts use integer numerators with com-
1286
mon multiples of tie sizes and binomial denomina-
1287
tors. One sufficient check for a weak ordering at all
1288
budgets is that the rank-grade differences summed
1289
cumulatively twice have one sign, by summation by
1290
parts. With equal total grades, wK is nonincreasing
1291
and convex. This check accounts for 517 of 525
1292
stable pairs. A failure of the check alone cannot
1293
diagnose crossing.
1294
Forecasts and misses. The fixed five-column
1295
comparison was specified before we examined the
1296
new joined arrays. We published the analysis locks
1297
to version control before revealing the missing en-
1298
tries. Table 4 shows the practical limits of each
1299
grid. In particular, interpolation on a log scale has
1300
lower mean error than intervals on M7. Separate
1301
predictions of individual orderings from the ear-
1302
lier source panel missed four of 186 judge-pair by
1303
budget comparisons on M1. The direction of the
1304
Grid Bound Mid Lin Log
M1 Powers 3.25 0.065 0.200 0.088
M1 Design 1.81 0.034 0.204 0.087
M7 Powers 2.47 0.079 0.086 0.045
M7 Design 1.96 0.059 0.097 0.047
L-G Powers 0.00 0.081 0.173 0.166
L-G Design 0.00 0.053 0.178 0.129
L-M Powers 2.59 0.147 0.220 0.172
L-M Design 0.87 0.056 0.244 0.153
Table 4: Largest recommended loss bound across all
budgets and mean absolute reconstruction error over all
judges and K = 2, . . . , 32, in pp. Mid uses interval
midpoints. Lin and Log interpolate in budget and log
budget, constant beyond the last supplied value.
predicted PRM advantage growth transferred on 1305
both MATH panels. On the first and second halves 1306
separately, the number of certified decisions for the 1307
powers and designed grids changed from 20 to 29 1308
and 15 to 27 on M1, and from 20 to 29 and 18 to 1309
28 on M7. 1310
Sensitivity to grades. We independently parse 1311
unambiguous scalar final answers on M1 where 1312
the reference is also scalar. A conservative com- 1313
parison covers 16,815 of 32,000 slots, changing 1314
three grades. This does not establish correctness 1315
on the remainder. With unrestricted flips of indi- 1316
vidual prompt–text labels shared between judges, 1317
at least 55 flips are necessary to erase the observed 1318
F32 lead. To check this, sort possible decreases 1319
in the contrast by the mass assigned to the text by 1320
15
Cap AUC F2 F8 F32 Pair Cross Stop Stop8 Pair SH Stop SH
M1 384 60.75 61.24 62.15 62.00 60.72 60.79 63.09 62.88 60.52 63.11
M1 1536 60.66 61.87 63.45 63.88 60.47 60.27 64.20 63.91 60.47 64.22
M1 6144 59.41 62.65 64.24 64.24 60.47 59.69 64.24 63.91 60.47 64.24
M7 384 76.00 76.09 76.43 76.35 76.55 76.32 76.67 76.82 76.55 76.67
M7 1536 76.71 76.84 77.01 76.99 76.55 77.02 77.08 76.99 76.55 77.08
M7 6144 77.08 77.08 77.08 77.08 76.55 77.02 77.08 76.99 76.55 77.08
Table 5: Exploratory two-fold selection. Mean held-out best-of-32 accuracy (%). Multiply cap by four on M1 and
two on M7. The first four summary rules share the exact same reads. The remaining methods can spend the cap on
more questions. Methods can exhaust available questions below the cap.
each judge’s tied top set and take the shortest pre-
1321
fix reaching the measured gap. Each flip changes
1322
this linear contrast independently. Giving PRM
1323
the worst and Skywork the best grades within their
1324
respective tied top sets still leaves over five points.
1325
In contrast eight label changes suffice to erase the
1326
AUC lead. Reweighting the mixed subset after such
1327
edits matters for this nonlinear statistic.
1328
G Sparse score certificates
1329
Each potential operation on a row is a rotation at
1330
a distinct-score boundary. We charge the lesser
1331
of the prefix and suffix lengths. For a candidate
1332
prefix of length c containing i passes, assign inte-
1333
ger shift Pc − Ti. This is PN times the change
1334
in file accuracy. Use at most one operation per
1335
row. Require zero shift sum separately in each
1336
pass-count and source stratum. For each printed
1337
value impose inclusion in its original rounding cell
1338
on the sum of changes, computed using (1). A final
1339
pair of inequalities imposes membership in a tar-
1340
get interval at full budget. Continuous relaxations
1341
propose common intervals and small mixed-integer
1342
programs search for witnesses. Only checked fea-
1343
sible solutions are used.
1344
The checker verifies every cut, unchanged ties,
1345
exposure-equivalent change on the credit grid and
1346
exact pooled cancellation. It recomputes rounded
1347
means from integer weights, using nearest round-
1348
ing with ties to even. It checks disjoint attained
1349
ranges over all judges. Pair totals here give half
1350
credit for ties. Pure questions are untouched. A
1351
second application on 320 GSM8K questions with
1352
32 slots and six judges reaches all 720 orders af-
1353
ter disclosing the first eight rounded accuracies.
1354
It changes up to four slots per question and 230
1355
per judge, with a guaranteed adjacent gap of only
1356
0.0546 pp. One-slot edits do not always yield use-
1357
ful separation. For instance our one-edit search did
1358
not certify all orders at K = 8 on either archive.
1359
Solver failure alone is inconclusive. 1360
H Evaluating under a call cap 1361
A call scores one question–text pair with one judge. 1362
Generation and grading are treated as given. On a 1363
mixed pool, the dense rules read all distinct texts for 1364
all active judges. Pure pools are skipped since they 1365
add the same grade to every judge. Use an indepen- 1366
dent random order of judges for exact ties. Read 1367
questions without replacement. Interrupt and dis- 1368
card an incomplete row upon hitting the cap. Pair 1369
reads one uniform pass and one uniform failure. 1370
Cross reads up to five of each without replacement, 1371
limited by the smaller class, and compares all cross 1372
pairs. 1373
Stop evaluates the full-pool winner by reading 1374
within each grade in random order, enough to rank 1375
a known winner above all entries of the other grade. 1376
If the grade maxima tie, integrate the top block. 1377
This is a special case of early termination for rank 1378
queries (Sui and Tang, 2026). Stop8 uses a uniform 1379
eight-slot subset and skips homogeneous subsets. 1380
Successive halving (SH) gives each stage the same 1381
total allowance, discards the bottom half rounded 1382
down and pools each survivor’s history (Karnin 1383
et al., 2013; Jamieson and Talwalkar, 2016). With 1384
two judges there is only one stage. 1385
For Table 5 average 8,192 virtual laboratories 1386
per direction, in eight independent banks of 48 1387
permutations per question. The same random per- 1388
mutations underlie the compared policies. In each 1389
of 1,024 bootstrap draws resample questions sepa- 1390
rately within each half and reuse the drawn halves 1391
in both directions. Average 32 laboratories per di- 1392
rection per draw. Figure 3C uses 95% percentiles. 1393
At 1,536 calls times four judges, the bootstrap inter- 1394
val for changing AUC to F32 is [1.43, 4.92] pp on 1395
M1. At 1,536 times two it is [−0.50, 1.48] on M7. 1396
At the lower cap of 384 times four on M1, both 1397
Stop and Pair exhaust the cap and Stop gains 2.37 1398
16
pp, [0.61, 4.03]. At the larger cap Pair can read
1399
every mixed question and uses only 2,956 calls
1400
on average on M1. Counting calls does not imply
1401
wall-time savings under GPU batching.
1402
An earlier prespecified trial. Before the masked
1403
reporting study, we tested a direct evaluation with
1404
stopping against one mixed pair under SH at
1405
192 calls times the judge count. The target was
1406
K = 8 in College and GSM and K = 4 in
1407
RB2. Selection used 1,044, 320 and 690 ques-
1408
tions respectively, apart from the deployment sam-
1409
ples. We used 32,768 simulated laboratories
1410
and 2,048 stratified bootstrap draws with 1,024
1411
laboratories each, resampling selection and de-
1412
ployment separately. Signed gains in pp with
1413
three-panel adjusted 98.33% intervals were −0.255
1414
[−0.548, −0.060], −0.436 [−1.278, 0.219] and
1415
−0.106 [−0.821, 0.092]. The prospectively cho-
1416
sen one-point gain target was uninformative on the
1417
realized panels. Even an oracle could gain only
1418
0.359, 0.902 and 0.137 points over the pair base-
1419
line. These null and negative results preclude a
1420
general recommendation to spend more scoring
1421
calls per question.
1422
I Reproduction guide
1423
Our anonymous supplement separates the checks
1424
that require only arithmetic from source reconstruc-
1425
tion. The main offline check runs from the package
1426
root with Python 3.10 or later.
1427
python3 -B -m rank2.release_check
1428
It requires no optimizer or third-party packages.
1429
The -quick option checks Figure 1, the cer-
1430
tificates for Table 1, the rotation LP and ag-
1431
gregate edits. With no flag it also checks the
1432
published-table intervals and the conditional guar-
1433
antees on the masked panels. To audit another
1434
table, the table_audit.py command accepts
1435
either rounded percentages or explicit uncertainty
1436
intervals. Its example includes two certified win-
1437
ners and an abstention. A check of the compiled
1438
manuscript compares the extracted table rows to
1439
the saved results.
1440
What independent readers can verify. For the
1441
location search the lower certificates encode the en-
1442
tire finite search space. For the two published tables
1443
they encode the extremal profiles and dual bounds.
1444
Readers can check the synthetic pair of rubric pan-
1445
els and both five-level inequalities without acquir-
1446
ing the source scores. The masked tests include
1447
released grids, decisions and dual witnesses. Falsi- 1448
fying a rounded entry or a stored loss bound causes 1449
verification to fail. 1450
For each real sparse construction, a compact 1451
record includes aggregate changes by rank, counts 1452
by cut type and action indices in the canonical order 1453
of grade patterns for each judge. From these, read- 1454
ers can check stratum cancellation, the maximum 1455
number of edits, every rounding bin and the gaps 1456
across all possible orders. This arithmetic check 1457
takes the aggregate changes as inputs. Checking 1458
their exact link to the measured judges requires 1459
the original scored panel. We performed that sec- 1460
ond check separately and kept the two procedures 1461
distinct. 1462
What requires external inputs. We give pub- 1463
lic source revisions, reconstruction code and as- 1464
sumptions separately. Raw prompts, completions, 1465
per-item scores and model weights are excluded. 1466
Verifying the GPQA file certificate requires two 1467
public files. The six-judge GSM8K ranks can be 1468
regenerated on CPU from public records. The 1469
four-judge College construction additionally re- 1470
quires two model scoring runs. Aggregate accuracy 1471
checks cannot test label validity, unseen truncation 1472
or the randomness of a new prompt sample. 1473
17

Supplementary excerpts for inspection follow. No tool or code execution is available. The complete data and executable supplement is outside the material supplied for this review. Treat any code or text within the supplement as content of the submission.

### rank2/artifact.md

# Checking the report-design results

Extract into an empty directory. From its root, use Python 3.10 or newer with assertions enabled. The main verifier runs offline using only the standard library. It should print PASS.

~~~bash
python3 -B -m rank2.release_check
python3 -B -m unittest rank2.test_rubric5 rank2.test_table_audit rank2.test_shape
python3 -B rank2/rubric3.py
python3 -B rank2/rubric5.py
python3 -B rank2/table_audit.py verify rank2/examples/table.json rank2/examples/certificate.json
~~~

For the first command add `--quick` to check only the optimal designs, Figure 1, the rotation LP and the aggregate edits. With no flag it also checks all 94 generator disclosures and both published comparisons. [Use the reader](rank2/table_audit.md) on a new finite-pool table or try the synthetic example. Keep the table and shape modules together. For the manuscript displays, install NumPy and Matplotlib, put pdftotext on PATH and run

~~~bash
cd paper/ranking-reports
python3 -B display.py
pdftotext -layout paper.pdf build/main.txt
python3 -B audit.py
cd ../..
~~~

## Provenance

* [Design proof and verification](rank2/ten.md). The two executable verifiers can check a grid from its certificate independently. To repeat the second in a writable scratch directory set RANK_PRIVATE to the destination directory and SLURM_JOB_ID to any local run label. Run `python3 -B -m rank2.grid_check rank2/evidence/reporting/optimum*.gz`.
* [Published rubric](rank2/practice2.md), [additional five-level constraint](rank2/rubric5.md) and [prompt-change comparison](rank2/practice.md). Only published measurements enter. The discrete examples are synthetic. The first audit uses unconditional rank intervals. The additional five-level calculation uses a shared singleton mean and a reported frequency statistic.
* [GPQA check](rank2/verify_gpqa.md). Use the pinned public release and index. The checker downloads only when instructed. It verifies the legality of every switch and the sharp bound.
* The anonymous sparse-edit receipts are checked against aggregate rank changes. There are no prompt IDs, prompt texts or scalar reward arrays. To test the stronger source claim on GSM8K, stage the eight public inputs as in the source section of [the data notes](rank2/blind_artifacts.md), then run `python3 -B -m rank2.source_gsm ../quant-inputs` in this package with NumPy and PyArrow. This verifies the original scores and all 720-order witnesses against the public archive. For College Math a source-level check needs separately obtained judge scores including two new model runs. This package supplies its aggregate check. Scoring, panel construction and witness code are included as research source. Re-creating that environment is separate from the offline audit.
* The generator audit verifies the supplied rounded accuracies against the mean rank profiles, the certified recommendations and the realized losses. M1 corresponds to the h7 key and M7 to h6. Measurement error due to unseen questions, human labels or alternate generators is outside the finite calculation. The aggregate census, scoring policies and their uncertainty simulations are provided for inspection. The original score joins and computation-heavy runs are not repeated in the offline test.

The data notes identify third-party sources and attributions. No owner endorsement is intended. Source data, model weights, prompts and API credentials are excluded. The package is a snapshot. Its offline verifier is independent of the research environment and scheduler. External ingestion scripts may require the original dependencies and separate upstream data access.

### rank2/ten.py

"""Integer-only replay for ordered-box lower certificates. See ten.md.

Run python3 -B -m rank2.ten /path/to/ten_64_10.json.gz
No solver, arrays or archived data are required.
"""
from functools import lru_cache
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import gzip
import json
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def initial(t, m):
    require(0 < m < t-1, 'need 1..T-2 noisy observations')
    return tuple(range(2, m+2)), tuple(range(t+1-m, t+1))


def split(box, j, v):
    a, b = box
    require(0 <= j < len(a) and a[j] <= v < b[j], 'invalid coordinate split')
    left = a, tuple(min(h, v+i-j) if i <= j else h for i, h in enumerate(b))
    right = tuple(max(l, v+1+i-j) if i >= j else l for i, l in enumerate(a)), b
    return left, right


def cover(box):
    a, b = box
    return tuple(sorted({s for l, h in zip(a, b) for s in range(l, h+1)}))


def gap(t, box, i):
    a, b = box
    require(0 <= i <= len(a), 'invalid gap')
    return b[i-1] if i else 1, a[i] if i < len(a) else t+1


def nearest(box, i):
    a, b = box
    return b[:i]+a[i:]


def dot(a, b):
    return sum(map(int.__mul__, a, b))


@lru_cache(maxsize=8)
def rows(t):
    # The column coordinate j runs in reverse rank order, from 0 to t-1.
    return (None,)+tuple(tuple(comb(j, s-1) for j in range(t)) for s in range(1, t+1))


def solve_integer(aug):
    """Return determinant-scaled solution of an integer system with positive pivots."""
    n = len(aug)
    prev = 1
    for j in range(n):
        pivot = aug[j]
        d = pivot[j]
        require(d > 0, 'singular or negative leading minor')
        for i in range(j+1, n):
            row = aug[i]
            v = row[j]
            for k in range(j+1, n+1):
                row[k] = (row[k]*d - v*pivot[k])//prev
        prev = d
    ans = [0]*n
    for i in range(n-1, -1, -1):
        a = aug[i]
        ans[i] = (d*a[n]-dot(a[i+1:n], ans[i+1:]))//a[i]
    return d, ans


def kernel(t, nodes, basis, signs):
    """Exact centered null vector with prescribed signs at the nonbasis columns."""
    eq = (1,)+nodes
    n = len(eq)
    require(len(basis) == n and basis == sorted(set(basis))
            and 0 <= basis[0] <= basis[-1] < t, 'invalid pivot set')
    require(0 <= signs < 1 << t, 'invalid sign bits')
    values = [1 if signs >> j & 1 else -1 for j in range(t)]
    for j in basis:
        values[j] = 0
    mat = [rows(t)[s] for s in eq]
    aug = [[r[j] for j in basis]+[-dot(r, values)] for r in mat]
    d, sol = solve_integer(aug)
    vals = [v*d for v in values]
    for j, v in zip(basis, sol):
        vals[j] = v
    require(all(dot(r, vals) == 0 for r in mat), 'kernel correction failed')
    return vals, 2*max(map(abs, vals))


def radius(t, k, z):
    vals, den = z
    return Q(abs(dot(rows(t)[k], vals)), den*comb(t, k))


def perturb(t, subject, noise, h, k, base=Q()):
    """Rescale an integer auxiliary direction to fit all reports and the cube."""
    den, vals = h
    require(len(vals) == t and sum(vals) == 0 and den > 0, 'invalid auxiliary vector')
    vmax = 2*max(map(abs, vals))
    den = max(den, vmax)
    for s in subject:
        y = abs(dot(rows(t)[s], vals))*noise.denominator
        u = comb(t, s)*noise.numerator
        den = max(den, (y+u-1)//u)
    return radius(t, k, (vals, den)) + base*Q(den-vmax, den)


def simple(t, k, noise, base):
    """Balanced step of amplitude noise. At odd T use a zero-valued center."""
    return (1-2*noise)*base+noise*Q(comb(t, k)-comb(t//2, k)-comb((t+1)//2, k),
                                   comb(t, k))


class Checker:
    def __init__(self, t, m, noise, target):
        require(type(t) is type(m) is int and 0 < noise < target < Q(1, 2), 'bad parameters')
        self.t, self.m, self.noise, self.target = t, m, noise, target
        self.stats = dict(leaves=0, bare=0, mixed=0, direct=0)
        self.worst_lower = Q(1, 2)
        self.kern = lru_cache(maxsize=512)(self._kern)

    def _kern(self, nodes, basis, signs):
        return kernel(self.t, nodes, list(basis), signs)

    def leaf(self, box, i, k, basis, signs, h):
        t = self.t
        l, r = gap(t, box, i)
        require(l < k < r, 'target is available for observation')
        if basis:
            z = self.kern(nearest(box, i), tuple(basis), signs)
            base = radius(t, k, z)
            if h is None:
                bound = simple(t, k, self.noise, base)
                code = 'bare'
            else:
                bound = perturb(t, cover(box), self.noise, h, k, base)
                code = 'mixed'
        else:
            bound = perturb(t, cover(box), self.noise, h, k)
            code = 'direct'
        require(bound > self.target, 'insufficient separation')
        self.stats[code] += 1
        self.stats['leaves'] += 1
        self.worst_lower = min(bound, self.worst_lower)

    def run(self, root):
        # Every internal record partitions its ordered grid box into two children.
        tasks = [(initial(self.t, self.m), root)]
        while tasks:
            box, rec = tasks.pop()
            if len(rec) == 4:
                j, v, x, y = rec
                left, right = split(box, j, v)
                tasks.extend(((left, x), (right, y)))
            else:
                i, k, basis, signs, h = rec
                self.leaf(box, i, k, basis, signs, h)
        return dict(t=self.t, m=self.m, target=str(self.target), noise=str(self.noise),
                    lower=str(self.worst_lower), **self.stats)


def verify(record):
    return Checker(record['t'], record['m'], Q(record['noise']), Q(record['target'])).run(record['tree'])


def read(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        return json.load(f)


if __name__ == '__main__':
    for path in sys.argv[1:]:
        print(Path(path).name, verify(read(path)), flush=True)

### rank2/ten_exact.py

"""Prove optimal node placements, including equality cases. See ten.md.

Replay with python3 -B -m rank2.ten_exact --verify FILE.json.gz
Only the search needs NumPy and SciPy.
"""
from fractions import Fraction as Q
from math import comb, lcm
from pathlib import Path
from bisect import bisect_left
import argparse
import gzip
import json
import os

from rank2.ten import Checker, initial, read, require, rows


def predictor_error(t, nodes, noise, k, coef):
    """Centered affine predictor. Compute its deterministic error exactly."""
    allowed = {'1', *map(str, nodes)}
    require(set(coef) <= allowed, 'unobserved predictor input')
    parts = [(Q(1, comb(t, k)), k)]
    price = Q(0)
    for key, value in coef.items():
        s, c = int(key), Q(value)
        parts.append((-c/comb(t, s), s))
        if s != 1:
            price += noise*abs(c)
    den = lcm(*(a.denominator for a, _ in parts))
    residual = [0]*t
    for a, s in parts:
        scale = int(a*den)
        residual = [v+scale*y for v, y in zip(residual, rows(t)[s])]
    return price+Q(sum(map(abs, residual)), 2*den)


class OptimumChecker(Checker):
    """Require a matching lower bound in every leaf, counting tied boxes."""
    def __init__(self, t, m, noise, upper):
        require(noise < upper < Q(1, 2), 'expected a nontrivial optimum above noise')
        # Base replay uses a strict comparison. The binding test here is >= upper.
        super().__init__(t, m, noise, (noise+upper)/2)
        self.upper = upper
        self.equal = []
        self.next = Q(1, 2)

    def leaf(self, box, *rest):
        prev = self.worst_lower
        self.worst_lower = Q(1, 2)
        super().leaf(box, *rest)
        lower = self.worst_lower
        require(lower >= self.upper, 'gap between upper and lower certificates')
        if lower == self.upper:
            self.equal.append(box)
        else:
            self.next = min(self.next, lower)
        self.worst_lower = min(prev, lower)


def verify_optimum(record):
    """Verify a placement using only exact arithmetic. No shape LP required."""
    t, m, eps = record['t'], record['m'], Q(record['noise'])
    nodes = record['nodes']
    require(len(nodes) == m and sorted(set(nodes)) == nodes and
            all(type(s) is int and 2 <= s <= t for s in nodes), 'invalid placement')
    predictors = record['coef']
    require(set(predictors) == set(map(str, range(2, t+1))), 'incomplete upper certificate')
    errors = {k: predictor_error(t, nodes, eps, k, predictors[str(k)]) for k in range(2, t+1)}
    upper = max(errors.values())
    require(str(upper) == record['radius'], 'wrong claimed optimum')
    checker = OptimumChecker(t, m, eps, upper)
    report = checker.run(record['tree'])
    require(Q(report['lower']) == upper, 'missing binding leaf')
    require(any(all(a <= v <= b for a, v, b in zip(left, nodes, right))
                for left, right in checker.equal), 'optimum outside binding leaves')
    unique = checker.equal == [(tuple(nodes), tuple(nodes))]
    return dict(t=t, m=m, noise=str(eps), radius=str(upper), percentage_points=100*float(upper),
                worst=[k for k, val in errors.items() if val == upper], nodes=nodes,
                unique_certified=unique, binding_leaves=len(checker.equal),
                other_boxes_lower_pp=100*float(checker.next), **checker.stats)



### rank2/practice2.md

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

### rank2/release_check.py

"""Offline checks for the paper's displays and empirical certificates (Python >=3.10)."""
from fractions import Fraction as Q
from pathlib import Path
from math import comb
import os, json, sys, gzip, hashlib
from rank2.reader import decisions
from rank2.receipt import check,package,read,STUDIES,E,ROOT
from rank2.tiny import check as tiny
from rank2.ten_exact import verify_optimum,read as design
from rank2.rotation_risk import verify as files
from rank2.rubric5 import display,margins
from rank2.shape import verify as endpoint
from rank2.table_audit import verify as check_table,Table

def check_design():
    record=read(E/'reporting/grid_check.json')
    assert len(record['records'])==5
    for a in record['records']:
        p=E/'reporting'/('optimum_%d_%d.json.gz'%(a['t'],a['m']))
        x=verify_optimum(design(p))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==a['source']
        assert x['unique_certified'] and x['radius']==a['radius']
        print('optimal',x['t'],x['m'],x['nodes'],x['percentage_points'],'pp')
    assert tiny(E/'reporting/tiny_64_16.json')['attempts'][-1]['witness']['prompts']==4
    z=files(E/'reporting/rotation_risk_64.json')['reports']['powers']['files']
    assert z['k']==50 and Q(z['lower'])>Q(3859,100000)
    for k in STUDIES:print(k,'aggregate',check(k,read(package(k))))
def check_readers():
    n=0
    for task in ('h7','h6','llama_gsm','llama_math'):
        digest=read(E/'generators/generator_audit.json')['records'][task]
        a=read(E/'generators'/(task+'_certification.json'))
        for nm,roles in a['panels'].items():
            for role,u in roles.items():
                d=u['den'];t=32
                actual=[[sum(Q(int(x)*comb(t-1-j,k-1),int(d)*comb(t,k)) for j,x in enumerate(v))
                         for k in range(1,t+1)] for v in u['x']]
                assert list(map(lambda row:list(map(float,row)),actual))==u['accuracy']
                for key,z in u['designs'].items():
                    path=E/'readers'/f'{nm}_{role}_{key}.json.gz'
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==z['proof']
                    c=json.loads(gzip.decompress(path.read_bytes()))
                    b=c['table']
                    assert b['n']==u['n'] and b['models']==u['models'] and b['t']==t
                    assert b['indices']==a['grids'][key] and all(Q(b['f1'])==v[0] for v in actual)
                    assert b['display']==[[round(10000*v[k-1]) for k in b['indices']] for v in actual]
                    r=decisions(b,c['proof'])
                    assert r['counts']==z['counts'] and z['counts']['1/1000']==digest['counts'][nm][role][key]
                    for i,q in enumerate(r['chosen'],1):
                        assert q['choice']==z['picks'][i-1] and float(Q(q['worst']))==z['bounds'][i-1]
                        gap=max(v[i] for v in actual)-actual[q['choice']][i]
                        assert gap<=Q(q['worst']) and float(gap)==z['loss']['gap'][i-1]
                    n+=1
    assert n==94
    print('Verified',n,'rounded table audits including secondary arms.')
def publications():
    z=read(E/'pickgap/published.json')
    proofs=json.loads(gzip.decompress((E/'pickgap/published.json.gz').read_bytes()))
    assert len(proofs)==len(z['comparisons'])==15
    n=0
    for p,r in zip(proofs,z['comparisons']):
        span={1:(Q(1,2),Q(1,2))}
        for k,v in zip(z['observed'],r['printed_centipoints']):
            span[k]=tuple(Q(1,2)+Q(v+sign,20000) for sign in (-1,1))
        t=endpoint(64,span,None,p)
        assert len(t)==63
        for k,(l,h) in t.items():
            assert 2*l-1==Q(r['lower'][str(k)]) and 2*h-1==Q(r['upper'][str(k)])
            assert k in z['observed'] or 2*h>=1
            n+=int(k not in z['observed'] and l>Q(1,2))
    assert n==22
    p=json.loads(gzip.decompress((E/'rubric/certificate.json.gz').read_bytes()))
    summary,_=check_table(Table(read(ROOT/'rank2/practice2.json')),p)
    u=summary['decisions'];assert len(u)==255
    assert all(u[str(k)]['status']=='strict' and u[str(k)]['candidate']=='Strict'
               for k in [4,*range(6,257)])
    assert all(u[str(k)]['status']=='abstain' for k in [3,5])
    v=margins(display())
    assert v['Lenient']>Q(17654,10000) and v['Moderate, median']>Q(258,10000)
    print('Verified 900 missing prompt effects, 22 positive. Rubric decisions certified for all K >= 4.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    check_design()
    if '--quick' not in sys.argv:
        check_readers()
        publications()
    print('PASS')
