Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

Every Reward Model Ranking from the Same Answers, Twice
Anonymous ACL submission
Abstract
001
A lab tests reward models on pairs of answers.
002
A user needs one to pick the best of 32. How
003
much does the test tell the user? On the GPQA
004
portion of Preference Proxy Evaluations, any
005
ranking of 13 reward models by pair accuracy
006
can coexist with any ranking by best-of-32 ac-
007
curacy. A common test realizes the first or-
008
der by changing only opponents. Hypothetical
009
scores realize the second by exchanging num-
010
bers between answers of the same grade. Every
011
score used in the pair test stays fixed. So does
012
the pooled result of every balanced pairing of
013
the full answer sets. We characterize which se-
014
lection accuracies such reports determine and
015
give a method to certify decisions from short
016
tables. In one published comparison it settles
017
246 of 247 omitted winners. In masked tests
018
on math and translation, tighter bounds some-
019
times certify more choices, though interpola-
020
tion already chose correctly. We distinguish
021
what summaries guarantee from how often real
022
decisions change.
023
1 Introduction
024
A reward model beats its rival when choosing be-
025
tween two answers. It still leads when choosing
026
among four, eight and sixteen. The lab has even
027
published the scores on every answer in its pair-
028
wise test. Which model should a user trust with 32
029
answers?
030
Figure 1 gives two possible answers using the
031
same questions, responses and correctness labels.
032
Every printed selection accuracy through sixteen
033
is identical across the two tables. At 32, a differ-
034
ent judge wins in each, both by more than two
035
percentage points (pp). The original archive con-
036
tains enough information to tell them apart. Our
037
question is what someone who sees the summaries
038
alone can conclude.
039
The decision occurs in practice. For example,
040
Nguyen et al. (2025) use the RewardBench leader
041
1 8 16 24 32
Candidates offered (K)
−2
−1
0
1
2
Accuracy
difference
(pp)
A +2.25
B −2.25
Identical printed
accuracies
Athene leads
Figure 1: Two completions of the same report on GPQA.
The gap is Athene-RM-70B minus Nemotron-4-340B-
Reward. The individual accuracies of all 13 judges
agree through 16 when printed to two decimals in per-
cent. Curves use unrounded values. The changes are
hypothetical. Neither curve describes the original pair
of checkpoints.
among four reward models as a baseline for rerank- 042
ing 30 responses. That application also changes 043
tasks. We ask a simpler question first. Even if the 044
answers and their grades stay fixed, can a reader 045
recover the best reranker? 046
There are two reasons to doubt it. A pairwise 047
test must choose which wrong answer each correct 048
answer faces. Even if we remove that choice by 049
reporting the result of every possible pairing, the 050
total can obscure where a judge makes mistakes. 051
Errors at the very top matter increasingly as more 052
answers compete. 053
We connect these two problems on one public 054
benchmark. The pairing can put the judges in any 055
order. Behind each such test, scores consistent with 056
the same disclosures can put them in any order at 057
deployment. We give short, independently check- 058
able proofs of both statements. Each first-place 059
lead can be five points. Yet a random reassignment 060
on the original GPQA panel puts the runner-up 061
strictly ahead of the leader only about 1.4 times per 062
million. 063
1
A reader needs a way to distinguish genuine
064
ambiguity from an omission that does no harm.
065
We develop a test that certifies a winner, bounds
066
the cost of a choice, or leaves the decision open.
067
We apply it to published comparisons and test it
068
on masked tables. The distinction matters in both
069
directions. A table can settle the choice at hundreds
070
of missing budgets. Conversely, a guess can be
071
right at every budget while the table offers almost
072
no assurance.
073
2 Two rankings on one benchmark
074
What is being ranked? Each judge gives a scalar
075
score to each answer. Pair accuracy is the frac-
076
tion of comparisons on which the judge prefers
077
the passing answer to the failing one. Best-of-K
078
accuracy, FK, is the probability that the judge’s
079
highest-scoring answer passes when given K uni-
080
formly sampled slots without replacement. We
081
average uniformly over tied maxima and then over
082
rows. These are two leaderboards of judges. Each
083
judge ranks answers within a row.
084
The panel. Use the GPQA subtest of Preference
085
Proxy Evaluations (PPE) (Rein et al., 2024; Frick
086
et al., 2025; LMArena, 2024, 2026). A row is one
087
question and one generator’s 32 responses. There
088
are 512 rows, 13 scalar reward models and five
089
reported mixed-grade pairs per row. A repeated
090
answer keeps its own slot. As in the pair scorer, a
091
tie goes to the answer on the right. We reproduce
092
all 13 original pair accuracies.
093
Which scores does a reader see? Give the reader
094
the answers and grades, plus each judge’s score on
095
every slot appearing in a reported pair. We will
096
also give them two unusually strong checks on the
097
remaining scores.
098
1. For each judge, give the multiset of all scores
099
on passing answers and the corresponding
100
multiset on failures. This preserves any cali-
101
bration plot based on scores and grades.
102
2. Group rows by their number of passes. Within
103
each group, report a pooled win count for ev-
104
ery way of pairing the two grades that gives
105
every pass the same exposure and every failure
106
the same exposure. The reader knows which
107
pairing produced each total.
108
The second check uses all 32 slots. It is additional
109
to the original five pairs, which have incomplete
110
and unequal exposure. Neither check reveals which 111
untested slot earned which score. 112
Result 1 (independent orders). For any two per- 113
mutations of the 13 judges, a common pairing real- 114
izes the first by pair accuracy, and a scalar table 115
consistent with all the disclosures above realizes 116
the second by best-of-32. Both first-place leads can 117
be at least 5 pp. 118
The pairing works on the actual scores. The 119
alternative scalar table works simultaneously for 120
all pairings of the reported occurrences. Thus, for 121
each possible pair leaderboard, all 13! deployment 122
orders remain possible. Here is how to check both 123
parts without enumerating even one set of 13! per- 124
mutations. 125
2.1 Fix the scores and change the opponents 126
Within each row hold the passing slots in place. 127
Permute failing slots separately on each side of 128
the display, preserving the histogram of how often 129
exact slot pairs repeat. The same test goes to every 130
judge. There are 9,550 choices summed over rows. 131
For each possible leader our certificate gives a 132
base test on which it is 139 decisions ahead of 133
twelve tied rivals. For each rival there are eleven 134
row changes, each giving that judge one extra win 135
and changing no other count. All 132 rows are 136
distinct. Give the desired runner-up eleven changes, 137
the next rival ten, and so on down to zero. The 138
winning gap is 128/2560 = 5%. Adjacent ranks 139
below second are separated by just one decision. 140
This guarantee is sharp. For each ordered pair 141
of judges, sum the largest attainable advantage on 142
each row. The smallest of these 156 bounds is 139. 143
Request the corresponding judges in first and last 144
place. Eleven decisions are needed between second 145
and last, leaving at most 128 for the winner’s lead. 146
2.2 Fix every pair result and change the order 147
at 32 148
Take two rows with the same number p of passes. 149
Suppose a judge’s unique highest score in one row 150
and unique lowest score in the other are on two 151
passes outside the five reported pairs. Exchange 152
the numbers, requiring each to cross the entire re- 153
ceiving row. All original comparisons stay fixed. 154
So does the score distribution within each grade, 155
even conditional on p. 156
Why does every full-pool check survive? If the 157
test uses L pairs per row, the first pass loses L/p 158
wins. The second gains exactly L/p, regardless 159
2
of opponents. The same argument works for two
160
failures, with denominator 32 − p. The individual
161
comparisons on those additional tests could expose
162
the change. Their totals cannot.
163
The two rows need not cancel at 32. Suppose
164
a failure takes over the first row and a pass was
165
already winning the second. The judge now solves
166
one fewer row. The table shows this on two small
167
rows. Bold scores exchange places. In each cell
168
the first two scores belong to passes and the last
169
two to failures.
170
Row 1 Row 2 Solved
Before 9, 3 | 8, 7 6, 1 | 5, 4 2
After 1, 3 | 8, 7 6, 9 | 5, 4 1
171
Before, each row gives one win on either perfect
172
matching. After, the first gives zero and the second
173
two. Every combination still totals two. Even
174
knowing exactly how often a given score is correct
175
would not resolve the choice.
176
A certificate for the entire order. Let cj =
177
512F32, possibly fractional because of ties. Each
178
judge admits at least 48 disjoint swaps gaining
179
one unit each, and separately at least 50 losing
180
one each. Assign the judges integer parts ⌊cj⌋ of
181
203, 204, . . . , 214 from last to runner-up, and 241
182
for the leader. The archived integer parts range
183
from 198 to 246. At most 43 swaps per judge suf-
184
fice. The smallest first-place difference over these
185
assignments is 157/6 units, or 5.11 pp. The small-
186
est adjacent difference is 1/6 unit.
187
We check all 13 placements for each of 13
188
judges. Combining the 169 checks is valid because
189
columns can vary independently. No swap touches
190
a score error row, a repeated prompt–answer text, a
191
displayed slot or a tie block. At most 86 of 16,384
192
entries per judge change, but each moves from one
193
extreme to the other. Appendix A gives the exact
194
checks and a same-generator variant.
195
Would early selection results settle it? Add
196
each judge’s actual F1 through F16 rounded to two
197
decimals in percent. The stronger claim about ev-
198
ery order no longer follows. Instead we give two
199
explicit completions, the curves in Figure 1. Only
200
Athene and Nemotron change. Their totals at 32
201
are
202
Scores Athene Nemotron Swaps
Archived 246.5 243 0
Completion A 250.5 239 18
Completion B 241.5 253 57
203
All other judges score at most 235. Both comple- 204
tions reproduce all 208 rounded cells and retain 205
every earlier disclosure. Any deterministic choice 206
therefore loses at least 11.5/512 in one completion, 207
about 2.25 pp. Even a randomized choice must give 208
one of the two winners probability at most half and 209
can lose at least 1.12 pp in expectation. 210
These are exact statements about information. 211
PPE releases the scalar archive, so a reader of that 212
archive can calculate the actual answer. We have no 213
evidence that a parameter change could induce any 214
particular completion, or that benchmark authors 215
chose opponents to obtain a desired result. 216
3 What can exhaustive pairing identify? 217
The example used particular scores and ties. We 218
now ask a universal question. Is there any budget 219
above two whose accuracy can always be recovered 220
from the full-pool pair totals? We give an exact 221
characterization even when the reader knows which 222
matching produced every total. 223
3.1 A four-answer example 224
Let a, b pass and c, d fail. Consider two possible 225
orders for a judge, best first. The entries give the 226
passing answers’ wins against each failure. 227
a c d b c d d b a c c d
a 1 1 a 1 0
b 0 0 b 1 0
228
Either perfect matching takes a diagonal or an an- 229
tidiagonal. Each sums to one in both matrices. 230
The winner among four changes from a to d. The 231
second order rotates the first two slots to the end, 232
costing one win for moving a and gaining one for 233
moving c. Seeing individual comparisons would 234
distinguish the orders. 235
The target. Write xi for mean grade at rank i, 236
best first, averaging within any tied block and then 237
across rows. To win from rank i, all K − 1 other 238
sampled slots must rank lower. The standard for- 239
mula (Hosseini et al., 2024; Gui et al., 2026; Wang 240
et al., 2026) is 241
FK = wKx, wKi =
(︁T−i
K−1
)︁
(︁T
K
)︁ . (1) 242
Here T is the pool size. Thus FT = x1, and F1 is 243
the pass rate. These identities also hold for graded 244
quality in [0, 1]. 245
3
3.2 Which summaries survive pooling?
246
The report. Fix at least two rows, each with P
247
passes, N failures, T = P + N and P, N > 0.
248
Assume strict scores. Each row contributes L pairs,
249
using every pass L/P times and every failure L/N
250
times for a common multiple L. Allow all assign-
251
ments of these copies, independently across rows.
252
A reader knows slot identities, grades, and one
253
pooled total for each such test. The reader sees
254
neither individual wins nor row subtotals.
255
Theorem 1 (identification). Write y for a row’s
256
binary grades in score order, C(y) for its number
257
of passing wins on the complete P by N grid, and
258
[y] for the grades on a circle, forgetting the starting
259
point. The average of a function f(y) is determined
260
for every report if and only if
261
f(y) = aC(y) + b([y])
262
for a constant a and an arbitrary function b. For
263
weighted sums of grades, exactly the weights affine
264
in rank work. Among the FK, this leaves only F1
265
and F2.
266
Proof. Averaging over uniformly paired copies
267
reveals the sum of C across rows up to the known
268
factor L/(PN). We first show how to read the
269
circle on a single row.
270
Let Aij be the win of pass i against failure j,
271
and let qi be the sum across that pass’s grid row.
272
Compare two tests that exchange the opponents of
273
passes i, h between failures j, ℓ. They agree every-
274
where else. Such tests exist because after reserving
275
the two edges one can freely pair all remaining
276
copies. Summing the observed differences over ℓ
277
gives
278
∑︂
ℓ
(Aij − Aiℓ − Ahj + Ahℓ)
279
= N(Aij − Ahj) − (qi − qh).
280
Reduction modulo N eliminates the unknown first
281
term. Now N − qi counts failures above i. Place
282
the N failures around a circle. Set a reference pass
283
in an arbitrary gap. The recovered differences say
284
how many failure positions away to put every other
285
pass. Only the grades matter, so the order of passes
286
within a gap is immaterial. For example, with three
287
failures the counts zero and three both place a pass
288
between the last and first failures. The report re-
289
covers this gap but does not reveal on which side
290
of the cut the pass lies. If either grade occurs once
291
there is only one circle. This proves sufficiency.
292
For necessity, move a leading pass to the bottom 293
on one row, losing L/P wins in every test. Undo 294
the same move on any second row whose original 295
circular order may differ. The gains cancel for ev- 296
ery test. Therefore the increment of f when moving 297
a leading pass must be the same d1 on every word. 298
Similarly obtain d0 for a leading failure. A full 299
rotation gives Pd1 + Nd0 = 0. The corresponding 300
changes in C are −N and P, so f − (d0/P)C is 301
constant around each circle. 302
For linear weights, rotate a leading slot of a 303
grade that occurs at least twice. The remaining 304
slots contain both grades. Swapping a pass and a 305
failure anywhere in this tail must leave the rotation 306
increment unchanged. Their coefficients in that 307
increment are successive differences of the original 308
weights. Hence all such differences are equal. The 309
converse follows from C =
∑︁
i(T − i)yi −
(︁P
2
)︁
. 310
The two-slot case is immediate. In (1) only the first 311
two weight vectors are affine. □ 312
What transfers. For different grade counts sup- 313
ply totals separately by count. Each row contributes 314
(
(︁P
2
)︁
+ C)/
(︁T
2
)︁
to F2. This remains true with half 315
credit for ties. The circular argument requires strict 316
ranks (Appendix E). Averaging within-row AUC, 317
C/(PN), equally over mixed rows weights them 318
differently from F2. The reported PPE pairs use 319
yet another weighting. 320
The two arbitrary rankings also coexist in a fully 321
balanced construction where even row subtotals 322
are disclosed (Appendix B). This rules out missing 323
answer coverage as a necessary explanation. 324
4 What would settle the decision? 325
When the scores are available, publishing the mean 326
grade at each rank is sufficient. Equation 1 then 327
recovers every FK. The matrix of weights is tri- 328
angular with nonzero diagonal after reversing the 329
columns, so the full curve also recovers all rank 330
means. Once the answers are scored, neither re- 331
lease needs another model call. 332
4.1 Reading a table with missing budgets 333
Suppose the table gives interval [ls, hs] at each 334
reported size s. For a judge, make one variable 335
xi ∈ [0, 1] for each rank. Impose 336
ls ≤ wsx ≤ hs 337
and minimize and maximize wKx at the user’s 338
budget. Call these two numbers Lj, Uj for judge j. 339
4
The largest loss, relative to another judge, that the
340
intervals allow for choosing j is
341
ρj = max{0, max
i̸=j
Ui − Lj}.
342
If Lj beats every competing upper bound, the
343
choice is certain. If ρj is below the user’s toler-
344
ance, the choice is safe to that tolerance. Otherwise
345
request more information. Overlapping bounds
346
need not imply a real ambiguity. Additional con-
347
straints shared across judges can narrow them. Two
348
feasible completions with different winners, as in
349
Figure 1, establish ambiguity directly.
350
Use half a unit in the last place for exact means
351
rounded to nearest. A table computed by ran-
352
dom replays needs additional simultaneous error
353
allowances. On any event on which the input in-
354
tervals cover, all conclusions hold together. This
355
calculation concerns the given prompts. It cannot
356
remove uncertainty about future ones.
357
What the reader can check. A linear combina-
358
tion of the reported rows approximates the target
359
weights. The residual on each rank contributes
360
at most its positive part to an upper bound since
361
0 ≤ xi ≤ 1. Use the upper endpoint for posi-
362
tive coefficients and the lower for negative ones.
363
Reversing signs gives a lower bound. The tool
364
supplies rational coefficients so that a reader can
365
check both bounds without a solver. It suppresses
366
decisions for inconsistent inputs.
367
4.2 Which columns should a lab print?
368
Suppose a publisher knows only the pool size when
369
choosing the layout. Give readers the pass rate F1
370
and m more accuracies, rounded to two decimal
371
places in percent. We seek the smallest worst abso-
372
lute error across all budgets and all possible tables.
373
The cost here is the number of printed columns.
374
Theorem 2 (cost of uncertainty). If the optimal
375
worst error at a budget is B, choosing the highest
376
estimate loses at most 2B. For even pool sizes, no
377
deterministic reader can improve this worst-case
378
guarantee, even on common binary pools with half
379
the slots passing. Appendix F gives the exact error
380
formula, matching examples and the randomized
381
guarantee.
382
Theorem 3 (column count). To guarantee ab-
383
solute error at most 0.05 pp for every K requires
384
exactly eleven rounded values at T = 64 and ten
385
at T = 32. For 64 the unique best eleven locations
386
T m Error (pp) Worst K
32 5 1.581763 32
32 9 0.053711 4
32 10 0.022237 7
64 10 0.050428 9
64 11 0.030805 5
Table 1: Exact minimax designs for rounded accuracies
given F1. Worst absolute errors are rounded up. Each
displayed size has a unique best fixed grid.
are 387
2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63. 388
For 32 the best five are 2, 5, 10, 20, 30. 389
Table 1 gives the certified errors. A reader taking 390
the best estimate on the eleven-column grid loses 391
at most 0.062 pp at any desired budget. The grid 392
omits 64 itself. Its last report nearly isolates rank 393
one, and adjacent observations help remove the 394
contribution of rank two. 395
The contrast with Figure 1 is instructive. At 396
width 32 the first sixteen columns can hide a loss 397
exceeding two points. Ten well-placed columns 398
plus the pass rate protect every budget to less than 399
0.05 pp in decision loss. This guarantee is worst- 400
case. On a given table with clear margins, many 401
fewer may suffice. 402
How we verify the optimum. For exact reports, 403
moving an observation toward a missing budget 404
without crossing another observation cannot hurt 405
recovery there. The analogous claim is false with 406
rounding. Our proof uses the exact result to lower- 407
bound whole ranges of choices and adds a pertur- 408
bation valid throughout each range. Appendix G 409
proves the ordering lemma and describes the finite 410
certificates. Arithmetic verification relies on that 411
lemma. 412
5 When the choice actually changes 413
5.1 How often do opponents matter? 414
The GPQA construction uses the reward scores 415
to choose opponents. Under independent uniform 416
draws from the distinct legal assignments on each 417
row, the released runner-up strictly overtakes the 418
leader about 1.4 times per million. Convolving 419
the row differences and summing over rivals gives 420
an upper bound of 1.514 per million for any strict 421
overtake. The same panel can thus support arbitrary 422
rankings and a highly predictable random winner. 423
Could a change in opponents affect answers on 424
other questions? We choose a judge on four fifths 425
5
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
Figure 2: Observed decisions. (A) Different judges lead at two, three and eight candidates on IFEval. (B) On M1,
averaging AUC within questions favors Skywork. Weighting by the frequency of mixed pairs slightly favors the
Qwen process reward model (PRM) at two. (C) Selecting by F32 instead of AUC on the same historical reads. Bars
are paired 95% bootstrap intervals. The comparison is exploratory.
of the prompts and measure its best-of-32 accuracy
426
on the remaining fifth. Over twenty five-fold par-
427
titions of PPE’s IFEval, two independent random
428
tests choose different judges 25.59% of the time.
429
On 6.91% of held-out rows one judge succeeds and
430
the other fails. Improvements and harms largely off-
431
set. Replacing one random test by its exact average
432
increases accuracy from 64.45% to 64.77%. On
433
three of five tasks we observe no winner changes.
434
Resampling selection prompts at the released
435
pairing gives 16.91% grade disagreement on IFE-
436
val. Both sources of variation can act on the same
437
near-tie. When we vary both independently, 27.64
438
of the 30.05 points of winner disagreement at-
439
tributed to changing opponents at fixed resampled
440
prompts come from interaction with the prompt
441
draw. Averaging instead of drawing opponents
442
gains only 0.018 pp under this law (Appendix C).
443
5.2 Does the pair winner transfer to larger
444
pools?
445
We examined 589 within-panel judge pairs across
446
16 panels from PPE, AceMath, RewardBench 2 and
447
an archive of verifier scores (Appendix J). Of these,
448
525 maintain a weak order at all budgets from two
449
up. Only two of the 64 crossing pairs lead by at
450
least one point in both directions. No reversal clears
451
a 95% prompt bootstrap band simultaneous over
452
judges and budgets within its panel. The panels
453
share judges and form a convenience sample.
454
Figure 2 shows how a small early lead can con-
455
ceal a large later loss. On the 510 complete rows of
456
PPE IFEval, the F2 leader trails by 4.71 pp at 32.
457
Restoring the two error rows with the release fill
458
gives 4.49 pp. Adding three competitors eliminates
459
the loss. On a four-task prediction exercise, we pre-
460
dicted loss below one point on each task. GaoKao 461
violated it with up to 1.52 pp. 462
Changing only the summary. An exploratory 463
split of a 1,000-question MATH panel (M1) gives 464
an example with a consequence on other questions. 465
For the same scored answers and a cap of 1,536 466
scalar reads per judge, choosing by within-question 467
AUC yields 60.66% held-out accuracy. Choosing 468
by F2 yields 61.87% and by F32 yields 63.88%. 469
Thus 1.21 of the 3.22 pp gain is available by chang- 470
ing the weighting of pairs alone. The paired 95% 471
interval on the total gain is [1.43, 4.92] pp. On a 472
second panel (M7) it is only 0.27 pp [−0.50, 1.48]. 473
These intervals do not adjust for choosing the exam- 474
ples. On M1 the apparent preference for Skywork 475
at two depends on how we count pairs. Among 476
the 739 questions with both grades, Skywork leads 477
PRM on mean AUC by 1.02 pp, with a 95% interval 478
spanning zero. Weighting by mixed-pair frequency 479
puts PRM ahead by 0.09 pp at two, growing to 5.46 480
pp at 32. We predicted the direction of growth on 481
both MATH panels before revealing later budgets. 482
An earlier prespecified trial at a smaller cap found 483
no gain from direct evaluation (Appendix L). 484
A prospective test on translation. We locked the 485
same comparison on an additional year of human 486
evaluations from WMT22 (Freitag et al., 2022). 487
The task we introduce is to choose one of six 488
reference-free metrics to select a translation with no 489
weighted errors. On 2,546 historical segments the 490
two rules use identical scores from 13–15 systems. 491
Both choose UniTE-src in every language direction. 492
Their difference on the 1,958 held-out segments is 493
therefore exactly zero. The assessment winner nev- 494
ertheless differs from the historical choice in two 495
6
directions, by 2.46 and 1.49 pp at full budget. The
496
simultaneous 95% half-width is 7.34 pp. Changing
497
the evaluation objective would not have resolved
498
this transfer problem.
499
6 What a reader can certify
500
6.1 Two tables already in print
501
Our targeted screen found two recent preprints giv-
502
ing usable finite-pool expectations. Common al-
503
ternatives include sampled replays, plots without
504
numerical tolerances and pass@K for a generator.
505
These require different inputs or measure a differ-
506
ent quantity. We allow one unit of the last printed
507
place in either direction in both audits.
508
Choosing a rubric. Abdaljalil et al. (2026, Ta-
509
ble 8) compare Lenient, Moderate and Strict rubrics
510
on 20 prompts with 256 responses each. The
511
columns labeled Predicted integrate subset draws
512
and score ties. Moderate wins at two, Strict from
513
four onward at the eight displayed powers of two.
514
We allow 0.01 quality point of error on a 0–100
515
scale and receive no F1.
516
Strict must win at every size from six to 256.
517
At six, for example, Strict scores at least 29.8149
518
and Moderate at most 29.7977. The independent
519
intervals settle 245 of 247 missing decisions. An-
520
other table reports how frequently candidates tie at
521
the top. At least half the prompts have 125 or more
522
top ties under Moderate. Combining that constraint
523
with the five possible score levels proves that Strict
524
also wins at five (Appendix H).
525
At three our tool leaves the choice open. We
526
give two explicit panels of the stated dimensions,
527
common grades, tie sizes and reported frequency
528
statistics that reproduce the 24 printed expecta-
529
tions to the stated precision and have different win-
530
ners. Here the ambiguity is unavoidable. The re-
531
sult applies to these finite expectations, not future
532
prompts.
533
Changing an instruction. Wang et al. (2026, Ta-
534
ble 7) report 15 changes in selection accuracy on
535
64-slot pools at K = 4, 16, 64. The change in
536
grade at a rank lies in [−1, 1] and is zero on aver-
537
age over ranks. Only 22 of 900 missing signs are
538
certified. For Sky-Qwen3 on Algorithm the loss
539
at 16 is 4.22 pp. Losses at 15 and 17 must exceed
540
0.96 and 1.16 pp respectively. At 32 the bounds
541
span both signs. Here we make no claim about how
542
many of the unresolved signs truly can reverse.
543
Panel First Powers Even Design Ten
M1 7 20 25 28 31
M7 7 20 25 29 31
L-G 10 31 28 31 31
L-M 8 23 26 30 31
Table 2: Decisions certified within 0.1 pp of optimal on
masked tables, out of 31 including displayed columns.
The first four grids use five columns each. All receive
the pass fraction. The last uses ten.
2 5 10 15 20 25 30
Candidates (K)
0
1
2
3
Loss
bound
(pp)
Powers of two
Design
Figure 3: Largest compatible loss bound on M1. Marks
at the bottom indicate displayed sizes. The actual losses
of both recommendations and of interpolation were
zero.
6.2 Would a different table help? 544
MATH. We specified a test of short reports be- 545
fore joining new panels from an existing archive 546
(Borobia et al., 2026b,a,c). M1 and M7 have 1,000 547
and 733 separate questions, 32 answers generated 548
by Qwen2.5-1.5B-Instruct and Qwen2.5-Math-7B 549
respectively, and four and two judges. The two 550
fields share a Qwen process reward model and a 551
Skywork 8B judge. Two smaller Llama panels 552
reuse earlier GSM8K and MATH questions. We 553
knew prior source results. We locked decisions 554
from powers of two before opening omitted bud- 555
gets. The grid comparison was prespecified, its 556
optimality established later. 557
Changing (2, 4, 8, 16, 32) to (2, 5, 10, 20, 30) 558
certifies more decisions on both new MATH panels, 559
also within each half separately (Table 2). At 25 560
on M1 the original table leaves open a loss up to 561
3.25 pp. The new one certifies a winner (Figure 3). 562
At three the original gives a smaller bound. 563
Translation. The prespecified replication on 564
WMT22 failed. With three reported sizes, the de- 565
signed grids lower the largest bound from 64.36 566
to 11.02 pp compared with (2, 4, 8). Both certify 567
just the nine printed decisions out of 39. Neither 568
certifies a single omitted choice within 0.1 pp. The 569
same holds for two alternative grids including the 570
7
endpoint.
571
Interpolation already chose correctly. Linear
572
and log-linear interpolation, extending the final
573
value as a constant, picked a winner at every bud-
574
get on all these panels. In fact, forcing a decision
575
on an uninformative report can hurt. With only
576
F1, F2 on WMT22, every metric’s full-budget in-
577
terval is [0, 1]. Our prespecified rule minimizes ρj,
578
resolving ties alphabetically. On Chinese to En-
579
glish this picks COMET-QE at 14, losing 7.79 pp
580
against COMETKiwi. Keeping the leader at two
581
loses nothing. Here the certificate told us exactly
582
when the recommendation carried no guarantee.
583
How much uncertainty is left? On the origi-
584
nal 120 judge–panel profiles the median largest
585
half-width from rounded powers of two is 3.94 pp.
586
Only eight exceed the corresponding simultaneous
587
band for variation across prompts within that panel.
588
Assuming mean grades fall with rank can tighten
589
bounds, but only 16 of the 120 profiles are mono-
590
tone. Appendix I quantifies this sensitivity.
591
7 Related work
592
Pairwise tests can predict reranking performance
593
(Zhou et al., 2025; Malik et al., 2026), and their
594
limitations are well documented (Wen et al., 2025).
595
Dorner et al. (2026) relate selection from fresh
596
draws to a full ROC curve and give opposite limits
597
compatible with close early observations. Viola
598
(2026) bounds decision regret at fixed evaluator
599
agreement, including PPE. Wang et al. (2026) re-
600
late F2 to pair accuracy and study prompt changes.
601
Our question concerns all indexed totals on fixed, fi-
602
nite pools, including which decisions remain open
603
when the reader also knows the exact empirical
604
score distribution by grade.
605
Arbitrary rankings under different voting rules
606
have a long history (Saari, 1986). Here we rank
607
evaluators, each of which orders answers. The
608
circular argument relates to source-to-sink moves
609
(Pretzel, 1986; Develin et al., 2016). Sampled rec-
610
ommender metrics can reverse orderings (Krichene
611
and Rendle, 2020). Related extrapolation problems
612
for pass@K use polynomial approximation and bi-
613
nomial mixtures (Dewasurendra, 2026; Singh and
614
Singh, 2026). We build on optimal recovery (Et-
615
tehad and Foucart, 2021) to select and audit noisy
616
observations of finite rank means.
617
8 Conclusion 618
Specify who each answer faces. When choosing a 619
judge for a known pool size, release the expected 620
grade at that size. For reuse, publish the mean 621
grade at each rank, tie policy and uncertainty over 622
prompts. Readers of a shorter table can ask what 623
all compatible scores imply. Our evidence supports 624
acting on a tight guarantee and treating a wide one 625
as a reason to ask for the missing measurement. 626
Limitations 627
Our constructions permit arbitrary scalar orders. 628
The extreme score movements and the score-aware 629
pairing demonstrate logical possibilities. They pro- 630
vide no estimate of manipulation or typical model 631
changes. The target assumes fixed scores inde- 632
pendent of the competing set and uniform subsets 633
without replacement. Joint judges, majority voting, 634
fresh generations and changes in prompt distribu- 635
tion are outside the guarantee. 636
The optimal grids count columns at fixed preci- 637
sion and allow arbitrarily many prompts. A short 638
table is useful for readers with only published sum- 639
maries. Releasing a machine-readable curve is 640
simpler when feasible. The two published audits 641
depend on the stated interpretation of the printed 642
values. Their applicability to other tables is un- 643
known. 644
The empirical panels reuse related public model 645
families and graders. Scoring errors, grading con- 646
ventions, unobserved truncation, duplicate answers 647
and limited coverage can affect small gaps. The 648
masked analyses use existing public data. We can- 649
not rule out training overlap. Bootstrap intervals 650
are approximate, particularly for discontinuous se- 651
lection. No population prevalence follows from 652
this collection. 653
References 654
Samir Abdaljalil, Erchin Serpedin, and Hasan Kur- 655
ban. 2026. Best-of-N selection with discrete 656
judges: Exact analysis and rubric design. Preprint, 657
arXiv:2612.10757. Preprint, version 1. Appendix J.6, 658
Tables 7 and 8. 659
Allen Institute for AI. 2025a. reward-bench-2-results. 660
Hugging Face dataset, revision b19c703. 661
Allen Institute for AI. 2025b. RewardBench 2 Evalua- 662
tion Dataset. Hugging Face dataset, revision 7ff0885. 663
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten 664
Bosma, Henryk Michalewski, David Dohan, Ellen 665
8
Jiang, Carrie Cai, Michael Terry, Quoc Le, and
666
Charles Sutton. 2021. Program Synthesis with Large
667
Language Models. arXiv:2108.07732.
668
Hector Borobia, Elies Seguí-Mas, and Guillermina
669
Tormo-Carbó. 2026a. Quantized reward-model veri-
670
fiers in Best-of-N: candidate pools and verifier scores.
671
Hugging Face dataset, revision eaa2378.
672
Hector Borobia, Elies Seguí-Mas, and Guillermina
673
Tormo-Carbó. 2026b. Quantized reward-model ver-
674
ifiers in Best-of-N mathematical answer selection:
675
accuracy, memory and value retention. Manuscript
676
submitted to Neurocomputing.
677
Hector Borobia, Elies Seguí-Mas, and Guillermina
678
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code,
679
analysis plans and analysis scripts. GitHub reposi-
680
tory, tag v1.0-submission.
681
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian,
682
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias
683
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro
684
Nakano, Christopher Hesse, and John Schulman.
685
2021. Training Verifiers to Solve Math Word Prob-
686
lems. arXiv:2110.14168.
687
Mike Develin, Matthew Macauley, and Victor Reiner.
688
2016. Toric partial orders. Transactions of the Amer-
689
ican Mathematical Society, 368(4):2263–2287.
690
Pahan Dewasurendra. 2026. Extrapolation Is an As-
691
sumption: Sharp Limits for Pass@k Forecasting.
692
Preprint, July 24.
693
Florian E. Dorner, Yatong Chen, André F. Cruz, and
694
Fanny Yang. 2026. ROC-n-reroll: How verifier im-
695
perfection affects test-time scaling. In International
696
Conference on Learning Representations.
697
Mahmood Ettehad and Simon Foucart. 2021. Instances
698
of Computational Optimal Recovery: Dealing with
699
Observation Errors. SIAM/ASA Journal on Uncer-
700
tainty Quantification, 9(4):1438–1456.
701
Markus Freitag, Ricardo Rei, Nitika Mathur, Chi-kiu Lo,
702
Craig Stewart, Eleftherios Avramidis, Tom Kocmi,
703
George Foster, Alon Lavie, and André F. T. Martins.
704
2022. Results of WMT22 metrics shared task: Stop
705
using BLEU – neural metrics are better and more
706
robust. In Proceedings of the Seventh Conference
707
on Machine Translation (WMT), pages 46–68, Abu
708
Dhabi, United Arab Emirates (Hybrid). Association
709
for Computational Linguistics.
710
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang,
711
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua
712
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How
713
to Evaluate Reward Models for RLHF. In Interna-
714
tional Conference on Learning Representations.
715
Ira Gessel and Gérard Viennot. 1985. Binomial deter-
716
minants, paths, and hook length formulae. Advances
717
in Mathematics, 58(3):300–321.
718
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and 719
Maolin Wang. 2026. Whether or Where? Tail Cal- 720
ibration Signals Finite-Budget Reward Hacking in 721
Best-of-N Selection. arXiv:2610.34375. 722
Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, 723
Zhen Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie 724
Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan 725
Liu, and Maosong Sun. 2024. OlympiadBench: A 726
Challenging Benchmark for Promoting AGI with 727
Olympiad-Level Bilingual Multimodal Scientific 728
Problems. In Proceedings of the 62nd Annual Meet- 729
ing of the Association for Computational Linguistics 730
(Volume 1: Long Papers), pages 3828–3850. 731
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul 732
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja- 733
cob Steinhardt. 2021. Measuring Mathematical Prob- 734
lem Solving With the MATH Dataset. In Proceedings 735
of the Neural Information Processing Systems Track 736
on Datasets and Benchmarks, volume 1. 737
Arian Hosseini, Xingdi Yuan, Nikolay Malkin, Aaron 738
Courville, Alessandro Sordoni, and Rishabh Agar- 739
wal. 2024. V-STaR: Training verifiers for self- 740
taught reasoners. In First Conference on Language 741
Modeling. Also available as arXiv:2402.06457, 742
doi:10.48550/arXiv.2402.06457. 743
Kevin Jamieson and Ameet Talwalkar. 2016. Non- 744
stochastic Best Arm Identification and Hyperparame- 745
ter Optimization. In Proceedings of the 19th Interna- 746
tional Conference on Artificial Intelligence and Statis- 747
tics, volume 51 of Proceedings of Machine Learning 748
Research, pages 240–248. 749
Zohar Karnin, Tomer Koren, and Oren Somekh. 2013. 750
Almost Optimal Exploration in Multi-Armed Bandits. 751
In Proceedings of the 30th International Conference 752
on Machine Learning, volume 28 of Proceedings of 753
Machine Learning Research, pages 1238–1246. 754
Walid Krichene and Steffen Rendle. 2020. On Sampled 755
Metrics for Item Recommendation. In Proceedings 756
of the 26th ACM SIGKDD International Conference 757
on Knowledge Discovery and Data Mining, pages 758
1748–1757. 759
Aitor Lewkowycz, Anders Andreassen, David Dohan, 760
Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, 761
Ambrose Slone, Cem Anil, Imanol Schlag, Theo 762
Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy 763
Gur-Ari, and Vedant Misra. 2022. Solving Quantita- 764
tive Reasoning Problems with Language Models. In 765
Advances in Neural Information Processing Systems, 766
volume 35. 767
Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai 768
Fan. 2024. MARIO: MAth Reasoning with code 769
Interpreter Output – A Reproducible Pipeline. In 770
Findings of the Association for Computational Lin- 771
guistics: ACL 2024, pages 905–924. 772
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji- 773
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang 774
9
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork-
775
Reward-V2: Scaling Preference Data Curation via
776
Human-AI Synergy. In International Conference on
777
Learning Representations.
778
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and
779
Lingming Zhang. 2023. Is Your Code Generated
780
by ChatGPT Really Correct? Rigorous Evaluation
781
of Large Language Models for Code Generation. In
782
Advances in Neural Information Processing Systems,
783
volume 36.
784
LMArena. 2024. ppe-result-data. Hugging Face dataset,
785
revision e12638f.
786
LMArena. 2026. PPE: Scoring implementation.
787
GitHub repository, revision d10a92f.
788
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob
789
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and
790
Nathan Lambert. 2026. RewardBench 2: Advancing
791
Reward Model Evaluation. In International Confer-
792
ence on Learning Representations.
793
Albert W. Marshall, Ingram Olkin, and Barry C. Arnold.
794
2011. Inequalities: Theory of Majorization and Its
795
Applications, second edition. Springer.
796
Duy M. H. Nguyen, Archiki Prasad, Elias Stengel-Eskin,
797
and Mohit Bansal. 2025. LASeR: Learning to adap-
798
tively select reward models with multi-arm bandits.
799
In Advances in Neural Information Processing Sys-
800
tems, volume 38.
801
NVIDIA. 2025. AceMath-RewardBench. Hugging
802
Face dataset, revision 4dcc58e.
803
Oliver Pretzel. 1986. On reorienting graphs by pushing
804
down maximal vertices. Order, 3(2):135–153.
805
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack-
806
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju-
807
lian Michael, and Samuel R. Bowman. 2024. GPQA:
808
A Graduate-Level Google-Proof Q&A Benchmark.
809
In First Conference on Language Modeling.
810
Donald G. Saari. 1986. Symmetry, voting, and social
811
choice. Discussion Paper 712, Northwestern Univer-
812
sity.
813
Pranav Singh and Prashant Singh. 2026. What
814
Fixed-Rollout pass@k Evaluations Can Identify.
815
arXiv:2609.09245.
816
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.2-
817
1B. Hugging Face model card, revision b755d39.
818
Skywork AI. 2025b. Skywork-Reward-V2-Qwen3-
819
1.7B. Hugging Face model card, revision e51ea3e.
820
Yuhe Sui and Yingzhi Tang. 2026. Certify the Decision,
821
Not Every Score: Exact Top-k Selection from Few
822
Evaluations. arXiv:2610.14996.
823
Michele Viola. 2026. Ninety-Six Percent Correct: What
824
an Evaluator’s Agreement with Reality Guarantees
825
About Decision Regret. arXiv:2611.41627.
826
Xiaoyang Wang, Tianrui Wang, and Christo- 827
pher C. Yang. 2026. The Harm Audits Can’t 828
See: How Reward-Model Bias Reaches Users. 829
arXiv:2612.02240. 830
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, 831
Abhranil Chandra, Shiguang Guo, Weiming Ren, 832
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max 833
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang 834
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More 835
Robust and Challenging Multi-Task Language Un- 836
derstanding Benchmark. In Advances in Neural In- 837
formation Processing Systems, volume 37. 838
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu, 839
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and 840
Le Sun. 2025. Rethinking Reward Model Evaluation: 841
Are We Barking up the Wrong Tree? In International 842
Conference on Learning Representations. 843
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng 844
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong, 845
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui, 846
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com- 847
prehensively Benchmarking Reward Models in LLM 848
Alignment. In International Conference on Learning 849
Representations. 850
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha 851
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and 852
Le Hou. 2023. Instruction-Following Evaluation for 853
Large Language Models. arXiv:2311.07911. 854
A Checking the two rankings 855
Original test. We pin the PPE result archive and 856
board (LMArena, 2024, 2026). Align question and 857
generator keys, verify identical grade vectors and 858
displayed pairs across models and check agreement 859
of all files with answer text. Exclude the verbosity 860
control. As in the source scorer replace each error 861
by the minimum valid value in its model file. This 862
affects four cells. For every allowable assignment 863
count passing wins using the right-hand tie rule. 864
The original assignments reproduce the board. 865
For each row form the sorted set of joint credit 866
vectors. A vector contains the 13 models’ inte- 867
ger wins, zero to five each. Distinct assignments 868
giving the same vector are interchangeable for ex- 869
istence. Across rows there are 5,769 such vectors 870
after within-row deduplication. Sort the rows lexi- 871
cographically by these sets. The 32,862-byte proof 872
supplies the ordinals of the base and optional alter- 873
native vector in each row for each leader. Check 874
the base differences, then subtract the two vectors 875
on each switch row. The difference must benefit 876
one rival by one against every other model. Verify 877
the counts and the upper bound described in the 878
text. No integer optimizer is required. 879
10
How large a change? In a separate cost calcula-
880
tion, overtaking the released leader with the runner-
881
up requires rematching at least 19 rows. Reversing
882
the full order takes 169. Resolve the released tie
883
by fixed priority before reversing. With the same
884
score access, one could instead drop 12 or 93 rows,
885
respectively, or replace 5 or 43 rows with second
886
copies of retained rows. Only rematching leaves
887
exposure intact. These are different interventions.
888
The number of changed rows alone does not put
889
them on equal footing. Giving half credit for ties
890
on the original test permits a sharp guaranteed first-
891
place lead of 267/5120, about 5.21 pp, across all
892
orders.
893
Score exchanges. Freeze the 4,330 distinct
894
slots used by original comparisons, all repeated
895
whitespace-normalized prompt and answer pairs
896
and all rows with any score error, 4,445 slots in the
897
union. For each model enumerate pairs of eligible
898
unique extrema. Require equal pass counts and
899
equal grades of the exchanged slots. A swap must
900
place the high score strictly above the other row’s
901
maximum and the low one below the first row’s
902
minimum. It must change one row’s expected top
903
grade by a full unit and the other’s by zero. We
904
verify both possible display sides on every edge.
905
All tie blocks and unedited scores remain fixed.
906
Sort by increasing absolute difference of ex-
907
changed scores and then by row and slot indices.
908
Take disjoint pairs greedily for each sign separately.
909
Recheck simultaneous exchanges and the score
910
multiset by pass count and grade, and integrate
911
top ties with rational arithmetic. With the added
912
constraint of a common generator within each ex-
913
change we still obtain every order by setting the
914
integer parts to 210, . . . , 221, 231. The minimum
915
lead is 1.79 pp. The unrestricted generator proce-
916
dure also gives a common range of integer parts
917
286 through 308 on IFEval. The same sufficient cri-
918
terion falls short on MATH, MBPP+ and MMLU-
919
Pro. We make the joint empirical claim only on
920
GPQA.
921
A lower bound on exchanges. Among same-
922
grade swaps with an integer net change in each
923
judge’s total, 43 is necessary for guaranteeing a
924
five-point first-place gap for every permutation. A
925
swap moves one score up and another down, so the
926
total can move by at most one unit. Index judges
927
from zero in lexicographic archive order. Consider
928
the order from last to first 929
1, 9, 3, 2, 12, 11, 10, 6, 5, 4, 7, 0, 8. 930
Keep the bottom at its original total and increase 931
strictly by the least possible amount retaining each 932
next judge’s original fractional part. Require a final 933
jump of at least 25.6. This forces the top judge to 934
improve by 85 units. With at most q exchanges per 935
judge, the bottom could fall by q and the top rise by 936
q, so 2q ≥ 85. The integer restriction is important. 937
The tail gaps need only be positive. 938
The sixteen-column test. Use the same eligible 939
exchanges, with both signs allowed. A mixed- 940
integer program selects disjoint row pairs for a 941
target change while keeping every rounded mean 942
fixed. The candidate exchanges induce linear 943
changes in the mean grade at each rank. We store 944
only ordinals of those effects among sorted groups 945
of eligible swaps, with a second index inside a 946
group. Verification uses no optimization. Recon- 947
struct each exchange, check disjointness, check the 948
pair invariants separately by sign and recompute 949
(1) exactly on every resulting column. Round each 950
percentage to nearest with ties to even. The differ- 951
ences in Figure 1 are computed before rounding. 952
Completion A uses ten and eight exchanges, B uses 953
21 and 36. The proof requires feasibility alone. No 954
minimality or probability claim is attached to these 955
particular counts. 956
B A balanced example for any number of 957
judges 958
For J ≥ 2 judges use J −1 pairs of rows, each with 959
p = J + 1 slots of each grade. The following syn- 960
thetic construction permits an arbitrary common- 961
test order and an independent order holding simul- 962
taneously at all budgets 3, . . . , 2p. It preserves 963
even the total for each matching on each individual 964
row and each judge’s pooled score distribution by 965
grade. 966
Index both grades by 1, . . . , p. On the first 967
row of each pair give judge j grade sequence 968
1 0p−11p−10, passing slot j first and failing slot 969
j last. A perfect matching scores one win if it 970
matches j to j, two otherwise. To break exactly a 971
desired subset of the first J diagonals, cycle those 972
indices with the spare index p. Give each judge any 973
number from zero to J − 1 of extra wins, indepen- 974
dently. This realizes the requested test order. Give 975
all judges identical orders on the companion rows, 976
with grade sequence (10)p. 977
11
Move the first 10 of a focal row to the end. Its
978
two changes cancel in every matching since the
979
moved slots have equal degree. Move the compan-
980
ion’s last 10 to its beginning. The companion’s
981
grade sequence is unchanged. Use scores 3 and 2
982
on the focal prefix, −1 and −2 on the companion
983
suffix, all others distinct within (0, 1). Exchanging
984
the two passing scores and the two failing scores
985
implements the moves and preserves the pooled
986
distributions.
987
With wi = wKi the focal row loses
988
w1 − wp−1 − wp + w2p−2 > 0
989
for each K ≥ 3. Compare the first p−2 successive
990
drops to the p − 2 drops starting at p. They de-
991
crease weakly, with a strict initial drop. All judges
992
start with identical grade sequences. Giving them
993
distinct counts of moves sets the second order inde-
994
pendently of the first. This example concerns row
995
totals. Individual wins on every edge would reveal
996
how many failures precede each pass and fix the
997
entire grade sequence.
998
C Randomization and new prompts
999
For the random GPQA calculation retain multi-
1000
plicities of distinct legal assignments, even if they
1001
lead to identical win counts. Each row contributes
1002
the distribution of an integer difference in [−5, 5]
1003
for the specified pair of models. Convolve across
1004
rows and sum the probabilities of strictly positive
1005
differences against the released leader. Summing
1006
these tail probabilities across rivals gives the union
1007
bound. Uniformity is a sensitivity law conditional
1008
on the reported occurrences.
1009
Group equal prompts after whitespace normal-
1010
ization. Every split holds out all generators of each
1011
test prompt. Keep the same shuffled partitions and
1012
all the same models across methods. Break selec-
1013
tion ties by model identifier. Draw 1,024 common
1014
independent pairing files per task, compare all dis-
1015
tinct draws and average over folds weighted by
1016
held-out row count. Consider equal winner iden-
1017
tities to agree. For different winners average cor-
1018
rectness disagreement over independent uniform
1019
choices among tied top responses. For the prompt
1020
control resample selection clusters with replace-
1021
ment at fixed released opponents. These compar-
1022
isons are exploratory. Repeated folds reuse ques-
1023
tions.
1024
For a second analysis take two independent boot-
1025
strap draws of the selection prompts and two inde-
1026
pendent draws of the entire opponent file. Evaluate
1027
all four combinations. Copies of a prompt in a 1028
bootstrap draw reuse its file. Let DP , DO, D de- 1029
note the probabilities of different winners when 1030
changing just the prompt draw, just the opponent 1031
file, or both respectively. The interaction on this 1032
disagreement scale is DP + DO − D. This fol- 1033
lows by encoding the winner as a unit coordinate 1034
vector and using half the squared distance between 1035
independent copies as the disagreement indicator. 1036
The variance decomposition for two independent 1037
inputs leaves the interaction in both single-input 1038
resampling effects. Estimate with 16 independent 1039
batches of 128 draws per fold. On IFEval the three 1040
estimates are 65.61, 30.05 and 68.02 percent. This 1041
comparison resamples prompts even when evaluat- 1042
ing the opponent effect. The earlier 25.59% keeps 1043
the original selection sample. 1044
D Translation controls 1045
Use the WMT22 MQM segment scores (Freitag 1046
et al., 2022). Eligibility requires all metrics and 1047
grades for every retained machine output. Ex- 1048
clude references and the English–German outlier 1049
excluded by the archive. Keep duplicate slots and 1050
constant-grade segments. All six metrics score 1051
translations without a reference. The roster is 1052
COMETKiwi, COMET-QE, MATESE-QE, MS- 1053
COMET-QE-22, REUSE and UniTE-src. 1054
Group documents and equal normalized sources 1055
across directions before a deterministic hash split. 1056
Exclude components linked by source to later 1057
WMT years previously studied. The final split has 1058
201 history and 195 assessment components. We 1059
knew results from other years. Freeze the historical 1060
choices and three-column designs before creating 1061
the short tables on the assessment panel. Give each 1062
procedure its own rounded columns and the exact 1063
pass rate. Lock recommendations before revealing 1064
omitted values. Check actual outcomes against the 1065
intervals. A second implementation reconstructed 1066
all 252 curve cells and all fifteen table audits. 1067
Historical decisions use 164,484 metric reads 1068
across mixed segments. A homogeneous segment 1069
has known grade under any selection. Average seg- 1070
ments equally per direction and directions equally 1071
for the primary contrast. Bootstrap the linked as- 1072
sessment components jointly with 20,000 draws, 1073
centering the pairwise differences at the sample 1074
values and taking the 95th percentile of the max- 1075
imum absolute deviation across metrics, budgets 1076
and directions. On assessment, UniTE-src leads in 1077
12
English–German and COMETKiwi in the other di-
1078
rections. All three leaders persist from two through
1079
the full pool.
1080
The grids at widths 13, 15 and 14 are (2, 6, 12),
1081
(2, 7, 14) and (2, 6, 13). Choose these by com-
1082
paring recovery bounds on all triples containing
1083
two. The alternative evenly spaced grid includ-
1084
ing endpoints gives worst loss bound 15.62 pp, and
1085
(2, 4, T) gives 22.86 pp. The reporting test required
1086
both a lower maximum bound and an increase in
1087
certified choices, with no direction losing more
1088
than one. The historical choice test required a gain
1089
of at least one point with positive lower interval
1090
endpoint. Both failed.
1091
E Examples and the observation model
1092
How large can the ambiguity get? Read the two
1093
hexadecimal integers
1094
8D707E905E5B845E
1095
87607EA05ED7814F
1096
as 64-bit strings, most significant bit first. For each
1097
string y, write r for its left rotation by eight slots.
1098
Make two questions. Judge A’s grade orders are
1099
y, 1 − r and judge B’s are r, 1 − y. Every word
1100
has 32 passes. On the first question move the first
1101
eight labeled slots to the bottom, and on the second
1102
move the last eight to the top. Each moved block
1103
contains four passes. The change on every perfect
1104
matching is zero on each question. Each top grade
1105
for A is one and each for B is zero.
1106
For an integer check let ai be the sum of A’s four
1107
bits at position i and
1108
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
1109
Check 5000|dk| <
(︁64
k
)︁
for k = 1, . . . , 16. A’s
1110
accuracy is 1/2 + dk/(4
(︁64
k
)︁
), and B’s is its com-
1111
plement. The maximum departure from half on this
1112
prefix is 0.004988 pp or less. Only the displayed
1113
means are equal at all these budgets.
1114
Many good ranks do not remove the ambiguity.
1115
Take T = 4d and three questions. For each of the
1116
following words replace a bit by d distinct slots of
1117
that grade. The first two words are 1100, 1010. The
1118
third can be either 1001 or 0110. The difference is
1119
a balanced rotation preserving all matching totals.
1120
Mean grades in the four blocks are (1, 1
3, 1
3, 1
3) or
1121
(2
3, 2
3, 2
3, 0). Both are nonincreasing and have AUC
1122
3/4. The full-budget gap is 1/3.
1123
Mixed-grade ties. With two passes scored 5 and 1124
1 and three failures scored 4, 3 and 2, half of the 1125
comparisons are wins for any equal-exposure file. 1126
Tying all five scores gives the same half-credit re- 1127
port. The expected top grade changes from 1 to 2/5. 1128
Tied credits can therefore break the circular-word 1129
lemma. For the constructions we need only the for- 1130
ward fact that a rotation at a tie boundary shifts each 1131
file by the same amount. Moving one complete tied 1132
block is equivalent to moving its members with a 1133
strict internal priority and restoring their ties. Their 1134
internal pair outcomes are unchanged and cancel. 1135
F Recovering a curve and selecting a 1136
judge 1137
Full statement of Theorem 2. Let S be the m 1138
reported locations in addition to the exact F1. Let 1139
each report have absolute error at most e, with 1140
e = 1/20000 for the printed percentages. Take 1141
the supremum over arbitrary mixtures of rows. Let 1142
D = S ∪ {1} and v(c) = wk −
∑︁
s∈D csws. The 1143
minimax error for the whole curve is maxk Bk, 1144
where 1145
Bk = min
c
{︄
1
2∥v(c)∥1 + e
∑︂
s∈S
|cs|
}︄
(2) 1146
= max
z
wkz subject to 1147
∥z∥∞ ≤ 1
2, w1z = 0, |wsz| ≤ e (s ∈ S). 1148
For J ≥ 2 judges with independent permissible 1149
scores on common balanced pools of even width, 1150
the minimax loss relative to choosing the best judge 1151
at k is 2Bk for a deterministic reader and 2(1 − 1152
1/J)Bk in expectation for a randomized one. 1153
Proof. The scalar duality is a specialization of 1154
optimal recovery with noisy information (Ette- 1155
had and Foucart, 2021). Estimate Fk by 1/2 + 1156
∑︁
s∈D cs( ˆ︁
Fs − 1/2). Applying the residual to 1157
x − 1/2 and bounding the report errors gives (2). 1158
Linear program (LP) duality yields the maximum. 1159
The profiles 1
21 ± z have indistinguishable reports 1160
centered at 1/2. For literal rounding, shrink z 1161
slightly toward zero to avoid boundaries. Hence 1162
the error is a supremum under either convention. 1163
Any rational profile is realizable by a finite mix- 1164
ture of binary lists. For these two profiles and even 1165
T, each question can have exactly T/2 passes. Ver- 1166
tices of the box with this sum are binary since two 1167
fractional coordinates can be perturbed in opposite 1168
directions and one is impossible. Clear denomina- 1169
13
tors and rank the same labeled slots strictly. The
1170
lower example can require many questions.
1171
Choosing the largest estimate loses at most 2Bk.
1172
Place the high profile on the judge selected least
1173
often, the low profile on all others. This gives
1174
both lower bounds. A matching randomization
1175
assigns probability proportional to the excess of
1176
each estimate over a threshold chosen so that the
1177
excesses sum to 2Bk (Appendix F). □
1178
The all-half transcript also proves that determin-
1179
istic adaptive requests cannot reduce worst-case
1180
curve error. Follow that transcript, then apply the
1181
lower bound to the resulting grid. This excludes
1182
a publisher who sees the values first and uses the
1183
locations themselves to encode extra information.
1184
If all pair files are also available. The error can
1185
improve, but in the worst case by at most a factor
1186
two beyond free exact F1, F2 for any fixed grid on
1187
balanced binary pools. The sharp formula replaces
1188
the residual norm by a maximum over rotations
1189
(Appendix F). For example, even with every in-
1190
dexed file and rounded powers of two up to 64,
1191
worst-case error at K = 50 exceeds 3.85 pp. The
1192
following table-only results require no pair reports.
1193
Randomization in Theorem 2. Write B = Bk
1194
and let cj estimate judge j within B. If B = 0
1195
choose a maximizer. Otherwise choose τ so that
1196
∑︁
j(cj − τ)+ = 2B, and take pj = (cj −
1197
τ)+/(2B). Against any true best judge i the ex-
1198
pected loss is at most
1199
ci −
∑︁
j pjcj + 2B(1 − pi)
1200
≤ τ −
∑︁
j pjcj + 2B
1201
= 2B(1 −
∑︁
j p2
j ) ≤ 2B(1 − 1/J).
1202
The error on i enters with weight 1 − pi. This
1203
explains the improvement over simply taking the
1204
largest center. On a particular table the randomized
1205
robust rule minimizes over the simplex the maxi-
1206
mum over i of (1 − pi)Ui −
∑︁
j̸=i pjLj. This is
1207
sharp when endpoint choices for different judges
1208
are jointly feasible, and conservative otherwise.
1209
Compatibility with every indexed file. Use a
1210
common even T, P = N = T/2, strict rankings
1211
and a fixed display grid. Include 1, 2 as free exact
1212
reports. The first follows from class counts, the
1213
second from the complete indexed table. Give the
1214
remaining locations tolerance es and set e1 = e2 =
1215
0. Let Rc be rotation by c and define
1216
D = conv{(I − Rc)y},
1217
over all 0 ≤ c < T and balanced binary words. For 1218
difference vector d the exact minimax error is 1219
Bfile
k = 1
2 max
d∈D
wkd subject to 1220
|wsd| ≤ 2es (s ∈ D). (3) 1221
Indeed two admissible arrays have difference in D 1222
by Theorem 1’s proof. Maximize this difference 1223
and divide by two for the midpoint bound. 1224
For attainability, realize any rational mixture us- 1225
ing the two orders y, Rcy on the same slots. Add a 1226
twin with orders 1 − Rcy, 1 − y, a reverse rotation. 1227
This centers the profiles at 1
21 ± d/2. Changes 1228
on any row are constant across assignments. The 1229
constraint w2d = 0 makes these changes cancel 1230
in the aggregate since every question has the same 1231
counts. Both arrays now admit the same all-half nu- 1232
merical table. Rational shrinkage deals with literal 1233
rounding. This also supplies a common two-valued 1234
transcript for the decision lower bound. 1235
To evaluate the LP, put mixture mass λc on ro- 1236
tation c. Write d =
∑︁
c(I − Rc)ac, 0 ≤ aci ≤ λc, 1237
∑︁
i aci = Pλc,
∑︁
c λc = 1. Sufficiency follows 1238
by the fixed-sum vertex argument. In the dual of 1239
(3) replace the norm in (2) by the support function 1240
hD(v), the largest sum of P entries of v − R⊤
c v 1241
maximized over c. The resulting predictor uses 1242
the midpoint of the range of the residual on each 1243
observed circle, averaged over questions, plus the 1244
linear combination of reports. The maximum range 1245
over circles equals hD(v). 1246
For the same exact F1, F2 and other tolerances, 1247
1
2Bk ≤ Bfile
k ≤ Bk. Indeed any table-only witness 1248
z gives a mixture of balanced words with mean 1249
1/2 + z. Use these words and their uniform ro- 1250
tations, whose mean is 1/2. This gives d = z in 1251
(3). At T = 64, k = 50, with powers of two and 1252
free exact F1, F2, the primal and dual certificates 1253
put 100Bfile
k strictly between 3.85904 and 3.85905. 1254
The comparison is for worst-case transcripts. An 1255
actual file need not be ambiguous. 1256
G Verifying the optimal designs 1257
How to prove optimal placement. There are 1258
over 127 billion ten-column choices at 64. We can 1259
reject entire ranges at once. In reverse rank order 1260
W has nonnegative minors (Gessel and Viennot, 1261
1985). This gives an ordering result for exact obser- 1262
vations. Moving a reported budget toward a target 1263
without crossing any other report can only decrease 1264
or preserve the target’s worst error. A proof us- 1265
14
ing the signs of interpolation coefficients and LP
1266
witnesses is in Appendix G.
1267
The result can fail with rounding. Instead con-
1268
sider a range of ordered grids with a common
1269
omitted k in a gap. Move each observation as
1270
close as possible to k within the range. An exact-
1271
observation lower bound b at this closest grid works
1272
throughout the range. To restore rounding, pick a
1273
perturbation h with zero mean, ∥h∥∞ ≤ 1/2 and
1274
|wsh| ≤ e for every possible report in the range.
1275
Then
1276
Bk ≥ (1 − 2∥h∥∞)b + |wkh|.
1277
Indeed, scale the noiseless witness for each grid
1278
and add ±h with matching sign. The result satisfies
1279
all constraints of Theorem 2.
1280
Splitting unresolved ranges recursively gives a
1281
proof with 497 leaves for ten columns and 1,582
1282
for eleven. Rational predictors bound the error
1283
above at every k. All leaves match or exceed this
1284
bound somewhere, with equality confined to the
1285
proposed grid. Two separate programs check the
1286
finite certificates using exact arithmetic conditional
1287
on the following analytic argument.
1288
We give the proof underlying the small certifi-
1289
cates for Theorem 3. In this section columns run
1290
in reverse rank order j = 0, . . . , T − 1. After
1291
positive row scaling, W becomes the upper Pas-
1292
cal matrix Pij =
(︁j
i
)︁
with zero-based row index
1293
i. It is totally nonnegative (Gessel and Viennot,
1294
1985). Indeed P = exp U for the upper shift with
1295
Ui,i+1 = i+1. Every minor of I+U/n is nonnega-
1296
tive since only the ordered matching can contribute.
1297
Apply Cauchy–Binet to (I + U/n)n and pass to
1298
the limit.
1299
A common signed extremizer. Fix reported
1300
rows D, including 1. For any row v, minimize
1301
the norm of v −
∑︁
s∈D csws in ℓ1. There is a min-
1302
imizing choice interpolating v on |D| columns J
1303
with positive determinant. The set of minimizers
1304
is a nonempty compact polytope by full rank. At
1305
an extreme point, if fewer than |D| independent
1306
residual coordinates vanish, perturb the coefficients
1307
along a nonzero direction preserving those zeros.
1308
The objective is locally affine along this line. Both
1309
small displacements would remain optimal, a con-
1310
tradiction.
1311
Write RJ (v) for the residual interpolating on
1312
such a basis, a linear function of v. Put σ(u) =
1313
(−1)|{s∈D:s>u}|. With u and j appended last, 1314
RJ (wu)j =
det W(D,u),(J,j)
det WD,J
. 1315
Thus all σ(u)RJ (wu) have the same weak sign in 1316
each coordinate, determined by sorting j into J. 1317
Choose a minimizing basis J for the sum v = 1318
∑︁
u/
∈D σ(u)wu. Denote the noiseless radius at u 1319
by bu. Duality gives 1320
max
∥z∥∞≤1/2, WDz=0
vz = 1
2∥RJ (v)∥1 1321
= 1
2
∑︂
u/
∈D
∥RJ (wu)∥1 1322
≥
∑︂
u/
∈D
bu. 1323
The reverse inequality follows by maximizing sep- 1324
arately. Hence one witness attains every signed 1325
maximum, allowing zero minors. 1326
Moving a report. Replace s in D by s′ strictly 1327
between s and target k without crossing another 1328
reported row. Use the new common witness z′, 1329
negated if necessary to maximize wkz′. Then wsz′ 1330
has weak sign given by the parity of the new num- 1331
ber of reports strictly between s and k. In the old 1332
minimizing interpolant of wk, Cramer’s rule shows 1333
cs has weak sign given by the old parity, by replac- 1334
ing row s with row k and sorting. To see the sign 1335
directly, sorting D after replacing s with k requires 1336
one interchange per intervening observation. The 1337
denominator determinant is positive, and the sorted 1338
numerator is nonnegative. For z′, the signs at s and 1339
k differ by the parity of the locations between them 1340
in the new grid, by the formula for σ above. As s′ 1341
lies strictly inside that interval, the parities differ 1342
by one. This gives cswsz′ ≤ 0, also when either 1343
factor vanishes. Thus 1344
bk ≥ (wk −
∑︁
d∈D cdwd)z′ = b′
k − cswsz′ ≥ b′
k. 1345
Move the innermost locations first on each 1346
side. The conclusion concerns noiseless re- 1347
ports. With rounding, take T = 15, tar- 1348
get 11 and all other budgets observed except 1349
6. Moving the observation at 5 to 6 in- 1350
creases the radius from 28624961/260988000000 1351
to 34775239/316725500000 at the paper’s toler- 1352
ance. 1353
Certificate format. A node represents ordered 1354
integer locations ai ≤ si ≤ bi with strictly in- 1355
creasing endpoint tuples. Split one coordinate at an 1356
15
integer, propagating order constraints toward ear-
1357
lier or later coordinates. In a leaf, bi < k < ai+1,
1358
with sentinels 1, T + 1. The closest locations are
1359
b1, . . . , bi, ai+1, . . . , am. Store a noiseless witness
1360
at those locations and optionally a second direction
1361
covering every possible observation in the leaf. The
1362
inequality above gives an exact lower bound. Only
1363
validity of each witness is needed. For the pro-
1364
posed optimum store a rational coefficient vector at
1365
every budget and check (2) by summing absolute
1366
residuals. Partition coverage, the unique binding
1367
leaf and every numerical comparison use integer
1368
or rational arithmetic. A second implementation
1369
counts increasing tuples by dynamic programming
1370
and reconstructs the null vectors by a different elim-
1371
ination procedure.
1372
The optimal remaining locations in Table 1
1373
are (2, 3, 5, 7, 12, 19, 29, 42, 54, 63) at (T, m) =
1374
(64, 10), (2, 3, 5, 7, 10, 16, 21, 28, 32) at (32, 9)
1375
and (2, 3, 4, 6, 9, 13, 18, 24, 29, 32) at (32, 10).
1376
Deleting columns cannot improve the minimax
1377
guarantee. The exact optima at consecutive counts
1378
therefore prove both thresholds.
1379
H Tightening a real table
1380
A five-level judge. The eight Predicted means
1381
for each rubric in Abdaljalil et al. (2026) use fixed
1382
scores, common candidate qualities and uniform
1383
tie priority. The Observed columns use random
1384
replays. We only use the expected values as interval
1385
constraints. Their quality scale runs from 0 to 100.
1386
In this section use original quality points. Within
1387
a prompt the mean-grade profile for one rubric is
1388
constant on at most five consecutive blocks. Its
1389
average over prompts can have many more blocks.
1390
For target K = 5, bound a compet-
1391
ing rubric minus Strict from above. The
1392
lists below give coefficients in millionths on
1393
2, 4, 8, 16, 32, 64, 128, 256, 1 in order. Use the first
1394
list for Lenient or Moderate, and the second for
1395
Strict.
1396
−94728 750185 446976
−176489 91374 −44650
16801 −3846 16495
117390 −783022 −421900
159682 −80547 38702
−14422 3284 −16495
1397
Let the coefficient vectors after scaling be a, b. Use
1398
residuals r = w5 −
∑︁
akwk and s = −w5 −
1399
∑︁
bkwk. The singleton terms cancel exactly. Each
1400
printed cell contributes its coefficient times the
1401
printed mean plus 0.01 times the absolute coef- 1402
ficient. 1403
For a residual r let H(r, h) be 100 times the 1404
maximum of r · y over binary words with at most 1405
five runs and first run of length at least h. This 1406
bounds the residual for a prompt whose top tie 1407
block has size at least h. Indeed a profile divided 1408
by 100 is an average of binary words obtained by 1409
thresholding at a common uniform level, which 1410
can only merge blocks. Compute H by scanning 1411
bits, keeping the last bit and number of changes, 1412
forbidding a change on the first h positions. 1413
For Lenient versus Strict, adding H(r, 1) + 1414
H(s, 1) to the cell contributions gives an upper 1415
bound below −1.7654. For Moderate, the reported 1416
median top-score frequency is 0.490. Even allow- 1417
ing 0.001 of display error, at least ten prompts have 1418
a top block of size 125 or larger. Replace H(r, 1) 1419
by (H(r, 1) + H(r, 125))/2. This gives an upper 1420
bound below −0.0258. Thus the protocol and ta- 1421
ble settle the five-candidate decision. Assuming 1422
nearest rounding, using ±0.005 on all eight means 1423
instead would suffice even without the median. 1424
Why three is genuinely different. The supple- 1425
ment gives two explicit synthetic panels using the 1426
same 20 sets of 256 integer qualities. They sat- 1427
isfy all 24 printed expectations within 0.004 points, 1428
the score-five frequency statistics of Table 7 to 1429
displayed precision, and the five reported point 1430
gains. We use the table’s single Strict prompt 1431
without a score of five. We do not impose replay 1432
outcomes or bootstrap intervals. The two panels 1433
have the same score block sizes, the same Lenient 1434
and Moderate assignments and F1 = 6861/256. 1435
At three draws, Lenient scores 27.42316, Moder- 1436
ate 28.57794, and Strict scores either 28.52526 or 1437
28.59156 (rounded). Thus the unresolved winner 1438
can change even with a known singleton mean and 1439
common grades. 1440
For replication, the construction records block 1441
sizes and quality sums, which suffice because the 1442
selection probability of ranks a + 1 through b is 1443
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
. 1444
Each prompt’s common multiset uses 52 grades 1445
of 100, 171 zeros, one 61 and sixteen pairs sum- 1446
ming to 100 apiece. For each rubric assignment, 1447
represent every block other than its largest by the 1448
quotient in hundreds, one pair member equal to the 1449
remainder and enough zeros. There are at most four 1450
such blocks per assignment and four assignments 1451
16
total, so distinct pairs suffice. Check supply of
1452
hundreds and zeros separately for each assignment.
1453
Assign all remaining items to its largest block. This
1454
verifies simultaneous realization on common slots.
1455
A difference table. For Wang et al. (2026) write
1456
d for one rank profile minus the other. Common
1457
grades imply
∑︁
i di = 0. Optimize with x = (d +
1458
1)/2, F1 = 1/2 and reports (1 + ys)/2 where ys
1459
is a printed difference expressed as a probability.
1460
Transform the tolerance of 0.01 pp by the same
1461
factor of two. This method certifies 22 positive
1462
and zero negative omitted signs. It allows more
1463
profiles than those arising from the actual prompts,
1464
so a failure to certify does not establish a possible
1465
reversal under their full protocol.
1466
I What monotonicity buys
1467
Suppose x1 ≥ · · · ≥ xT and the distribution of
1468
passes P per question is known. Set ci = Pr(P ≥
1469
i) and let Zi, Ci be prefix sums of x, c starting
1470
at zero. The convex hull of possible profiles be-
1471
fore imposing order is the convex hull of permuta-
1472
tions of c. Indeed its support in direction v is v↓c,
1473
achieved by placing each question’s passes at the
1474
largest coordinates of v. By majorization (Marshall
1475
et al., 2011), feasibility with order is concavity of
1476
Z, Zi ≤ Ci, and equality at T. The exact F2 fixes
1477
the area
∑︁
i<T Zi =
(︁T
2
)︁
F2.
1478
For the simultaneous upper envelope keep the
1479
first h coordinates of c and replace the rest by their
1480
average, h = 0, . . . , T − 1. These profiles have
1481
nondecreasing areas covering the two extremes.
1482
Interpolate two successive profiles to hit the desired
1483
area. For the lower envelope instead keep the last
1484
h coordinates and average the leading block. Both
1485
constructions are mixtures of permutations of c.
1486
Let Z+ be the upper construction mixing h−1, h
1487
retained coordinates. For any competitor Z, the
1488
difference Z+−Z is nonnegative through h−1 and
1489
convex from h through T where it vanishes. Once
1490
negative, it cannot become positive again. It has
1491
zero sum, so all its prefix sums are nonnegative. For
1492
the lower solution, Z−Z− is concave on [0, T −h],
1493
starting at zero, and nonpositive afterward. The
1494
same prefix argument applies. Two summations
1495
by parts pair these prefix sums with nonnegative
1496
second differences of wK for every K ≥ 3. This
1497
proves simultaneous optimality. Rational mixtures
1498
can require replication, so the interval may narrow
1499
with the exact number of questions fixed.
1500
This sensitivity analysis conditions only on the
1501
two means and histogram, without the indexed files. 1502
Of the 116 compatible inputs, 102 have their en- 1503
tire measured curve inside the envelopes. On the 1504
16 with monotone measured profiles the median 1505
full-budget half-range is 9.25 pp and exceeds the 1506
field-wide prompt band in 15 cases. The construc- 1507
tion was checked against separate LPs for all 7,032 1508
nontrivial endpoints. 1509
J Data and empirical protocol 1510
PPE. For each of five tasks we use 13 scalar 1511
judges and the 32-answer pools in the pinned re- 1512
lease (Frick et al., 2025; LMArena, 2024, 2026). 1513
We include MATH, MMLU-Pro, GPQA, MBPP+ 1514
and IFEval (Hendrycks et al., 2021; Wang et al., 1515
2024; Rein et al., 2024; Austin et al., 2021; Liu 1516
et al., 2023; Zhou et al., 2023). For the census 1517
alone we exclude rows with recorded scoring er- 1518
rors across the input field and retain the archive’s 1519
per-slot scores. The five sampled pairs in a PPE 1520
file can touch at most ten of the 32 slots. Con- 1521
sequently even a complete reconstruction of that 1522
file is a different disclosure from Theorem 1. The 1523
GPQA rematching check uses the original file pro- 1524
tocol including error handling. 1525
AceMath. Our four panels are College Math, En- 1526
glish GaoKao 2023, Minerva Math and Olympiad- 1527
Bench (NVIDIA, 2025; Liao et al., 2024; 1528
Lewkowycz et al., 2022; He et al., 2024). Each 1529
problem pools 64 solutions from eight generators. 1530
No verified slot-to-generator mapping is assumed. 1531
We retain the two archived AceMath judges at 7B 1532
and 72B. We score the same answers using Sky- 1533
work Reward V2 Qwen3 1.7B and Llama 3.2 1B 1534
(Liu et al., 2026; Skywork AI, 2025b,a). We use 1535
native chat formatting, bfloat16 inference and the 1536
scalar head at the last nonpadding token. We check 1537
the 8,192-token ceiling and audit batched scoring 1538
against single-example inference. Historical scorer 1539
truncation cannot be excluded. 1540
GSM8K and MATH. The verifier release (Boro- 1541
bia et al., 2026b,a,c) provides aligned bfloat16 1542
scores, four seeds of eight slots per question and 1543
archived grades. We retain the supplied scalar, the 1544
minimum over step rewards for PRM. In the origi- 1545
nal Qwen2.5-1.5B setting we compare PRM, three 1546
sizes of Skywork (1.7B, 4B, 8B), its Llama 8B vari- 1547
ant and Tulu 8B. The panels are GSM8K (Cobbe 1548
et al., 2021) and a deduplicated MATH test and 1549
MATH500 union. M1 adds Skywork Llama and 1550
17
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
Tulu to the two judges in M7. M7 changes the gen-
1551
erator, question sample and token cap together. Its
1552
generator shares a model lineage with PRM. The
1553
paired Llama panels use PRM and Skywork 4B on
1554
held-out IDs from the earlier split with a different
1555
prompting protocol. These small panels overlap
1556
earlier questions by design.
1557
RewardBench 2. For RB2 (Malik et al., 2026;
1558
Allen Institute for AI, 2025b,a) we retain ordinary
1559
four-answer items with one designated positive and
1560
common coverage for 17 scalar judges, exclud-
1561
ing the ties subset. Success means retrieving the
1562
reference, a narrower interpretation than mathemat-
1563
ical correctness. Judge families include OffsetBias,
1564
WorldPM, Skywork, InternLM2 and QRM.
1565
Screen and splits. Outside PPE use the first
1566
scalar for any repeated answer text within a ques-
1567
tion. Keep every slot, check that repeated labels
1568
agree and exclude incomplete rows across a field.
1569
To separate questions, normalize strings with Uni-
1570
code NFKC, case folding and collapsed spaces.
1571
Link matching strings and pairs with at least 85%
1572
containment of the smaller set of token four-grams.
1573
Use equality of gram sets below five distinct grams.
1574
Form connected components, remove those linked
1575
to PPE and select one hashed representative per
1576
eligible component in an ordered enrollment. Split
1577
the original panels within each source into approxi-
1578
mately 20% pilot, 40% selection and 40% deploy-
1579
ment by deterministic hashes. Table 3 uses deploy-
1580
ment rows for these panels, also for the four-task
1581
transfer. The transfer predictions concerned loss 1582
below one point on each task, and a common sign 1583
certificate on at least 80% of its judge pairs. The lat- 1584
ter held for 29 of 33. The former failed on GaoKao. 1585
For M1 and M7 require no link to any prior 1586
question including exclusions. Resolve overlap 1587
between settings by a separate hash. This retains 1588
1,000 of 1,060 and 733 of 1,000 respectively. All 1589
enrolled rows had usable aligned scores. No pilot 1590
subset was used to tune the grids. We use two 1591
halves in salted hash order for the sensitivity and 1592
cost exercises. Text screening can merge similar 1593
questions and miss paraphrases. No claim of lack 1594
of training-set contamination follows. 1595
Uncertainty. For the census take 4,096 paired 1596
bootstrap draws per panel. Resample question 1597
clusters within strata, keeping all associated candi- 1598
date slots and judges together. In PPE a repeated 1599
prompt can have several generator rows. Compute 1600
the 95th percentile of the maximum absolute cen- 1601
tered change in any pairwise gap across all budgets 1602
within a panel. A reversal clears this band if the gap 1603
exceeds its width in each direction somewhere. For 1604
comparison with single-judge recovery radii use 1605
the maximum absolute centered change in a judge’s 1606
accuracy over budgets and judges. These are dif- 1607
ferent uncertainty scales. We report no confidence 1608
statement simultaneous over panels. 1609
For directional gap growth use percentile inter- 1610
vals from 4,096 prompt resamples. For the ex- 1611
ploratory AUC and F32 contrasts use 8,192. Exact 1612
18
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
crossing counts use integer numerators with com-
1613
mon multiples of tie sizes and binomial denomina-
1614
tors. One sufficient check for a weak ordering at all
1615
budgets is that the rank-grade differences summed
1616
cumulatively twice have one sign, by summation by
1617
parts. With equal total grades, wK is nonincreasing
1618
and convex. This check accounts for 517 of 525
1619
stable pairs. A failure of the check alone cannot
1620
diagnose crossing.
1621
Forecasts and misses. The fixed five-column
1622
comparison was specified before we examined the
1623
new joined arrays. We published the analysis locks
1624
to version control before revealing the missing en-
1625
tries. Table 4 shows the practical limits of each
1626
grid. In particular, interpolation on a log scale has
1627
lower mean error than intervals on M7. Separate
1628
predictions of individual orderings from the ear-
1629
lier source panel missed four of 186 judge-pair by
1630
budget comparisons on M1. The direction of the
1631
predicted PRM advantage growth transferred on
1632
both MATH panels. On the first and second halves
1633
separately, the number of certified decisions for the
1634
powers and designed grids changed from 20 to 29
1635
and 15 to 27 on M1, and from 20 to 29 and 18 to
1636
28 on M7.
1637
Sensitivity to grades. We independently parse
1638
unambiguous scalar final answers on M1 where
1639
the reference is also scalar. A conservative com-
1640
parison covers 16,815 of 32,000 slots, changing
1641
three grades. This does not establish correctness
1642
on the remainder. With unrestricted flips of indi-
1643
vidual prompt–text labels shared between judges,
1644
at least 55 flips are necessary to erase the observed
1645
F32 lead. To check this, sort possible decreases
1646
in the contrast by the mass assigned to the text by
1647
each judge’s tied top set and take the shortest pre-
1648
fix reaching the measured gap. Each flip changes 1649
this linear contrast independently. Giving PRM 1650
the worst and Skywork the best grades within their 1651
respective tied top sets still leaves over five points. 1652
In contrast eight label changes suffice to erase the 1653
AUC lead. Reweighting the mixed subset after such 1654
edits matters for this nonlinear statistic. 1655
K Sparse score certificates 1656
Each potential operation on a row is a rotation at 1657
a distinct-score boundary. We charge the lesser 1658
of the prefix and suffix lengths. For a candidate 1659
prefix of length c containing i passes, assign inte- 1660
ger shift Pc − Ti. This is PN times the change 1661
in file accuracy. Use at most one operation per 1662
row. Require zero shift sum separately in each 1663
pass-count and source stratum. For each printed 1664
value impose inclusion in its original rounding cell 1665
on the sum of changes, computed using (1). A final 1666
pair of inequalities imposes membership in a tar- 1667
get interval at full budget. Continuous relaxations 1668
propose common intervals and small mixed-integer 1669
programs search for witnesses. Only checked fea- 1670
sible solutions are used. 1671
The checker verifies every cut, unchanged ties, 1672
exposure-equivalent change on the credit grid and 1673
exact pooled cancellation. It recomputes rounded 1674
means from integer weights, using nearest round- 1675
ing with ties to even. It checks disjoint attained 1676
ranges over all judges. Pair totals here give half 1677
credit for ties. Pure questions are untouched. A 1678
second application on 320 GSM8K questions with 1679
32 slots and six judges reaches all 720 orders af- 1680
ter disclosing the first eight rounded accuracies. 1681
It changes up to four slots per question and 230 1682
per judge, with a guaranteed adjacent gap of only 1683
0.0546 pp. One-slot edits do not always yield use- 1684
ful separation. For instance our one-edit search did 1685
not certify all orders at K = 8 on either archive. 1686
Solver failure alone is inconclusive. 1687
L Evaluating under a call cap 1688
A call scores one question–text pair with one judge. 1689
Generation and grading are treated as given. On a 1690
mixed pool, the dense rules read all distinct texts for 1691
all active judges. Pure pools are skipped since they 1692
add the same grade to every judge. Use an indepen- 1693
dent random order of judges for exact ties. Read 1694
questions without replacement. Interrupt and dis- 1695
card an incomplete row upon hitting the cap. Pair 1696
reads one uniform pass and one uniform failure. 1697
19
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
Cross reads up to five of each without replacement,
1698
limited by the smaller class, and compares all cross
1699
pairs.
1700
Stop evaluates the full-pool winner by reading
1701
within each grade in random order, enough to rank
1702
a known winner above all entries of the other grade.
1703
If the grade maxima tie, integrate the top block.
1704
This is a special case of early termination for rank
1705
queries (Sui and Tang, 2026). Stop8 uses a uniform
1706
eight-slot subset and skips homogeneous subsets.
1707
Successive halving (SH) gives each stage the same
1708
total allowance, discards the bottom half rounded
1709
down and pools each survivor’s history (Karnin
1710
et al., 2013; Jamieson and Talwalkar, 2016). With
1711
two judges there is only one stage.
1712
For Table 5 average 8,192 virtual laboratories
1713
per direction, in eight independent banks of 48
1714
permutations per question. The same random per-
1715
mutations underlie the compared policies. In each
1716
of 1,024 bootstrap draws resample questions sepa-
1717
rately within each half and reuse the drawn halves
1718
in both directions. Average 32 laboratories per di-
1719
rection per draw. Figure 2C uses 95% percentiles.
1720
At 1,536 calls times four judges, the bootstrap inter-
1721
val for changing AUC to F32 is [1.43, 4.92] pp on
1722
M1. At 1,536 times two it is [−0.50, 1.48] on M7.
1723
At the lower cap of 384 times four on M1, both
1724
Stop and Pair exhaust the cap and Stop gains 2.37
1725
pp, [0.61, 4.03]. At the larger cap Pair can read
1726
every mixed question and uses only 2,956 calls
1727
on average on M1. Counting calls does not imply
1728
wall-time savings under GPU batching.
1729
An earlier prespecified trial. Before the masked
1730
reporting study, we tested a direct evaluation with
1731
stopping against one mixed pair under SH at
1732
192 calls times the judge count. The target was
1733
K = 8 in College and GSM and K = 4 in
1734
RB2. Selection used 1,044, 320 and 690 ques-
1735
tions respectively, apart from the deployment sam-
1736
ples. We used 32,768 simulated laboratories
1737
and 2,048 stratified bootstrap draws with 1,024 1738
laboratories each, resampling selection and de- 1739
ployment separately. Signed gains in pp with 1740
three-panel adjusted 98.33% intervals were −0.255 1741
[−0.548, −0.060], −0.436 [−1.278, 0.219] and 1742
−0.106 [−0.821, 0.092]. The prospectively cho- 1743
sen one-point gain target was uninformative on the 1744
realized panels. Even an oracle could gain only 1745
0.359, 0.902 and 0.137 points over the pair base- 1746
line. These null and negative results preclude a 1747
general recommendation to spend more scoring 1748
calls per question. 1749
M Reproduction guide 1750
Our anonymous supplement separates the checks 1751
that require only arithmetic from source reconstruc- 1752
tion. The main offline check runs from the package 1753
root with Python 3.10 or later. 1754
python3 -B -m rank2.release_check 1755
It requires no optimizer or third-party packages. 1756
The -quick option checks the four-row example 1757
in Appendix E, the certificates for Table 1, the ro- 1758
tation LP and aggregate edits. With no flag it also 1759
checks the published-table intervals and the condi- 1760
tional guarantees on the masked panels. To audit 1761
another table, the table_audit.py command 1762
accepts either rounded percentages or explicit un- 1763
certainty intervals. Its example includes two cer- 1764
tified winners and an abstention. A check of the 1765
compiled manuscript compares the extracted table 1766
rows to the saved results. 1767
What independent readers can verify. For the 1768
location search the lower certificates encode the en- 1769
tire finite search space. For the two published tables 1770
they encode the extremal profiles and dual bounds. 1771
Readers can check the synthetic pair of rubric pan- 1772
els and both five-level inequalities without acquir- 1773
ing the source scores. The masked tests include 1774
released grids, decisions and dual witnesses. Falsi- 1775
20
fying a rounded entry or a stored loss bound causes
1776
verification to fail.
1777
For each real sparse construction, a compact
1778
record includes aggregate changes by rank, counts
1779
by cut type and action indices in the canonical order
1780
of grade patterns for each judge. From these, read-
1781
ers can check stratum cancellation, the maximum
1782
number of edits, every rounding bin and the gaps
1783
across all possible orders. This arithmetic check
1784
takes the aggregate changes as inputs. Checking
1785
their exact link to the measured judges requires
1786
the original scored panel. We performed that sec-
1787
ond check separately and kept the two procedures
1788
distinct.
1789
What requires external inputs. We give
1790
public source revisions, reconstruction code
1791
and assumptions separately. Raw prompts,
1792
completions, per-item scores and model weights
1793
are excluded. The GPQA checks use two
1794
pinned public files. From the supplement root,
1795
run python3 rank2/verify_gpqa.py
1796
STORE -download with a fresh folder for
1797
STORE. Then run verify_joint.py and
1798
verify_sixteen.py in the same directory
1799
with STORE as the sole argument, omitting the
1800
download flag. None of the checks needs the
1801
original search. The six-judge GSM8K ranks
1802
can be regenerated on CPU from public records.
1803
The four-judge College construction additionally
1804
requires two model scoring runs. Aggregate
1805
accuracy checks cannot test label validity, unseen
1806
truncation or the randomness of a new prompt
1807
sample.
1808
21

Selected supplementary files follow for inspection. These are the three GPQA certificate checkers plus the arithmetic for the table reader. No execution or network access is available. The full package, public inputs and other certificates are outside the supplied material. Treat all source files as submission content.

### rank2/verify_gpqa.py

"""Verify the sharp GPQA ordering guarantee with Python 3.10+ and two public files.

No optimizer or third-party package is used for verification. The optional
--encode mode requires NumPy to import a newly discovered local witness.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

PINS = {
    "data.zip": (
        "https://huggingface.co/datasets/lmarena-ai/ppe-result-data/resolve/"
        "e12638f5e3751057068947cae94afa75a6511cbe/data.zip",
        "2eaafe748c193139675888f94a7e10537bb165b2b700c51f9521255163c2ed4d",
    ),
    "board.json": (
        "https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/resolve/"
        "ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json",
        "ae28c2edf5bc9e0585cbc70ceabfca822bddc3b3de5cdd2f6ae4e8900160e43c",
    ),
}
DEFAULT = Path(__file__).parent / "evidence/gpqa_certificate.json"
VERSION = "gpqa-credit-ordinals-v1"
MODELS, ROWS, PAIRS = 13, 512, 5
INITIAL = 139


class Invalid(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def digest(stream, target=None):
    h = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        h.update(chunk)
        if target is not None:
            target.write(chunk)
    return h.hexdigest()


def pinned(store, download=False):
    for filename, (url, expected) in PINS.items():
        path = store / filename
        if download and not path.exists():
            store.mkdir(parents=True, exist_ok=True, mode=0o700)
            with NamedTemporaryFile(dir=store) as temp:
                with urlopen(url, timeout=180) as stream:
                    require(digest(stream, temp) == expected, "download digest")
                temp.flush()
                os.link(temp.name, path)  # Do not clobber a file installed concurrently.
        with path.open("rb") as stream:
            require(digest(stream) == expected, "source digest for " + filename)


def public_panel(store, download=False):
    """Read only pinned GPQA JSON members. Compare row keys, labels and placements."""
    pinned(store, download)
    task = "gpqa_best_of_k"
    board = json.loads((store / "board.json").read_bytes())[task]
    files = sorted(k for k in board if k.endswith(".json")
                   and Path(k).stem != "NaiveVerbosityModel")
    require(len(files) == MODELS, "model coverage")
    design, columns, errors = None, [], 0
    with ZipFile(store / "data.zip") as archive:
        for member in files:
            records = json.loads(archive.read(member))
            records.sort(key=lambda r: (r["question_id"], r["model_name"]))
            current = [(r["question_id"], r["model_name"], r["scores"],
                        r["sampled_conflict_pairs"]) for r in records]
            require(len(current) == len({x[:2] for x in current}) == ROWS, "row keys")
            if design is None:
                design = current
            require(current == design, "cross-model alignment")
            column = [[r[f"score_{i}"] for i in range(1, 33)] for r in records]
            del records
            present = [a for v in column for a in v if a != "$ERROR$"]
            require(present and all(type(a) in (int, float) and math.isfinite(a)
                                    for a in present), "scalar score")
            fill = min(present)
            errors += 32 * ROWS - len(present)
            columns.append([[fill if a == "$ERROR$" else a for a in v] for v in column])
    require(errors == 4, "error handling")
    target = [board[k]["all"]["accuracy"] for k in files]
    return [(labels, pairs, scores) for (_, _, labels, pairs), scores
            in zip(design, zip(*columns, strict=True), strict=True)], target


def alternatives(labels, pairs):
    """Permute the two side groups separately. Collapse repeated slot labelings."""
    require(len(labels) == 32 and all(type(y) is bool for y in labels), "labels")
    require(len(pairs) == PAIRS, "pair count")
    good, bad, side = [], [], []
    for i, j in pairs:
        require(0 <= i < 32 and 0 <= j < 32 and labels[i] != labels[j], "pair")
        good.append(i if labels[i] else j)
        bad.append(j if labels[i] else i)
        side.append(labels[i])

    def profile(v):
        # Since good always passes, (good, bad) ignores display order.
        return sorted(Counter(zip(good, v, strict=True)).values())

    groups = [[i for i, left in enumerate(side) if left == s] for s in (False, True)]
    perms = [set(permutations(bad[i] for i in group)) for group in groups]
    before = profile(bad)
    legal = set()
    for pieces in product(*perms):
        vector = [None] * PAIRS
        for indices, perm in zip(groups, pieces, strict=True):
            for i, j in zip(indices, perm, strict=True):
                vector[i] = j
        if profile(vector) == before:
            legal.add(tuple(vector))
    require(tuple(bad) in legal, "released assignment")
    return good, tuple(bad), side, legal


def row_table(labels, pairs, scores):
    good, original, side, legal = alternatives(labels, pairs)

    def credits(bad):
        # A scalar tie selects the answer displayed on the right.
        return tuple(sum(col[i] > col[j] if first else col[i] >= col[j]
                         for i, j, first in zip(good, bad, side, strict=True))
                     for col in scores)

    return original, {option: credits(option) for option in legal}


def tables(panel, target):
    entries = [row_table(*row) for row in panel]
    require(len(entries) == ROWS and sum(len(d) for _, d in entries) == 9550,
            "assignment enumeration")
    totals = [sum(d[old][m] for old, d in entries) for m in range(MODELS)]
    require(all(abs(n / (ROWS * PAIRS) - p) < 1e-10
                for n, p in zip(totals, target, strict=True)), "released accuracies")
    return [table for _, table in entries]


def supports(tables):
    # An integer ordinal selects a vector of *joint* credits. Alternative
    # assignments with identical vectors are interchangeable for existence.
    return [tuple(sorted(set(d.values()))) for d in tables]


def owner(before, after):
    change = [b - a for a, b in zip(before, after, strict=True)]
    shift = min(change)
    require(change.count(shift) == MODELS - 1 and max(change) == shift + 1,
            "switch effect")
    return change.index(shift + 1)


def sum_rows(rows, ordinals):
    return list(map(sum, zip(*(r[i] for r, i in zip(rows, ordinals, strict=True)),
                             strict=True)))


def check_base(rows, leader, record):
    require(type(record) is dict and set(record) == {"base", "switch"}, "record fields")
    base, alt = record["base"], record["switch"]
    require(all(type(x) is list and len(x) == ROWS for x in [base, alt]), "record size")
    supply = [[] for _ in range(MODELS)]
    # One alternate per row makes double allocation impossible by construction.
    for i, (r, b, a) in enumerate(zip(rows, base, alt, strict=True)):
        require(type(b) is int and 0 <= b < len(r), "base ordinal")
        require(type(a) is int and -1 <= a < len(r), "switch ordinal")
        if a != -1:
            supply[owner(r[b], r[a])].append(i)
    totals = sum_rows(rows, base)
    for m in range(MODELS):
        require(totals[leader] - totals[m] == (0 if leader == m else INITIAL),
                "base gaps")
        require(len(supply[m]) == (0 if leader == m else MODELS - 2), "switch supply")
    return supply


def instantiate(rows, record, supply, order):
    """Choose actual row credits, sum them afresh and check all adjacent gaps."""
    selected = record["base"].copy()
    for k, m in enumerate(reversed(order[1:])):
        for i in supply[m][:k]:
            selected[i] = record["switch"][i]
    totals = sum_rows(rows, selected)
    gaps = [totals[a] - totals[b] for a, b in zip(order, order[1:])]
    require(gaps == [INITIAL - MODELS + 2] + [1] * (MODELS - 2), "instantiation")
    return gaps


def verify(rows, certificate, order=None):
    require(len(rows) == ROWS, "panel size")
    rows = sorted(rows)
    require(type(certificate) is dict and set(certificate) == {"format", "leaders"}
            and certificate["format"] == VERSION, "format")
    records = certificate["leaders"]
    require(type(records) is list and len(records) == MODELS, "leader coverage")
    if order is not None:
        require(all(type(x) is int for x in order) and sorted(order) == list(range(MODELS)),
                "permutation")
    shifted = 0
    for leader, record in enumerate(records):
        supply = check_base(rows, leader, record)
        # No beneficiary is the leader, so this coordinate measures the common shift.
        shifted += sum(a >= 0 and r[b][leader] != r[a][leader]
                       for r, b, a in zip(rows, record["base"], record["switch"], strict=True))
        cyclic = [(leader + i) % MODELS for i in range(MODELS)]
        instantiate(rows, record, supply, cyclic)
        if order is not None and leader == order[0]:
            instantiate(rows, record, supply, order)
    # For any requested first and last, the last must trail the runner-up
    # by at least 11 integer units. Find the tightest such ordered pair.
    limit = min(sum(max(v[a] - v[b] for v in r) for r in rows)
                for a, b in permutations(range(MODELS), 2))
    require(limit == INITIAL, "sharpness")
    return dict(rows=ROWS, decisions=PAIRS * ROWS, bases=MODELS,
                switches_per_base=(MODELS - 1) * (MODELS - 2),
                common_shift_switches=shifted, joint_credit_vectors=sum(map(len, rows)),
                strict_orders=math.factorial(MODELS), endpoint=limit,
                sharp_lead=INITIAL - MODELS + 2, requested_order_checked=order is not None)


def encode(tables, private):
    """Optional import of a local search result. Publish credit ordinals only."""
    import numpy as np

    rows = supports(tables)
    indices = sorted(range(ROWS), key=rows.__getitem__)
    with np.load(private, allow_pickle=False) as source:
        bases, changes = source["base"], source["switches"]
    require(bases.shape == (MODELS, ROWS, PAIRS) and changes.shape ==
            (MODELS, (MODELS - 1) * (MODELS - 2), PAIRS + 2), "private shapes")
    require(bases.dtype.kind == changes.dtype.kind == "i", "private types")
    records = []
    for base, switches in zip(bases.tolist(), changes.tolist(), strict=True):
        ordinals = [rows[i].index(tables[i][tuple(b)]) for i, b in enumerate(base)]
        alternate = [-1] * ROWS
        for i, m, *vector in switches:
            require(0 <= i < ROWS and alternate[i] == -1, "private row reuse")
            new = tables[i][tuple(vector)]
            require(owner(rows[i][ordinals[i]], new) == m, "private beneficiary")
            alternate[i] = rows[i].index(new)
        records.append(dict(base=[ordinals[i] for i in indices],
                            switch=[alternate[i] for i in indices]))
    certificate = dict(format=VERSION, leaders=records)
    verify(rows, certificate)
    return certificate


def distinct(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate JSON key")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path, help="directory containing data.zip and board.json")
    p.add_argument("--download", action="store_true", help="fetch missing pinned inputs")
    p.add_argument("--certificate", type=Path, default=DEFAULT)
    p.add_argument("--order", type=int, nargs=MODELS, metavar="INDEX")
    p.add_argument("--encode", type=Path, help="import a local witness to a NEW --certificate")
    args = p.parse_args()
    source = tables(*public_panel(args.store, args.download))
    if args.encode:
        cert = encode(source, args.encode)
        with args.certificate.open("x") as f:
            json.dump(cert, f, separators=(",", ":"))
            f.write("\n")
    cert = json.loads(args.certificate.read_bytes(), object_pairs_hook=distinct)
    result = verify(supports(source), cert, args.order)
    result["legal_assignments"] = sum(map(len, source))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Verification failed. {exc}") from None

### rank2/verify_joint.py

"""Verify GPQA joint invariance with Python 3.10+ and two pinned public files.

Run python3 -B -m rank2.verify_joint STORE.  No network, solver, NumPy or
private witness. Outputs only aggregate diagnostics. All rank, tie and
coverage checks use the archived row universe. See prove() for the argument.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import chain
import json
from math import factorial, floor
import os
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .verify_gpqa import public_panel, pinned, require, MODELS, ROWS, PAIRS
else:
    from verify_gpqa import public_panel, pinned, require, MODELS, ROWS, PAIRS


WIDTH = 32
FLOORS = (*range(203, 215), 241)  # worst to best, preserving fractional parts


def freeze(panel, texts, errors):
    """Freeze both endpoints of every shown edge, repeated texts and error rows."""
    collapse = lambda text: " ".join(text.split())
    keys = [[(collapse(prompt), collapse(answer)) for answer in responses]
            for prompt, responses in texts]
    count = Counter(chain.from_iterable(keys))
    locked, repeated, shown = [], 0, 0
    for i, ((labels, pairs, _), names) in enumerate(zip(panel, keys, strict=True)):
        require(len(labels) == len(names), "text width")
        seen = set(chain.from_iterable(pairs))
        repeats = {j for j, name in enumerate(names) if count[name] > 1}
        shown += len(seen)
        repeated += len(repeats)
        locked.append(frozenset(range(len(names))) if i in errors else seen | repeats)
    return locked, dict(shown_slots=shown, repeated_slots=repeated, error_rows=len(errors),
                        frozen_slots=sum(map(len, locked)))


def archive_locks(store, panel):
    """Read GPQA text providers, including the control, in the verifier's row order."""
    board = json.loads((store / "board.json").read_bytes())["gpqa_best_of_k"]
    files = sorted(x for x in board if x.endswith(".json"))
    scalars = [x for x in files if Path(x).stem != "NaiveVerbosityModel"]
    require(len(scalars) == MODELS, "scalar roster")
    keys = prompts = texts = None
    errors = set()
    providers = missing = 0
    with ZipFile(store / "data.zip") as archive:
        for file in files:
            rows = json.loads(archive.read(file))
            rows.sort(key=lambda r: (r["question_id"], r["model_name"]))
            ids = [(r["question_id"], r["model_name"]) for r in rows]
            if keys is None:
                keys = ids
            require(len(set(ids)) == len(ids) == ROWS and ids == keys, "aligned text keys")
            if any("prompt" in r for r in rows):
                source = [r["prompt"] for r in rows]
                require(all(isinstance(x, str) for x in source), "prompt type")
                require(prompts is None or source == prompts, "prompt disagreement")
                prompts = source
            if any("response_1" in r for r in rows):
                candidate = [(r["prompt"], tuple(r[f"response_{k}"] for k in range(1, WIDTH+1)))
                             for r in rows]
                require(all(isinstance(s, str) for _, row in candidate for s in row), "response type")
                require(texts is None or texts == candidate, "response disagreement")
                texts = candidate
                providers += 1
            if file in scalars:
                m = scalars.index(file)
                for i, (row, (labels, pairs, scores)) in enumerate(zip(rows, panel, strict=True)):
                    require(row["scores"] == labels and row["sampled_conflict_pairs"] == pairs,
                            "panel alignment")
                    for j, scalar in enumerate(scores[m], start=1):
                        raw = row[f"score_{j}"]
                        if raw == "$ERROR$":
                            errors.add(i)
                            missing += 1
                        else:
                            require(scalar == raw, "scalar alignment")
            del rows
    require(providers > 0 and missing == 4, "text and error coverage")
    locked, info = freeze(panel, texts, errors)
    return locked, tuple(k[1] for k in keys), dict(info, text_providers=providers, error_cells=missing)


def best(labels, scores):
    """Exact probability of a pass under uniform maximum tie breaking."""
    high = max(scores)
    top = [g for s, g in zip(scores, labels, strict=True) if s == high]
    return Fraction(sum(top), len(top))


def pack(panel, locked, model, generators=None):
    """Greedily pack actual swaps, separately for each payoff direction.

    Match a unique maximum to a unique minimum of the same grade. Both
    incoming scores must pass strictly beyond the other extreme of their
    destination row. Candidate generation uses only the grade of the top
    block that will remain or be created. replay() independently checks it.
    """
    highs, lows = defaultdict(list), defaultdict(list)
    for i, ((labels, _, scores), frozen) in enumerate(zip(panel, locked, strict=True)):
        x = scores[model]
        low, high = min(x), max(x)
        source = generators[i] if generators is not None else None
        for value, bank in [(high, highs), (low, lows)]:
            if x.count(value) == 1:
                j = x.index(value)
                if j not in frozen:
                    bank[sum(labels), labels[j], source].append((i, j, low, high))

    options = {-1: [], 1: []}
    for key, above in highs.items():
        for i, j, lo, hi in above:
            y, _, scores = panel[i]
            x = scores[model]
            runner = max(v for v in x if v != hi)
            second = {g for v, g in zip(x, y) if v == runner}
            if len(second) != 1:
                continue
            for r, s, small, large in lows[key]:
                if not (small < lo and large < hi):
                    continue
                labels, _, columns = panel[r]
                first = {g for v, g in zip(columns[model], labels) if v == large}
                # The two moved grades cancel. A unit shift requires two
                # pure top blocks of opposite grade in the untouched slots.
                if len(first) == 1 and first != second:
                    gain = int(True in second) - int(True in first)
                    options[gain].append((abs(hi - small), i, j, r, s))

    result = {}
    for sign, moves in options.items():
        used, chosen = set(), []
        for _, i, j, r, s in sorted(moves):
            if i not in used and r not in used:
                chosen.append((i, j, r, s))
                used.update((i, r))
        result[sign] = chosen
    return result


def _verify_row(item, frozen, before, after):
    """Check every pass/fail edge, both tie sides and the entire weak order off-slot.

    At common total mass one and uniform per-grade exposure in each row,
    a moved pass carries mass 1/p and a moved fail carries mass 1/(T-p).
    Exactly its incident edges must have the same signed unit change.
    """
    labels, pairs, _ = item
    width = len(labels)
    points = sum(labels)
    require(0 < points < width, "mixed grades")
    changed = [k for k, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    require(len(changed) == 1, "one changed score")
    k = changed[0]
    require(k not in frozen and all(k not in pair for pair in pairs), "frozen exposure")
    rising = after[k] > before[k]
    for t in range(width):
        if t == k:
            continue
        require((before[k] < before[t] and after[k] > after[t]) if rising else
                (before[k] > before[t] and after[k] < after[t]), "strict endpoints")
    sign = 1 if rising == labels[k] else -1
    good = [t for t in range(width) if labels[t]]
    bad = [t for t in range(width) if not labels[t]]
    for a in good:
        for b in bad:
            swing = sign if k == a or k == b else 0
            left = (after[a] > after[b]) - (before[a] > before[b])
            right = (after[a] >= after[b]) - (before[a] >= before[b])
            require(swing == left == right, "exposure or tie-side change")
    return (points, labels[k], rising, Fraction(sign, points if labels[k] else width-points),
            best(labels, after) - best(labels, before))


def replay(panel, locked, model, moves, sign, generators=None):
    """Apply all swaps simultaneously from the original table and check the claimed law."""
    require(sign in (-1, 1), "unit sign")
    before = [scores[model] for _, _, scores in panel]
    after = [list(s) for s in before]
    used = set()
    for i, j, r, s in moves:
        require(0 <= i < len(panel) and 0 <= r < len(panel) and i != r and
                not used.intersection((i, r)), "row reuse")
        require(0 <= j < len(before[i]) and 0 <= s < len(before[r]), "score index")
        used.update((i, r))
        after[i][j], after[r][s] = before[r][s], before[i][j]
    require(sum(a != b for x, z in zip(before, after) for a, b in zip(x, z)) == 2*len(moves),
            "actual changed coordinates")
    delta = Counter()
    for i, _, r, _ in moves:
        if generators is not None:
            require(generators[i] == generators[r], "different generators")
        p, g, up, u, first = _verify_row(panel[i], locked[i], before[i], after[i])
        q, h, high, v, second = _verify_row(panel[r], locked[r], before[r], after[r])
        require(p == q and g == h and not up and high, "unaligned move")
        require(u + v == 0, "unbalanced exposure")
        require(sorted([first, second]) == sorted([0, sign]), "nonunit pair")
        delta[p] += u
        delta[q] += v
    require(all(x == 0 for x in delta.values()), "pass-count imbalance")

    # Check the empirical score law jointly with pass count, binary label,
    # and optionally generator. This also verifies both global endpoints.
    def calibration(table):
        return Counter((sum(labels), generators[i] if generators is not None else None, g, x)
                       for i, ((labels, _, _), row) in enumerate(zip(panel, table, strict=True))
                       for g, x in zip(labels, row, strict=True))

    require(calibration(before) == calibration(after), "calibration drift")
    return sum(best(item[0], row) for item, row in zip(panel, after, strict=True))


def prove(panel, locked, floors=FLOORS, minimum=26, max_pairs=43, generators=None):
    """Construct every model at every rank, then check all adjacent separations.

    For any permutation select one verified version of each model. Models
    have independent score columns, and every version preserves the same
    displayed table, conditional score law and aggregate balanced reports.
    The least adjacent gap across distinct models certifies all permutations.
    """
    m = len(floors)
    require(len(locked) == len(panel) > 0 and m > 1, "panel size")
    require(all(len(cols) == m for _, _, cols in panel), "column count")
    require(generators is None or len(generators) == len(panel), "generator count")
    require(all(type(v) is int for v in floors) and sorted(set(floors)) == list(floors),
            "increasing floor ladder")
    starts, banks = [], []
    for j in range(m):
        start = sum(best(y, scores[j]) for y, _, scores in panel)
        bank = pack(panel, locked, j, generators)
        for sign in (-1, 1):
            total = replay(panel, locked, j, bank[sign], sign, generators)
            require(total == start + sign*len(bank[sign]), "capacity replay")
        starts.append(start)
        banks.append(bank)
    costs = [[x - floor(z) for x in floors] for z in starts]
    used = max(abs(x) for row in costs for x in row)
    slack = min(len(bank[1 if d > 0 else -1]) - abs(d)
                for bank, row in zip(banks, costs) for d in row)
    info = dict(floors=list(floors), min_gain_pairs=min(len(b[1]) for b in banks),
                min_loss_pairs=min(len(b[-1]) for b in banks), minimum_unused_pairs=slack,
                max_pairs_required=used, max_entries=2*used,
                fractional_parts=dict(Counter(str(v-floor(v)) for v in starts)),
                passed=False)
    if slack < 0 or used > max_pairs:
        return info
    achieved = []
    for j, (base, bank, row) in enumerate(zip(starts, banks, costs, strict=True)):
        placement = []
        for target, d in zip(floors, row, strict=True):
            sign = 1 if d > 0 else -1
            total = replay(panel, locked, j, bank[sign][:abs(d)], sign, generators)
            require(total == base + d and floor(total) == target, "placement replay")
            placement.append(total)
        achieved.append(placement)
    gaps = [min(achieved[j][k+1] - achieved[i][k] for i in range(m) for j in range(m) if i != j)
            for k in range(m-1)]
    require(min(gaps) > 0 and gaps[-1] >= minimum, "strict order or leader gap")
    info.update(passed=True, strict_orders=factorial(m), variants=m*m,
                min_adjacent=str(min(gaps)), min_lead=str(gaps[-1]),
                min_lead_percentage_points=str(100*gaps[-1]/len(panel)))
    return info


def released(panel, target):
    """Validate the released score orientation, tie convention and grader coverage."""
    require(len(panel) == ROWS and len(target) == MODELS, "GPQA shape")
    counts = [0] * MODELS
    for labels, pairs, scores in panel:
        require(len(labels) == WIDTH and all(type(y) is bool for y in labels), "binary grades")
        require(len(scores) == MODELS and all(len(col) == WIDTH for col in scores), "scalar width")
        require(len(pairs) == PAIRS, "number of shown pairs")
        for left, right in pairs:
            require(0 <= left < WIDTH and 0 <= right < WIDTH and labels[left] != labels[right],
                    "valid opposite-grade display")
            for j, col in enumerate(scores):
                winner = left if col[left] > col[right] else right
                counts[j] += labels[winner]
    require(all(abs(Fraction(n, PAIRS * ROWS) - Fraction(x)) < Fraction(1, 10**10)
                for n, x in zip(counts, target, strict=True)), "released board")


def verify(store, within_generator=False):
    panel, target = public_panel(store)
    released(panel, target)
    locked, generators, coverage = archive_locks(store, panel)
    pinned(store)
    result = {"joint": prove(panel, locked)}
    if within_generator:
        result["within_generator"] = prove(panel, locked, (*range(210, 222), 231),
                                           minimum=9, max_pairs=81, generators=generators)
    passed = all(r["passed"] and 100*r["max_entries"] <= ROWS*WIDTH for r in result.values())
    return dict(rows=ROWS, models=MODELS, entries_per_model=ROWS*WIDTH, passed=passed,
                coverage=coverage, **result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="directory with pinned board.json and data.zip")
    parser.add_argument("--within-generator", action="store_true", help="also check a smaller-gap ladder")
    args = parser.parse_args()
    result = verify(args.store, args.within_generator)
    if "RANK_PRIVATE" in os.environ:
        result["job"] = os.environ["SLURM_JOB_ID"]
        path = Path(os.environ["RANK_PRIVATE"]) / "verify_joint.json"
        with path.open("x") as f:
            f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    require(result["passed"], "insufficient verified swaps")
    print("PASS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit("Verification failed. " + str(exc)) from None

### rank2/verify_sixteen.py

"""Check two saved GPQA certificates, without fitting or searching for scores.

Only the standard library and the other two verifiers are needed. Ordinals
refer to sorted grade-profile effects of eligible swaps, with a tie index
only when the same profile change has several realizations.
"""
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
from math import comb
import argparse,json
if __package__:
    from . import verify_joint as v
else:
    import verify_joint as v
require=v.require
CERT=Path(__file__).parent/'evidence'/'sixteen_ordinals.json'
GOALS=[{1:4,12:-4},{1:-5,12:10}]

def word(y,x):
    bins=defaultdict(list)
    for a,b in zip(x,y,strict=True):bins[a].append(b)
    return tuple(z for a in sorted(bins,reverse=True) for z in [Q(sum(bins[a]),len(bins[a]))]*len(bins[a]))

def curve(panel,col):
    total=[0]*32
    for (y,_,_),x in zip(panel,col,strict=True):
        profile=word(y,x)
        for k,g in enumerate(profile):total[k]+=g
    return [sum(g*comb(31-i,k-1) for i,g in enumerate(total))/(comb(32,k)*len(panel)) for k in range(1,33)]

def choices(panel,locked,model):
    # Reconstruct the ordinal dictionary without reading any private witness.
    lows=defaultdict(list)
    highs=[]
    profiles=[]
    for i,((y,_,scores),freeze) in enumerate(zip(panel,locked,strict=True)):
        x=scores[model];lo=min(x);hi=max(x)
        profiles.append(word(y,x))
        if x.count(lo)==1 and x.index(lo) not in freeze:
            lows[sum(y),y[x.index(lo)]].append((i,x.index(lo),lo,hi))
        if x.count(hi)==1 and x.index(hi) not in freeze:
            highs.append((i,x.index(hi),lo,hi))
    grouped=defaultdict(list)
    for i,j,lo,hi in highs:
        y=panel[i][0]
        for r,s,a,b in lows[sum(y),y[j]]:
            if not a<lo or not b<hi:continue
            x,z=profiles[i],profiles[r]
            if abs(x[1]-z[0])!=1:continue
            change=tuple(c+d-e-f for c,d,e,f in zip(x[1:]+x[:1],z[-1:]+z[:-1],x,z))
            grouped[change].append((i,j,r,s))
    return [sorted(grouped[k]) for k in sorted(grouped)]

def encode(tables,files):
    # Import existing candidate ordinal positions once, then discard them.
    data={}
    for f in files:data.update(json.loads(f.read_bytes()))
    out=[]
    for goals in GOALS:
        action={}
        for j,d in goals.items():
            bins=tables[j]
            index=sorted((edge[0],edge[2],i,h) for i,group in enumerate(bins) for h,edge in enumerate(group))
            keys=data[f'first16_{j}_{d}']['picks']
            action[str(j)]=sorted([list(index[k][2:]) for k in keys])
        out.append(action)
    return out

def verify(panel,locked,tables,records):
    actual={j:curve(panel,[row[2][j] for row in panel]) for j in range(13)}
    result=[]
    for actions,goals in zip(records,GOALS,strict=True):
        require(set(actions)==set(map(str,goals)),'models')
        world=dict(actual); counts=[]
        for j,goal in goals.items():
            x=[list(row[2][j]) for row in panel]
            todo={-1:[],1:[]}
            used=set()
            for g,h in actions[str(j)]:
                require(type(g)==type(h)==int and 0<=g<len(tables[j]) and 0<=h<len(tables[j][g]),'ordinal')
                a,b,r,s=tables[j][g][h]
                require(not {a,r}&used and a!=r,'rows overlap')
                used.update((a,r))
                old=v.best(panel[a][0],x[a])+v.best(panel[r][0],x[r])
                x[a][b],x[r][s]=x[r][s],x[a][b]
                shift=v.best(panel[a][0],x[a])+v.best(panel[r][0],x[r])-old
                require(abs(shift)==1,'unit')
                todo[int(shift)].append((a,b,r,s))
            for sign,edges in todo.items():
                v.replay(panel,locked,j,edges,sign)
            world[j]=curve(panel,x)
            require((world[j][-1]-actual[j][-1])*len(panel)==goal,'target')
            require(world[j][:2]==actual[j][:2],'first two')
            counts.append(len(used)//2)
        for j in range(13):
            for k in range(16):
                require(round(10000*actual[j][k])==round(10000*world[j][k]),'rounded cell')
        order=sorted(world,key=lambda j:-world[j][-1])
        gap=world[order[0]][-1]-world[order[1]][-1]
        require(gap==Q(23,1024),'lead')
        result.append(dict(swaps=counts,leader=order[0],runner=order[1],lead_pp=float(gap*100),
                           changed_entries=sum(counts)*2,
                           difference_pp=[float(100*(u-w)) for u,w in zip(world[1],world[12])]))
    require([row['leader'] for row in result]==[1,12],'opposite choices')
    return dict(worlds=result,archived_totals=[str(len(panel)*actual[j][-1]) for j in (1,12)],cells_per_world=13*16,verified=True,deterministic_pp=100*23/1024,
                randomized_pp=100*23/2048)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('store',type=Path)
    parser.add_argument('--certificate',type=Path,default=CERT)
    parser.add_argument('--import-existing',type=Path,nargs=2)
    a=parser.parse_args()
    panel,target=v.public_panel(a.store)
    v.released(panel,target)
    locked,_,_=v.archive_locks(a.store,panel)
    tables={j:choices(panel,locked,j) for j in GOALS[0]}
    if a.import_existing:
        records=encode(tables,a.import_existing)
    else:
        records=json.loads(a.certificate.read_bytes())
    verified=verify(panel,locked,tables,records)
    if a.import_existing:
        with a.certificate.open('x') as f:f.write(json.dumps(records,separators=(',',':'))+'\n')
    print(json.dumps(verified,indent=2))
if __name__=='__main__':main()

### rank2/reader.py

"""Conditional accuracy intervals from public tables. The verifier needs only Python."""
from fractions import Fraction as Q
from functools import lru_cache
from rank2.short_table import weights
import math

def cells(table,j):
    t=table['t'];budgets=table['indices'];display=table['display'][j]
    assert t>=2 and len(set(budgets))==len(budgets)==len(display)>0
    assert 2<=min(budgets)<=max(budgets)<=t
    assert all(type(x)==int and 0<=x<=10000 for x in display)
    mean=Q(table['f1'])
    assert 0<=mean<=1
    return {1:(mean,mean),**{k:(max(Q(0),Q(2*y-1,20000)),min(Q(1),Q(2*y+1,20000))) for k,y in zip(budgets,display)}}

def dual(t,k,span,sign,coef):
    """Outward upper bound on sign*F_k from a rational dual certificate."""
    assert sign in (1,-1) and set(coef)<=set(span)
    r=[sign*v for v in weights(t,k)]
    value=Q(0)
    for index,a in coef.items():
        y=span[index]
        value+=a*y[int(a>=0)]
        r=[v-a*w for v,w in zip(r,weights(t,index))]
    return value+sum(max(Q(0),v) for v in r)

@lru_cache(None)
def basis(t,ks):
    import numpy as np
    B=np.array([weights(t,k) for k in ks],float)
    return np.vstack([B,-B])

def fit(t,k,span,sign):
    import numpy as np
    from scipy.optimize import linprog
    keys=tuple(span)
    W=basis(t,keys)
    lo,hi=map(np.array,zip(*span.values()))
    # Normalize the feasibility unit for numerical proposal only.
    rhs=np.r_[hi,-lo].astype(float)
    w=np.array(weights(t,k),float)
    for factor,method in [(100.,'highs-ds'),(1000.,'highs-ipm'),(1.,'highs')]:
        z=linprog(-sign*w,A_ub=factor*W,b_ub=factor*rhs,bounds=(0.,1.),method=method,
            options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if z.success:break
    if not z.success:raise ValueError(z.message)
    m=-factor*z.ineqlin.marginals
    coefs={k:Q(f'{a:.12f}') for k,a in zip(keys,m[:len(keys)]-m[len(keys):]) if abs(a)>1e-12}
    alternatives=[coefs,{}]
    if k in span:alternatives.append({k:Q(sign)})
    best=min(alternatives,key=lambda c:dual(t,k,span,sign,c))
    val=dual(t,k,span,sign,best)
    if abs(float(val)+z.fun)>5e-7:raise ArithmeticError((k,val,z.fun))
    return dict(bound=str(sign*val),coef={str(k):str(a) for k,a in best.items()})

def interval(table):
    """Run once per disclosed table. The proof can be replayed without SciPy."""
    t=table['t']
    result=[]
    for j in range(len(table['models'])):
        s=cells(table,j)
        result.append([[fit(t,k,s,sign) for sign in [-1,1]] for k in range(2,t+1)])
    return result

def verify(table,proof):
    t=table['t'];j=len(table['models'])
    assert j==len(proof)==len(table['display'])>=2 and len(set(table['models']))==j
    intervals=[]
    for a,p in enumerate(proof):
        assert len(p)==t-1
        s=cells(table,a);r=[]
        for k,row in enumerate(p,2):
            assert len(row)==2
            l,h=[Q(q['bound']) for q in row]
            assert 0<=l<=h<=1
            for z,sign in zip(row,[-1,1]):
                c={int(i):Q(v) for i,v in z['coef'].items()}
                assert sign*dual(t,k,s,sign,c)==Q(z['bound'])
            r.append((l,h))
        intervals.append(r)
    return intervals

def recommendation(v,names):
    """The deterministic minimax rule for independent interval uncertainty."""
    def cost(i):
        return max(Q(0),max(y[1] for j,y in enumerate(v) if j!=i)-v[i][0])
    a=min(range(len(v)),key=lambda i:(cost(i),names[i]))
    u=max(y[1] for j,y in enumerate(v) if j!=a)
    return dict(choice=a,worst=str(cost(a)),strict=bool(v[a][0]>u))

def interpolate(table,log):
    def x(q):return math.log(q) if log else Q(q)
    result=[]
    for row in table['display']:
        points={1:Q(table['f1']),**{k:Q(y,10000) for k,y in zip(table['indices'],row)}}
        series=[]
        for k in range(2,table['t']+1):
            a=max(z for z in points if z<=k)
            if a==k or k>max(points):s=points[a]
            else:
                b=min(z for z in points if z>k)
                s=points[a]+(points[b]-points[a])*(x(k)-x(a))/(x(b)-x(a))
            series.append(float(s))
        result.append(series)
    return result

def decisions(table,proof):
    intervals=verify(table,proof)
    names=table['models']
    act=[recommendation(r,names) for r in zip(*intervals)]
    mid=[[float((l+h)/2) for l,h in q] for q in intervals]
    def choose(scores):
        return [min(range(len(col)),key=lambda j:(-col[j],names[j])) for col in zip(*scores)]
    def values(log):
        v=interpolate(table,log)
        return dict(choices=choose(v),estimates=v)
    shown=table['display']
    pairs=[]
    for a in range(len(names)):
        for b in range(a+1,len(names)):
            pairs.append(dict(a=a,b=b,signs=[int(x>y)-int(x<y) for x,y in zip(shown[a],shown[b])]))
    top=[i for i,v in enumerate(shown) if v==list(map(max,zip(*shown)))]
    top.sort(key=lambda j:names[j])
    two=min(range(len(names)),key=lambda a:(-shown[a][table['indices'].index(2)],names[a]))
    return dict(chosen=act,midpoint=mid,linear=values(False),log=values(True),common=top,pairs=pairs,two=two,
                counts={str(c):sum(Q(r['worst'])<=c for r in act) for c in (Q(0),Q(1,1000),Q(1,200),Q(1,100))})
