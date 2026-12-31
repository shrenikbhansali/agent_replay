Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

What Pairwise Leaderboards Reveal About Best-of-K
and How to Certify a Winner at an Unreported Budget
Anonymous ACL submission
Abstract
001
A reward model wins a pairwise evaluation.
002
What follows about its ability to select one
003
good answer from many? With strict scores
004
and fixed grade counts, we characterize exactly
005
what survives pooling comparisons over ques-
006
tions. Even given the total for every balanced
007
matching, only best-of-one and best-of-two ac-
008
curacies are universally determined. The to-
009
tals recover each question’s grades in circular
010
order but can hide where the ranking starts.
011
On GPQA, two hypothetical score assignments
012
preserve every tested score and 208 rounded
013
accuracies through size sixteen, yet give oppo-
014
site winners at 32 by 2.25 percentage points.
015
Two later columns certify the archived win-
016
ner. We derive bounds for missing results and
017
audit two published tables. In a retrospective
018
comparison on 11 panels, repositioning five
019
columns increased the number of certified win-
020
ners from 138 to 193 across 242 common omis-
021
sions. In separate masked tests interpolation
022
already chose correctly. The guarantees con-
023
cern the evaluated answers.
024
1 Introduction
025
Suppose a lab compares two reward models on
026
the same questions. Athene leads Nemotron when
027
selecting from two answers, four, eight and sixteen.
028
At sixteen its lead is almost two percentage points
029
(pp). Can a reader conclude that Athene wins at
030
32?
031
Figure 1 gives two possible answers. Both agree
032
with the first sixteen columns of a report we con-
033
struct from GPQA, down to the last printed digit for
034
each of 13 judges. They even agree on every score
035
used in the pairwise test. Only scores on answers
036
outside those pairs change.
037
The public archive supplies all scores. Athene
038
wins. In fact the pairwise leader wins at 32 on all
039
five tasks in Preference Proxy Evaluations (PPE).
040
Our example asks what a reader could prove from a
041
shorter report. It is a worst case. In Section 4.1 we
042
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
Figure 1: Two hypothetical assignments of scores to
the same GPQA answers. Each curve shows the lead of
Athene-RM-70B over Nemotron-4-340B-Reward. All
13 judges’ accuracies agree across assignments through
16 at two decimals in percent. Curves show the un-
rounded differences.
show why disclosing just two columns at 30 and 31 043
settles the same question. 044
The decision arises in practice. For example, 045
Nguyen et al. (2025) use the RewardBench leader 046
among four judges as a baseline for reranking 30 re- 047
sponses. Their application also changes tasks. We 048
isolate the information lost in reporting by holding 049
the questions, answers and grades fixed. 050
We begin with an ideal pairwise benchmark. It 051
tries every balanced matching and reports each total 052
separately. What can even this benchmark reveal 053
about selection? Theorem 1 recovers the circular 054
order of passing and failing answers and describes 055
exactly what remains hidden. We then show how 056
to bound missing accuracies from short tables. 057
A correct inference on these questions can still 058
fail on new ones. We compare the loss of informa- 059
tion from reporting with variation across prompts 060
using paired differences between judges. 061
2 What can exhaustive pairing identify? 062
What is being ranked? A judge assigns each 063
answer a score. Pair accuracy is the fraction of 064
1
comparisons on which the judge prefers the passing
065
answer to the failing one. Best-of-K accuracy, FK,
066
is the probability that the judge’s highest-scoring
067
answer passes when given K uniformly sampled
068
slots without replacement. We average uniformly
069
over tied maxima and then over rows. These are
070
two leaderboards of judges. Each judge ranks an-
071
swers within a row.
072
2.1 A four-answer example
073
Suppose the report gives the number of wins from
074
each matching, with no details of who beat whom.
075
Let a, b pass and c, d fail. Consider two possible
076
orders for a judge, best first. The entries give the
077
passing answers’ wins against each failure.
078
a c d b c d d b a c c d
a 1 1 a 1 0
b 0 0 b 1 0
079
Either perfect matching takes a diagonal or an an-
080
tidiagonal. Each sums to one in both matrices.
081
The winner among four changes from a to d. The
082
second order rotates the first two slots to the end,
083
costing one win for moving a and gaining one for
084
moving c. Seeing individual comparisons would
085
distinguish the orders.
086
The target. Write xi for mean grade at rank i,
087
best first, averaging within any tied block and then
088
across rows. To win from rank i, all K − 1 other
089
sampled slots must rank lower. The standard for-
090
mula (Hosseini et al., 2024; Gui et al., 2026; Wang
091
et al., 2026) is
092
FK = wKx, wKi =
(︁T−i
K−1
)︁
(︁T
K
)︁ . (1)
093
Here T is the pool size. Thus FT = x1, and F1 is
094
the pass rate. These identities also hold for graded
095
quality in [0, 1].
096
2.2 Which summaries survive pooling?
097
The report. Fix at least two rows, each with P
098
passes, N failures, T = P + N and P, N > 0.
099
Assume strict scores. Each row contributes L pairs,
100
using every pass L/P times and every failure L/N
101
times for a common multiple L. Allow all assign-
102
ments of these copies, independently across rows.
103
A reader knows slot identities, grades, and one
104
pooled total for each such test. The reader sees
105
neither individual wins nor row subtotals.
106
Theorem 1 (identification). Write y for a row’s 107
binary grades in score order, C(y) for its number 108
of passing wins on the complete P by N grid, and 109
[y] for the grades on a circle, forgetting the starting 110
point. The average of a function f(y) is determined 111
for every report if and only if 112
f(y) = aC(y) + b([y]) 113
for a constant a and an arbitrary function b. This 114
holds even if we also disclose the multiset of all 115
passing scores and that of all failing scores pooled 116
across rows. For weighted sums of grades, exactly 117
the weights affine in rank work. Among the FK, 118
this leaves only F1 and F2. 119
Why a circle? Draw the failures around a circle 120
in score order and insert each pass in its gap. A 121
swap of two opponents on one row changes the 122
pooled total by a difference of four comparisons. 123
Such differences reveal the distance between any 124
two passes in units of intervening failures, mod- 125
ulo N. This recovers all the gaps up to rotation. 126
Averaging the reports also gives the sum of C. 127
What remains hidden is where to cut each circle 128
to read the scores from highest to lowest. Move a 129
leading pass to the bottom. Every test loses L/P 130
wins. Undo such a move on a different row and the 131
reports stay fixed. The two moves can exchange 132
the highest and lowest numbers between passes, 133
preserving both score multisets. The two rows can 134
have arbitrary grade orders, so any identifiable f 135
must change by a constant under the first move, 136
regardless of the other slots. The same holds for 137
failures. Subtracting a multiple of C removes both 138
changes, leaving only a function of the circle. Ap- 139
pendix C proves both directions and the claim about 140
weights. 141
What transfers. For varying grade counts, group 142
totals by count. The theorem applies within mixed 143
groups of at least two rows. Each row contributes 144
(
(︁P
2
)︁
+ C)/
(︁T
2
)︁
to F2. This remains true with half 145
credit for ties. The circular argument requires strict 146
ranks (Appendix F). Averaging within-row AUC, 147
C/(PN), equally over mixed rows weights them 148
differently from F2. The reported PPE pairs use 149
yet another weighting. 150
2.3 Can we fix this by reporting each row? 151
A lab might keep every matching total separately 152
for each question, so errors cannot cancel across 153
questions. This can still hide almost the entire 154
result. 155
2
Proposition (which questions are solved). Take
156
n equally weighted questions with m passes and
157
m failures each. Assume strict scores. Fix any
158
integer 0 < a < m. There is one report giving a
159
wins on every perfect matching of every question,
160
plus both pooled score multisets, compatible with
161
every nonempty subset of questions being solved
162
at K = 2m. This is sharp. The largest score must
163
win somewhere, and its grade is disclosed.
164
Here is the mechanism. Write the grades from
165
highest score down as two blocks,
166
C = 1a
0a
, D = 0m−a
1m−a
.
167
In CD the first a passes beat every failure. In
168
DC every pass beats the last a failures. Either
169
way every matching gives a wins. Only CD has a
170
passing answer on top. Cycling the scores of the C
171
blocks between questions switches the top grades
172
while preserving both multisets (Appendix B.1).
173
For example, take 16 questions and 32 slots.
174
Judge A scores 15/16 and B scores 14/16 on ev-
175
ery matching of every row. Yet either judge can
176
solve 16 questions while the other solves one. In
177
this synthetic example these fixed reports allow ei-
178
ther judge to lead at every budget from three to 32.
179
The individual pair outcomes would distinguish the
180
rankings.
181
3 What the GPQA report leaves open
182
The panel. Use the GPQA subtest of Preference
183
Proxy Evaluations (PPE) (Rein et al., 2024; Frick
184
et al., 2025; LMArena, 2024, 2026). A row is one
185
question and one generator’s 32 responses. There
186
are 512 rows, 13 scalar reward models and five
187
reported mixed-grade pairs per row. A repeated
188
answer keeps its own slot. As in the pair scorer, a
189
tie goes to the answer on the right. We reproduce
190
all 13 original pair accuracies.
191
What is a report? Start with the answers, grades
192
and every judge’s scores on the slots in the five
193
pairs. A completion fills in scores on the remaining
194
slots. The archive is one such completion.
195
Could the uncertainty be removed just by check-
196
ing calibration or by averaging over opponents?
197
We test these remedies by asking for two additional
198
summaries. In this thought experiment both must
199
agree with the archive.
200
1. Score distributions. Group rows by pass
201
count. For each group and judge, give the
202
multiset of scores on passes and that on fail- 203
ures. This fixes calibration pooled within each 204
group. It permits changes within individual 205
questions. 206
2. Balanced pair totals. Use a common num- 207
ber of comparisons per row in a group, giv- 208
ing each pass equal exposure and each failure 209
equal exposure. For every such test on all slots, 210
give its identity and one pooled win count per 211
group and judge. 212
The original five pairs need not be balanced. They 213
reveal individual scores. The additional tests reveal 214
only totals. 215
A score exchange. Take two rows with the same 216
number p of passes. Suppose a judge’s unique high- 217
est score in one row and unique lowest score in the 218
other are on two passes outside the five reported 219
pairs. Exchange the numbers, requiring each to 220
cross the entire receiving row. All original com- 221
parisons stay fixed. So does the score distribution 222
within each grade, even conditional on p. 223
Why does every full-pool check survive? If the 224
test uses L pairs per row, the first pass loses L/p 225
wins. The second gains exactly L/p, regardless 226
of opponents. The same argument works for two 227
failures, with denominator 32 − p. The individual 228
comparisons on those additional tests could expose 229
the change. Their totals cannot. 230
The two rows need not cancel at 32. Suppose 231
a failure takes over the first row and a pass was 232
already winning the second. The judge now solves 233
one fewer row. The table shows this on two small 234
rows. Bold scores exchange places. In each cell 235
the first two scores belong to passes and the last 236
two to failures. 237
Row 1 Row 2 Solved
Before 9, 3 | 8, 7 6, 1 | 5, 4 2
After 1, 3 | 8, 7 6, 9 | 5, 4 1
238
Each row gives one win on either perfect matching 239
before the exchange. Afterwards the first gives zero 240
and the second two. The sum remains two. Dis- 241
closing each row’s maximum score would expose 242
this exchange. The grade averaged over its top ties 243
would directly settle its contribution at 32. 244
Before any selection columns. On these data the 245
exchanges allow any ordering of the 13 judges at 246
32, with at least a 5.11 pp lead. Independently, 247
changing which displayed failures face which dis- 248
played passes can give any pairwise order with 249
3
a 5 pp lead. This rematching uses the archived
250
scores. Uniform random rematching lets the re-
251
leased runner-up strictly overtake the leader only
252
about 1.4 times per million (Appendices A and D).
253
Would early selection results settle it? Add
254
each judge’s actual F1 through F16 rounded to two
255
decimals in percent. We now claim only a change
256
of winner. We give two explicit completions, the
257
curves in Figure 1. Only Athene and Nemotron
258
change. Their totals at 32 are
259
Scores Athene Nemotron Swaps
Archived 246.5 243 0
Completion A 250.5 239 18
Completion B 241.5 253 57
260
All other judges score at most 235. Both comple-
261
tions reproduce all 208 rounded cells and retain
262
every earlier disclosure. Any deterministic choice
263
therefore loses at least 11.5/512 in one completion,
264
about 2.25 pp. Even a randomized choice must give
265
one of the two winners probability at most half and
266
can lose at least 1.12 pp in expectation.
267
The exchanges can span generators and move
268
scores between extremes. They establish what
269
these disclosures leave open at this precision. Three
270
decimals in percent distinguish these particular as-
271
signments already at K = 3 (Appendix A). We
272
have no evidence that training would produce such
273
changes.
274
4 What would settle the decision?
275
When the scores are available, publishing the mean
276
grade at each rank is sufficient. Equation 1 then
277
recovers every FK. The matrix of weights is tri-
278
angular with nonzero diagonal after reversing the
279
columns, so the full curve also recovers all rank
280
means. The weights in each row are nonnegative
281
and sum to one. Rounding every rank mean to
282
within ϵ costs at most ϵ at every budget.
283
4.1 Two columns that settle GPQA
284
Return to Figure 1. Below are three rounded
285
columns from the archive. Cover the first one.
286
Judge 29 30 31
Athene 48.32 48.27 48.21
Nemotron 47.24 47.32 47.39
287
Extrapolating one step from 30 and 31 gives 48.15
288
and 47.46. The other eleven estimates are at most
289
45.91. Why trust the 0.69 pp gap? Equation 1 gives
290
an exact remainder,
291
2F31 − F30 = F32 +
x2 − x3
496
.
292
Since grades lie in [0, 1], this costs at most 100/496 293
pp per judge. Rounding adds at most 3 · 0.005 294
pp. Subtract twice the combined error from 0.69. 295
Athene must win by at least 0.256 pp. 296
Now uncover 29. We can cancel rank two, 297
F29 − 3F30 + 3F31 = F32 +
x4 − x3
4960
. 298
The estimates become 48.14 and 47.45, with all 299
others at most 45.92. The gap stays the same but 300
the error falls to 100/4960 + 7 · 0.005 pp. The 301
guaranteed lead rises to 0.579 pp. Both calculations 302
use the same answers for which the first sixteen 303
columns left the choice open. 304
How many late columns? For 1 ≤ m < T the 305
following finite difference gives an estimate, 306
Hm =
m
∑︂
s=1
(−1)s+1
(︃
m
s
)︃
FT−s. 307
The exact error is 308
FT − Hm = (−1)m xm+1 − xm
(︁T
m
)︁ . 309
Indeed, when excluding s answers, rank i + 1 or 310
worse wins precisely if all first i ranks are excluded. 311
This has probability
(︁s
i
)︁
/
(︁T
i
)︁
. Thus 312
FT−s = x1 +
s
∑︂
i=1
(xi+1 − xi)
(︁s
i
)︁
(︁T
i
)︁. 313
Taking the mth forward difference at zero leaves 314
only the i = m term. With reporting error at most e, 315
add (2m − 1)e to the absolute error bound. At T = 316
32 and e = 0.005 pp, two, three and four columns 317
cost at most 0.217, 0.056, 0.078 pp respectively, 318
rounding up. Using a fourth column in this formula 319
amplifies rounding. A reader can always ignore it. 320
4.2 Reading a table with missing budgets 321
Suppose the table gives interval [ls, hs] at each 322
reported size s. For a judge, make one variable 323
xi ∈ [0, 1] for each rank. Impose 324
ls ≤ wsx ≤ hs 325
and minimize and maximize wKx at the user’s 326
budget. Call these two numbers Lj, Uj for judge j. 327
An upper bound on the loss from choosing j is 328
ρj = max{0, max
i̸=j
Ui − Lj}. 329
4
If Lj beats every competing upper bound, the
330
choice is certain. If ρj is below the user’s toler-
331
ance, the choice is safe to that tolerance. Otherwise
332
request more information. Overlapping bounds
333
need not imply a real ambiguity. Additional con-
334
straints shared across judges can narrow them. Two
335
feasible completions with different winners, as in
336
Figure 1, establish ambiguity directly.
337
Use half a unit in the last place for exact means
338
rounded to nearest. A table computed by ran-
339
dom replays needs additional simultaneous error
340
allowances. On any event on which the input in-
341
tervals cover, all conclusions hold together. For
342
inference beyond these prompts, suppose a simul-
343
taneous band bounds the difference between each
344
finite and population accuracy by b. Then popula-
345
tion regret is at most ρj + 2b on that event. With
346
separate coverage errors, add their failure proba-
347
bilities. A small table error alone cannot justify
348
transfer.
349
What the reader can check. As in Section 4.1,
350
approximate the target weights by combining re-
351
ported rows. The residual on each rank contributes
352
at most its positive part to an upper bound since
353
0 ≤ xi ≤ 1. Use the upper endpoint for posi-
354
tive coefficients and the lower for negative ones.
355
Reversing signs gives a lower bound. Our table
356
auditor supplies rational coefficients and profiles
357
attaining both bounds, or a proof of infeasibility.
358
Neither check needs a solver.
359
4.3 Which columns should a lab print?
360
Given only T, where should a publisher place m
361
columns beyond the exact pass rate F1? We mini-
362
mize worst absolute error over all budgets and arbi-
363
trary mixtures of rows, rounding to two decimals
364
in percent.
365
Theorem 2 (cost of uncertainty). If the optimal
366
worst error at a budget is B, choosing the highest
367
estimate loses at most 2B. For even pool sizes, no
368
deterministic reader can improve this worst-case
369
guarantee, even on common binary pools with half
370
the slots passing. Appendix G gives the exact for-
371
mula, matching examples and the randomized guar-
372
antee.
373
What if we also release all pair totals? Even ev-
374
ery indexed total together with accuracies at powers
375
of two through 64 can leave a deterministic reader
376
facing over 7.7 pp loss at K = 50. This is a worst
377
case on synthetic balanced pools (Appendix G).
378
T m Error (pp) Worst K
32 5 1.581763 32
32 9 0.053711 4
32 10 0.022237 7
64 10 0.050428 9
64 11 0.030805 5
Table 1: Exact minimax designs for rounded accuracies
given F1. Worst absolute errors are rounded up. Each
displayed size has a unique best fixed grid.
Theorem 3 (column count). To guarantee abso- 379
lute error at most 0.05 pp for every K requires, 380
beyond exact F1, eleven rounded values at T = 64 381
and ten at T = 32. For 64 the unique best eleven 382
locations are 383
2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63. 384
For 32 the best five are 2, 5, 10, 20, 30. 385
Table 1 gives the certified errors. A reader taking 386
the best estimate on the eleven-column grid loses 387
at most 0.062 pp at any desired budget. The grid 388
omits 64 itself. Its last report nearly isolates rank 389
one, and adjacent observations help remove the 390
contribution of rank two. 391
At width 32, ten columns including 32 plus the 392
pass rate guarantee decision loss below 0.05 pp at 393
every budget. 394
How we verify the optimum. For exact reports, 395
moving an observation toward a missing budget 396
without crossing another observation cannot hurt 397
recovery there. The analogous claim is false with 398
rounding. Our proof uses the exact result to lower- 399
bound whole ranges of choices and adds a pertur- 400
bation valid throughout each range. Appendix H 401
proves the ordering lemma and describes the finite 402
certificates. Arithmetic verification relies on that 403
lemma. 404
5 What a reader can certify 405
5.1 Two tables already in print 406
Our targeted screen found two recent preprints giv- 407
ing usable finite-pool expectations. Common al- 408
ternatives include sampled replays, plots without 409
numerical tolerances and pass@K for a generator. 410
These require different inputs or measure a differ- 411
ent quantity. We allow one unit of the last printed 412
place in either direction in both audits. 413
Choosing a rubric. Abdaljalil et al. (2026, Ta- 414
ble 8) compare Lenient, Moderate and Strict rubrics 415
5
on 20 prompts with 256 responses each. The
416
columns labeled Predicted integrate subset draws
417
and score ties. Moderate wins at two. Strict wins
418
at each displayed size from four onward. We allow
419
0.01 quality point of error on a 0–100 scale and use
420
a common but unknown F1.
421
Which column one reads already matters at four.
422
Their Observed replay scores favor Moderate over
423
Strict, 29.60 to 28.08. Their Predicted expectations
424
favor Strict, 29.16 to 29.04. Our question concerns
425
the latter quantity at sizes the authors did not print.
426
Strict must win at every size from six to 256.
427
At six, for example, Strict scores at least 29.8149
428
and Moderate at most 29.7977. The independent
429
intervals settle 245 of 247 missing decisions. An-
430
other table reports how frequently candidates tie at
431
the top. At least half the prompts have 125 or more
432
top ties under Moderate. Combining that constraint
433
with the five possible score levels proves that Strict
434
also wins at five (Appendix I).
435
At three our tool leaves the choice open. We
436
give two explicit panels of the stated dimensions,
437
common grades, tie sizes and reported frequency
438
statistics that reproduce the 24 printed expectations
439
to the stated precision and have different winners.
440
Moderate scores 28.578 in both. Strict scores either
441
28.525 or 28.592. This is an unavoidable but small
442
ambiguity on these prompts. We have no evidence
443
of a deployment decision by the authors.
444
Changing an instruction. Wang et al. (2026, Ta-
445
ble 7) report 15 changes in selection accuracy on
446
64-slot pools at K = 4, 16, 64. The change in
447
grade at a rank lies in [−1, 1] and is zero on aver-
448
age over ranks. Only 22 of 900 missing signs are
449
certified. For Sky-Qwen3 on Algorithm the loss
450
at 16 is 4.22 pp. Losses at 15 and 17 must exceed
451
0.96 and 1.16 pp respectively. At 32 the bounds
452
span both signs. Here we make no claim about how
453
many of the unresolved signs truly can reverse.
454
5.2 Would a different table help?
455
MATH. We specified a test before joining new
456
panels from an existing archive (Borobia et al.,
457
2026b,a,c). M1 and M7 have 1,000 and 733 sepa-
458
rate questions, 32 answers generated by Qwen2.5-
459
1.5B-Instruct and Qwen2.5-Math-7B respectively,
460
and four and two judges. Both include PRM and
461
Skywork 8B. Two smaller Llama panels reuse ear-
462
lier GSM8K and MATH questions. We knew prior
463
source results. We locked decisions from powers of
464
two before opening omitted budgets. The grid com-
465
Panel First Powers Even Design Ten
M1 7 20 25 28 31
M7 7 20 25 29 31
L-G 10 31 28 31 31
L-M 8 23 26 30 31
Table 2: Decisions certified within 0.1 pp of optimal on
masked tables, out of 31 including displayed columns.
First uses 2 through 6. Even uses 2, 10, 17, 24, 32. Pow-
ers and Design are given below. Ten uses the optimal ten
locations (Appendix H). All receive the pass fraction.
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
Figure 2: Conservative loss bound on M1. Marks at the
bottom indicate displayed sizes. The actual losses of
both recommendations and of interpolation were zero.
parison was prespecified, its optimality established 466
later. 467
Changing (2, 4, 8, 16, 32) to (2, 5, 10, 20, 30) 468
certifies more decisions on both new MATH pan- 469
els, also within each half separately (Table 2). 470
Among the 22 sizes absent from both tables, cer- 471
tified choices rise from 12 to 20 on M1 and from 472
12 to 21 on M7. At 25 on M1 the original table 473
allows up to 3.25 pp loss. The new one certifies 474
a winner (Figure 2). At three the original gives a 475
smaller bound. 476
Translation. The prespecified replication on 477
WMT22 failed. With three reported sizes, the de- 478
signed grids lower the largest bound from 64.36 479
to 11.02 pp compared with (2, 4, 8). Both certify 480
just the nine printed decisions out of 39. Neither 481
certifies a single omitted choice within 0.1 pp. Two 482
grids including the endpoint also fail. 483
Interpolation already chose correctly. Lin- 484
ear and log-linear interpolation, extending the fi- 485
nal value as a constant, picked a winner at every 486
budget on all these panels. On all four math and 487
reasoning panels, the leader at two also remains 488
optimal throughout. These are easy choices. An un- 489
informative report can still hurt. With only F1, F2 490
on WMT22, every metric’s full-budget interval is 491
[0, 1]. Our prespecified rule minimizes ρj, resolv- 492
6
ing ties alphabetically. On Chinese to English this
493
picks COMET-QE at 14, losing 7.79 pp against
494
COMETKiwi. Keeping the leader at two loses
495
nothing. The alphabetical fallback failed. We rec-
496
ommend abstaining when the bound is vacuous. If
497
a choice is unavoidable, interpolate within the ta-
498
ble and keep the last leader beyond it, labeling the
499
guess as uncertified.
500
6 What does reporting cost in practice?
501
6.1 When does the winner change?
502
The actual leaderboards. On each of the five
503
PPE tasks, the original pair winner also wins at 32.
504
Choosing by expected score over legal rematchings
505
or by mean within-row AUC gives the same answer.
506
We use all rows, the released error policy and the
507
original 13 judges.
508
Why distinguish three ways of testing pairs?
509
Consider a row with one passing answer among 32.
510
Only 31 of 496 possible pairs contain both grades.
511
A row with sixteen passes has 256 such pairs. PPE
512
tests five mixed pairs on either row. AUC uses all
513
mixed pairs but gives each row equal weight. Un-
514
der F2, the second row gets over eight times the
515
weight of the first in comparing judges. On IFEval
516
the released test and AUC pick InternLM2-7B. F2
517
picks Nemotron, which trails by 4.49 pp at 32 on
518
the same 512 rows.
519
In a retrospective census we examined 589
520
within-panel judge pairs across 16 panels from PPE,
521
AceMath, RewardBench 2 and an archive of veri-
522
fier scores (Appendix K). Of these, 525 maintain a
523
weak order at all budgets from two up. Only two
524
of the 64 crossing pairs lead by at least one point in
525
both directions. No reversal clears a 95% prompt
526
bootstrap band simultaneous over judges and bud-
527
gets within its panel. The panels share judges and
528
form a convenience sample.
529
Figure 3A repeats the IFEval comparison after
530
excluding the two rows with scoring errors. The
531
loss rises from 4.49 to 4.71 pp. Adding three Sky-
532
work Reward V2 judges on the same 510 rows
533
eliminates the loss. The new 8B Llama 40M vari-
534
ant leads at both budgets (Skywork AI, 2025a,b,e).
535
In a separate four-task prediction exercise, we pre-
536
dicted loss below one point on each task. GaoKao
537
violated it with up to 1.52 pp.
538
The weight of a question. On a 1,000-question
539
MATH panel (M1), Skywork leads PRM by 1.02
540
pp on mean AUC across the 739 mixed questions,
541
with a 95% interval spanning zero. Weighting by
542
mixed-pair frequency puts PRM ahead by 0.09 pp 543
at two. Selecting from all 32 gives PRM a 5.46 544
pp lead (Figure 3B). We predicted the direction of 545
growth before revealing later budgets. The gain 546
from using a different summary on new questions 547
was inconsistent (Appendix M). 548
A prospective test on translation. We locked a 549
test of choosing by AUC versus full-pool accuracy 550
using human evaluations from WMT22 (Freitag 551
et al., 2022). The task we introduce is to choose 552
one of six reference-free metrics to select a transla- 553
tion with no weighted errors. On 2,546 historical 554
segments the two rules use identical scores from 555
13–15 systems. Both choose UniTE-src in every 556
language direction. Their difference on the 1,958 557
held-out segments is therefore exactly zero. The 558
assessment winner nevertheless differs from the 559
historical choice in two directions, by 2.46 and 560
1.49 pp at full budget. The simultaneous 95% half- 561
width is 7.34 pp. Changing the evaluation objective 562
would not have resolved this transfer problem. 563
6.2 Which uncertainty prevents a decision? 564
Even a lead larger than the sampling error can be 565
hidden by a short report. Conversely it can certify 566
the winner of a race too close to distinguish on new 567
prompts. We count both cases retrospectively using 568
the same 16 panels. 569
For each size absent from a powers-of-two table, 570
compare the actual leader’s accuracy with its clos- 571
est rival. Does this gap exceed the panel’s simulta- 572
neous 95% paired prompt bootstrap half-width b? 573
Separately, can a reader certify a strict winner using 574
only the rounded table and exact pass rate? That re- 575
quires Lj > maxi̸=j Ui. A failed check leaves the 576
reader uncertain even when tighter bounds might 577
settle the question. 578
Full-data lead
Short table ≤ b > b
Unresolved 244 20
Certified 213 38
579
Only 58 of 515 omitted choices clear the prompt 580
band. In 20 of these the short table fails to certify 581
the winner. All 20 are sizes 20–29 on M1 and M7. 582
At the other extreme, 213 certified winners have 583
leads within the band. Repeated sizes are strongly 584
dependent and these counts describe this collection. 585
Does column placement matter here? For all 586
eleven 32-slot panels compare the same 22 omis- 587
sions per panel as in Section 5. With the same 588
7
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
A IFEval: which judge wins?
AUC 2 4 8 16 32
Metric or K on M1
−1
1
3
5
Gap
(pp)
Best-of-K
B MATH: PRM minus Skywork
Figure 3: Two ways to compare judges on fixed answers. (A) Three judges lead at different budgets on IFEval’s
510 complete rows. (B) On M1, Skywork leads on mean within-question AUC. The Qwen process reward model
(PRM) leads when selecting from two uniform slots. Its advantage grows to 5.46 points at 32. Both examples are
illustrative.
rounding and pass rate, moving the five columns
589
raises the number of certified strict winners from
590
138 to 193 out of 242. Of the 51 measured leads
591
above b, powers of two leave 18 choices open. The
592
new grid certifies all 18. Only seven of those 18
593
have a guaranteed lead above b, given the paired
594
band as additional information. Across all 242
595
choices that stronger count rises from two to 15.
596
All 15 are on M1, M7 and L-G (Appendix K). The
597
exercise measures what a reader can conclude from
598
a fixed report. It establishes no reduction in errors
599
on new questions.
600
Would a shape assumption help? Only 16 of
601
the 120 measured grade profiles are nonincreasing
602
in rank. Even on these 16, giving the reader mono-
603
tonicity, the pass-count histogram and exact F1, F2
604
leaves a median full-budget half-range of 9.25 pp
605
(Appendix J).
606
7 Related work
607
Pairwise tests can predict reranking performance
608
(Zhou et al., 2025; Malik et al., 2026), and their
609
limitations are well documented (Wen et al., 2025).
610
Dorner et al. (2026) relate selection from fresh
611
draws to a full ROC curve and give opposite limits
612
compatible with close early observations. Viola
613
(2026) bounds decision regret at fixed evaluator
614
agreement, including PPE. Wang et al. (2026, Ap-
615
pendix A) relate F2 to AUC and discuss why the
616
relation fails later. Theorem 1 holds the candidates
617
fixed and asks what survives even given every bal-
618
anced matching and its pooled total. It character-
619
izes all identifiable averages, including nonlinear
620
functions of the grade order.
621
Arbitrary rankings under different voting rules
622
have a long history (Saari, 1986). Here we rank
623
evaluators, each of which orders answers. The 624
circular argument relates to source-to-sink moves 625
(Pretzel, 1986; Develin et al., 2016). Sampled rec- 626
ommender metrics can reverse orderings (Krich- 627
ene and Rendle, 2020). With pass@K one asks 628
whether any answer passes. Fixed rollout counts 629
constrain moments of a latent success distribu- 630
tion (Dewasurendra, 2026; Singh and Singh, 2026). 631
Here the grades of all available answers are known. 632
The unknown is how a judge orders them. We build 633
on optimal recovery (Ettehad and Foucart, 2021) 634
to select and audit noisy observations of finite rank 635
means. 636
8 Conclusion 637
A reader can recover the circle of grades from every 638
balanced pair total and still miss which answer 639
comes first. On GPQA even sixteen early columns 640
leave the winner open, while two late ones settle it. 641
Report the expected grade at the intended size. 642
For reuse, publish mean grade by rank, the tie rule 643
and paired prompt uncertainty. A short table can 644
establish a winner on the evaluated answers. A 645
claim about new prompts also needs evidence that 646
the gap survives sampling variation. In our masked 647
tests interpolation already chose correctly. A sepa- 648
rate trial of spending more calls per question also 649
failed to improve selection (Appendix M). 650
Limitations 651
Our constructions permit arbitrary scalar orders. 652
The extreme score movements and the score-aware 653
pairing demonstrate logical possibilities. They pro- 654
vide no estimate of manipulation or typical model 655
changes. The target assumes fixed scores inde- 656
pendent of the competing set and uniform subsets 657
8
without replacement. Joint judges, majority voting,
658
fresh generations and changes in prompt distribu-
659
tion are outside the guarantee.
660
The optimal grids count columns at fixed preci-
661
sion and allow arbitrarily many prompts. A short
662
table is useful for readers with only published sum-
663
maries. Releasing a machine-readable curve is
664
simpler when feasible. The two published audits
665
depend on the stated interpretation of the printed
666
values. Their applicability to other tables is un-
667
known.
668
The empirical panels reuse related public model
669
families and graders. Scoring errors, grading con-
670
ventions, unobserved truncation, duplicate answers
671
and limited coverage can affect small gaps. The
672
masked analyses use existing public data. We can-
673
not rule out training overlap. Bootstrap intervals
674
are approximate, particularly for discontinuous se-
675
lection. No population prevalence follows from
676
this collection.
677
References
678
Samir Abdaljalil, Erchin Serpedin, and Hasan Kur-
679
ban. 2026. Best-of-N selection with discrete
680
judges: Exact analysis and rubric design. Preprint,
681
arXiv:2612.10757. Preprint, version 1. Appendix J.6,
682
Tables 7 and 8.
683
Allen Institute for AI. 2025a. reward-bench-2-results.
684
Hugging Face dataset, revision b19c703.
685
Allen Institute for AI. 2025b. RewardBench 2 Evalua-
686
tion Dataset. Hugging Face dataset, revision 7ff0885.
687
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten
688
Bosma, Henryk Michalewski, David Dohan, Ellen
689
Jiang, Carrie Cai, Michael Terry, Quoc Le, and
690
Charles Sutton. 2021. Program Synthesis with Large
691
Language Models. arXiv:2108.07732.
692
Hector Borobia, Elies Seguí-Mas, and Guillermina
693
Tormo-Carbó. 2026a. Quantized reward-model veri-
694
fiers in Best-of-N: candidate pools and verifier scores.
695
Hugging Face dataset, revision eaa2378.
696
Hector Borobia, Elies Seguí-Mas, and Guillermina
697
Tormo-Carbó. 2026b. Quantized reward-model ver-
698
ifiers in Best-of-N mathematical answer selection:
699
accuracy, memory and value retention. Manuscript
700
submitted to Neurocomputing.
701
Hector Borobia, Elies Seguí-Mas, and Guillermina
702
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code,
703
analysis plans and analysis scripts. GitHub reposi-
704
tory, tag v1.0-submission.
705
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian,
706
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias
707
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro
708
Nakano, Christopher Hesse, and John Schulman. 709
2021. Training Verifiers to Solve Math Word Prob- 710
lems. arXiv:2110.14168. 711
Mike Develin, Matthew Macauley, and Victor Reiner. 712
2016. Toric partial orders. Transactions of the Amer- 713
ican Mathematical Society, 368(4):2263–2287. 714
Pahan Dewasurendra. 2026. Extrapolation Is an As- 715
sumption: Sharp Limits for Pass@k Forecasting. 716
Preprint, July 24. 717
Florian E. Dorner, Yatong Chen, André F. Cruz, and 718
Fanny Yang. 2026. ROC-n-reroll: How verifier im- 719
perfection affects test-time scaling. In International 720
Conference on Learning Representations. 721
Mahmood Ettehad and Simon Foucart. 2021. Instances 722
of Computational Optimal Recovery: Dealing with 723
Observation Errors. SIAM/ASA Journal on Uncer- 724
tainty Quantification, 9(4):1438–1456. 725
Markus Freitag, Ricardo Rei, Nitika Mathur, Chi-kiu Lo, 726
Craig Stewart, Eleftherios Avramidis, Tom Kocmi, 727
George Foster, Alon Lavie, and André F. T. Martins. 728
2022. Results of WMT22 metrics shared task: Stop 729
using BLEU – neural metrics are better and more 730
robust. In Proceedings of the Seventh Conference 731
on Machine Translation (WMT), pages 46–68, Abu 732
Dhabi, United Arab Emirates (Hybrid). Association 733
for Computational Linguistics. 734
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, 735
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua 736
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How 737
to Evaluate Reward Models for RLHF. In Interna- 738
tional Conference on Learning Representations. 739
Ira Gessel and Gérard Viennot. 1985. Binomial deter- 740
minants, paths, and hook length formulae. Advances 741
in Mathematics, 58(3):300–321. 742
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and 743
Maolin Wang. 2026. Whether or Where? Tail Cal- 744
ibration Signals Finite-Budget Reward Hacking in 745
Best-of-N Selection. arXiv:2610.34375. 746
Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, 747
Zhen Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie 748
Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan 749
Liu, and Maosong Sun. 2024. OlympiadBench: A 750
Challenging Benchmark for Promoting AGI with 751
Olympiad-Level Bilingual Multimodal Scientific 752
Problems. In Proceedings of the 62nd Annual Meet- 753
ing of the Association for Computational Linguistics 754
(Volume 1: Long Papers), pages 3828–3850. 755
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul 756
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja- 757
cob Steinhardt. 2021. Measuring Mathematical Prob- 758
lem Solving With the MATH Dataset. In Proceedings 759
of the Neural Information Processing Systems Track 760
on Datasets and Benchmarks, volume 1. 761
9
Arian Hosseini, Xingdi Yuan, Nikolay Malkin, Aaron
762
Courville, Alessandro Sordoni, and Rishabh Agar-
763
wal. 2024. V-STaR: Training verifiers for self-
764
taught reasoners. In First Conference on Language
765
Modeling. Also available as arXiv:2402.06457,
766
doi:10.48550/arXiv.2402.06457.
767
Kevin Jamieson and Ameet Talwalkar. 2016. Non-
768
stochastic Best Arm Identification and Hyperparame-
769
ter Optimization. In Proceedings of the 19th Interna-
770
tional Conference on Artificial Intelligence and Statis-
771
tics, volume 51 of Proceedings of Machine Learning
772
Research, pages 240–248.
773
Zohar Karnin, Tomer Koren, and Oren Somekh. 2013.
774
Almost Optimal Exploration in Multi-Armed Bandits.
775
In Proceedings of the 30th International Conference
776
on Machine Learning, volume 28 of Proceedings of
777
Machine Learning Research, pages 1238–1246.
778
Walid Krichene and Steffen Rendle. 2020. On Sampled
779
Metrics for Item Recommendation. In Proceedings
780
of the 26th ACM SIGKDD International Conference
781
on Knowledge Discovery and Data Mining, pages
782
1748–1757.
783
Aitor Lewkowycz, Anders Andreassen, David Dohan,
784
Ethan Dyer, Henryk Michalewski, Vinay Ramasesh,
785
Ambrose Slone, Cem Anil, Imanol Schlag, Theo
786
Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy
787
Gur-Ari, and Vedant Misra. 2022. Solving Quantita-
788
tive Reasoning Problems with Language Models. In
789
Advances in Neural Information Processing Systems,
790
volume 35.
791
Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai
792
Fan. 2024. MARIO: MAth Reasoning with code
793
Interpreter Output – A Reproducible Pipeline. In
794
Findings of the Association for Computational Lin-
795
guistics: ACL 2024, pages 905–924.
796
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji-
797
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang
798
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork-
799
Reward-V2: Scaling Preference Data Curation via
800
Human-AI Synergy. In International Conference on
801
Learning Representations.
802
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and
803
Lingming Zhang. 2023. Is Your Code Generated
804
by ChatGPT Really Correct? Rigorous Evaluation
805
of Large Language Models for Code Generation. In
806
Advances in Neural Information Processing Systems,
807
volume 36.
808
LMArena. 2024. ppe-result-data. Hugging Face dataset,
809
revision e12638f.
810
LMArena. 2026. PPE: Scoring implementation.
811
GitHub repository, revision d10a92f.
812
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob
813
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and
814
Nathan Lambert. 2026. RewardBench 2: Advancing
815
Reward Model Evaluation. In International Confer-
816
ence on Learning Representations.
817
Albert W. Marshall, Ingram Olkin, and Barry C. Arnold. 818
2011. Inequalities: Theory of Majorization and Its 819
Applications, second edition. Springer. 820
Duy M. H. Nguyen, Archiki Prasad, Elias Stengel-Eskin, 821
and Mohit Bansal. 2025. LASeR: Learning to adap- 822
tively select reward models with multi-arm bandits. 823
In Advances in Neural Information Processing Sys- 824
tems, volume 38. 825
NVIDIA. 2025. AceMath-RewardBench. Hugging 826
Face dataset, revision 4dcc58e. 827
Oliver Pretzel. 1986. On reorienting graphs by pushing 828
down maximal vertices. Order, 3(2):135–153. 829
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack- 830
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju- 831
lian Michael, and Samuel R. Bowman. 2024. GPQA: 832
A Graduate-Level Google-Proof Q&A Benchmark. 833
In First Conference on Language Modeling. 834
Donald G. Saari. 1986. Symmetry, voting, and social 835
choice. Discussion Paper 712, Northwestern Univer- 836
sity. 837
Pranav Singh and Prashant Singh. 2026. What 838
Fixed-Rollout pass@k Evaluations Can Identify. 839
arXiv:2609.09245. 840
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.1- 841
8B. Hugging Face model card, revision cba2f84. 842
Skywork AI. 2025b. Skywork-Reward-V2-Llama- 843
3.1-8B-40M. Hugging Face model card, revision 844
412c425. 845
Skywork AI. 2025c. Skywork-Reward-V2-Llama-3.2- 846
1B. Hugging Face model card, revision b755d39. 847
Skywork AI. 2025d. Skywork-Reward-V2-Qwen3- 848
1.7B. Hugging Face model card, revision e51ea3e. 849
Skywork AI. 2025e. Skywork-Reward-V2-Qwen3-8B. 850
Hugging Face model card, revision 6f19fde. 851
Yuhe Sui and Yingzhi Tang. 2026. Certify the Decision, 852
Not Every Score: Exact Top-k Selection from Few 853
Evaluations. arXiv:2610.14996. 854
Michele Viola. 2026. Ninety-Six Percent Correct: What 855
an Evaluator’s Agreement with Reality Guarantees 856
About Decision Regret. arXiv:2611.41627. 857
Xiaoyang Wang, Tianrui Wang, and Christo- 858
pher C. Yang. 2026. The Harm Audits Can’t 859
See: How Reward-Model Bias Reaches Users. 860
arXiv:2612.02240. 861
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, 862
Abhranil Chandra, Shiguang Guo, Weiming Ren, 863
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max 864
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang 865
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More 866
Robust and Challenging Multi-Task Language Un- 867
derstanding Benchmark. In Advances in Neural In- 868
formation Processing Systems, volume 37. 869
10
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu,
870
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and
871
Le Sun. 2025. Rethinking Reward Model Evaluation:
872
Are We Barking up the Wrong Tree? In International
873
Conference on Learning Representations.
874
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng
875
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong,
876
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui,
877
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com-
878
prehensively Benchmarking Reward Models in LLM
879
Alignment. In International Conference on Learning
880
Representations.
881
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha
882
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and
883
Le Hou. 2023. Instruction-Following Evaluation for
884
Large Language Models. arXiv:2311.07911.
885
A Checking the two rankings
886
A.1 Independent orders on GPQA
887
Choose any two rankings of the 13 judges.
888
1. A single rematching of the original occur-
889
rences gives the first ranking on the archived
890
scores.
891
2. A completion gives the second ranking at 32.
892
It preserves both additional summaries and
893
every score used by every such rematching.
894
Both winners can lead by at least 5 pp. Each test
895
works with every completion we construct, giv-
896
ing (13!)2 combinations. This counts possibilities.
897
Their likelihood is a separate question.
898
Fix the scores and change the opponents.
899
Within each row hold the passing slots in place.
900
Permute failing slots separately on each side of the
901
display, preserving the histogram of how often ex-
902
act slot pairs repeat. The same test goes to every
903
judge. This uses 4,330 distinct slots out of 16,384.
904
There are 9,550 legal choices summed over rows.
905
For each possible leader our certificate gives a
906
base test on which it is 139 decisions ahead of
907
twelve tied rivals. For each rival there are eleven
908
row changes, each giving that judge one extra win
909
and changing no other count. All 132 rows are
910
distinct. Give the desired runner-up eleven changes,
911
the next rival ten, and so on down to zero. The
912
winning gap is 128/2560 = 5%. Adjacent ranks
913
below second are separated by just one decision.
914
This guarantee is sharp. For each ordered pair
915
of judges, sum the largest attainable advantage on
916
each row. The smallest of these 156 bounds is 139.
917
Request the corresponding judges in first and last
918
place. Eleven decisions are needed between second
919
and last, leaving at most 128 for the winner’s lead.
920
A certificate for the entire order. Let cj = 921
512F32, possibly fractional because of ties. Each 922
judge admits at least 48 disjoint swaps gaining 923
one unit each, and separately at least 50 losing 924
one each. Assign the judges integer parts ⌊cj⌋ of 925
203, 204, . . . , 214 from last to runner-up, and 241 926
for the leader. The archived integer parts range 927
from 198 to 246. At most 43 swaps per judge suf- 928
fice. The smallest first-place difference over these 929
assignments is 157/6 units, or 5.11 pp. The small- 930
est adjacent difference is 1/6 unit. 931
We check all 13 placements for each of 13 932
judges. Combining the 169 checks is valid because 933
columns can vary independently. No swap touches 934
a score error row, a repeated prompt–answer text, a 935
displayed slot or a tie block. At most 86 of 16,384 936
entries per judge change, but each moves from one 937
extreme to the other. The checks below also cover 938
a same-generator variant. 939
A.2 Checking the certificates 940
Original test. We pin the PPE result archive and 941
board (LMArena, 2024, 2026). Align question and 942
generator keys, verify identical grade vectors and 943
displayed pairs across models and check agreement 944
of all files with answer text. Exclude the verbosity 945
control. As in the source scorer replace each error 946
by the minimum valid value in its model file. This 947
affects four cells. For every allowable assignment 948
count passing wins using the right-hand tie rule. 949
The original assignments reproduce the board. 950
For each row form the sorted set of joint credit 951
vectors. A vector contains the 13 models’ inte- 952
ger wins, zero to five each. Distinct assignments 953
giving the same vector are interchangeable for ex- 954
istence. Across rows there are 5,769 such vectors 955
after within-row deduplication. Sort the rows lexi- 956
cographically by these sets. The 32,862-byte proof 957
supplies the ordinals of the base and optional alter- 958
native vector in each row for each leader. Check 959
the base differences, then subtract the two vectors 960
on each switch row. The verifier allows a common 961
shift to all counts plus one extra win for a single 962
rival. The common shift is zero for all 13 · 132 963
switches. Verify the counts and the upper bound 964
described in the text. No integer optimizer is re- 965
quired. 966
How large a change? In a separate cost calcula- 967
tion, overtaking the released leader with the runner- 968
up requires rematching at least 19 rows. Reversing 969
the full order takes 169. Resolve the released tie 970
11
by fixed priority before reversing. With the same
971
score access, one could instead drop 12 or 93 rows,
972
respectively, or replace 5 or 43 rows with second
973
copies of retained rows. Only rematching leaves
974
exposure intact. These are different interventions.
975
The number of changed rows alone does not put
976
them on equal footing. Giving half credit for ties
977
on the original test permits a sharp guaranteed first-
978
place lead of 267/5120, about 5.21 pp, across all
979
orders.
980
Score exchanges. Freeze the 4,330 distinct
981
slots used by original comparisons, all repeated
982
whitespace-normalized prompt and answer pairs
983
and all rows with any score error, 4,445 slots in the
984
union. For each model enumerate pairs of eligible
985
unique extrema. Require equal pass counts and
986
equal grades of the exchanged slots. A swap must
987
place the high score strictly above the other row’s
988
maximum and the low one below the first row’s
989
minimum. It must change one row’s expected top
990
grade by a full unit and the other’s by zero. We
991
verify both possible display sides on every edge.
992
All tie blocks and unedited scores remain fixed.
993
Sort by increasing absolute difference of ex-
994
changed scores and then by row and slot indices.
995
Take disjoint pairs greedily for each sign separately.
996
Recheck simultaneous exchanges and the score
997
multiset by pass count and grade, and integrate
998
top ties with rational arithmetic. With the added
999
constraint of a common generator within each ex-
1000
change we still obtain every order by setting the
1001
integer parts to 210, . . . , 221, 231. The minimum
1002
lead is 1.79 pp. The unrestricted generator proce-
1003
dure also gives a common range of integer parts
1004
286 through 308 on IFEval. The same sufficient cri-
1005
terion falls short on MATH, MBPP+ and MMLU-
1006
Pro. We make the joint empirical claim only on
1007
GPQA.
1008
A lower bound on exchanges. Among same-
1009
grade swaps with an integer net change in each
1010
judge’s total, 43 is necessary for guaranteeing a
1011
five-point first-place gap for every permutation. A
1012
swap moves one score up and another down, so the
1013
total can move by at most one unit. Index judges
1014
from zero in lexicographic archive order. Consider
1015
the order from last to first
1016
1, 9, 3, 2, 12, 11, 10, 6, 5, 4, 7, 0, 8.
1017
Keep the bottom at its original total and increase
1018
strictly by the least possible amount retaining each
1019
next judge’s original fractional part. Require a final 1020
jump of at least 25.6. This forces the top judge to 1021
improve by 85 units. With at most q exchanges per 1022
judge, the bottom could fall by q and the top rise by 1023
q, so 2q ≥ 85. The integer restriction is important. 1024
The tail gaps need only be positive. 1025
The sixteen-column test. Use the same eligible 1026
exchanges, with both signs allowed. A mixed- 1027
integer program selects disjoint row pairs for a 1028
target change while keeping every rounded mean 1029
fixed. The candidate exchanges induce linear 1030
changes in the mean grade at each rank. We store 1031
only ordinals of those effects among sorted groups 1032
of eligible swaps, with a second index inside a 1033
group. Verification uses no optimization. Recon- 1034
struct each exchange, check disjointness, check the 1035
pair invariants separately by sign and recompute 1036
(1) exactly on every resulting column. Round each 1037
percentage to nearest with ties to even. The differ- 1038
ences in Figure 1 are computed before rounding. 1039
Completion A uses ten and eight exchanges, B uses 1040
21 and 36. The proof requires feasibility alone. No 1041
minimality or probability claim is attached to these 1042
particular counts. 1043
The unrounded leads at three are 1.701227 and 1044
1.703964 pp to six decimals. If each model agreed 1045
to three decimal places across assignments, their 1046
leads could differ by at most 0.002 pp. Distin- 1047
guishing these two constructions does not prove 1048
identification at higher precision. 1049
B A balanced example for any number of 1050
judges 1051
For J ≥ 2 judges use J −1 pairs of rows, each with 1052
p = J + 1 slots of each grade. The following syn- 1053
thetic construction permits an arbitrary common- 1054
test order and an independent order holding simul- 1055
taneously at all budgets 3, . . . , 2p. It preserves 1056
even the total for each matching on each individual 1057
row and each judge’s pooled score distribution by 1058
grade. 1059
Index both grades by 1, . . . , p. On the first 1060
row of each pair give judge j grade sequence 1061
1 0p−11p−10, passing slot j first and failing slot 1062
j last. A perfect matching scores one win if it 1063
matches j to j, two otherwise. To break exactly a 1064
desired subset of the first J diagonals, cycle those 1065
indices with the spare index p. Give each judge any 1066
number from zero to J − 1 of extra wins, indepen- 1067
dently. This realizes the requested test order. Give 1068
all judges identical orders on the companion rows, 1069
12
with grade sequence (10)p.
1070
Move the first 10 of a focal row to the end. Its
1071
two changes cancel in every matching since the
1072
moved slots have equal degree. Move the compan-
1073
ion’s last 10 to its beginning. The companion’s
1074
grade sequence is unchanged. Use scores 3 and 2
1075
on the focal prefix, −1 and −2 on the companion
1076
suffix, all others distinct within (0, 1). Exchanging
1077
the two passing scores and the two failing scores
1078
implements the moves and preserves the pooled
1079
distributions.
1080
With wi = wKi the focal row loses
1081
w1 − wp−1 − wp + w2p−2 > 0
1082
for each K ≥ 3. Compare the first p−2 successive
1083
drops to the p − 2 drops starting at p. They de-
1084
crease weakly, with a strict initial drop. All judges
1085
start with identical grade sequences. Giving them
1086
distinct counts of moves sets the second order inde-
1087
pendently of the first. This example concerns row
1088
totals. Individual wins on every edge would reveal
1089
how many failures precede each pass and fix the
1090
entire grade sequence.
1091
B.1 Every nonempty set of solved questions
1092
Use a separate copy Ci, Di of the blocks from Sec-
1093
tion 2 on each row. Give the slots distinct integer
1094
scores decreasing across the entire sequence
1095
C1D1C2D2 · · · CnDn.
1096
Initially every row solves. To leave s solved, let
1097
r = n−s+1. For each i < r give row i the scores
1098
from Ci+1 in place of Ci, preserving grade and
1099
position within the block. Give row r the scores of
1100
C1. Leave every other block in place. For i < r,
1101
Di now outranks Ci+1, so exactly those r − 1 rows
1102
fail. Reindexing the rows of scores onto fixed slots
1103
of the same grades realizes any subset of size s. All
1104
matching totals remain a in each row.
1105
Conversely, even if the largest score occurs in
1106
multiple rows, one of its disclosed grades must oc-
1107
cur on top somewhere by strict within-row scoring.
1108
Thus at most 2n − 1 sets are possible. The largest
1109
possible range of full-pool accuracy given the two
1110
multisets is 1−1/n. Our report attains both bounds.
1111
With the same construction for each judge, their
1112
choices of solved sets are independent on the same
1113
answers.
1114
The two judges. For a row CD with T = 2m,
1115
let
1116
Ua(K) = 1 −
(︁T−a
K
)︁
−
(︁m−a
K
)︁
(︁T
K
)︁ .
1117
Success requires sampling a leading pass or only 1118
trailing passes. Complementation gives 1 − 1119
Um−a(K) on DC. Average the two formulas with 1120
weights s/n, 1 − s/n. Setting n = m = 16 and 1121
a = 15, 14 respectively gives the following differ- 1122
ences in pp. 1123
Solved by A, B K = 2 3 8 32
16, 1 +3.23 +11.21 +41.40 +93.75
1, 16 +3.23 −1.79 −23.09 −93.75
1124
The supplemental patterns.py verifies all 32 1125
budgets directly by counting subsets, and verifies 1126
constancy across all matchings via identical rows 1127
or identical columns of each binary comparison 1128
matrix. This construction preserves only the stated 1129
reports. It does not preserve scores on specified 1130
pairs as in GPQA. 1131
C Proof of Theorem 1 1132
Recovering a circular grade order. Keep the 1133
number of rows and their labeled slots fixed. Each 1134
pass beats a suffix of the failures in strict score 1135
order. Consequently the number of failures preced- 1136
ing each pass determines the linear grade sequence, 1137
even though the order of the passes among them- 1138
selves may be unknown. Modulo N these counts 1139
instead specify gaps between cyclically consecu- 1140
tive failures, up to a common choice of origin. 1141
Averaging over uniformly paired copies reveals 1142
the sum of C across rows up to the known factor 1143
L/(PN). We first show how to read the circle on 1144
a single row. 1145
Let Aij be the win of pass i against failure j, 1146
and let qi be the sum across that pass’s grid row. 1147
Compare two tests that exchange the opponents of 1148
passes i, h between failures j, ℓ. They agree every- 1149
where else. Such tests exist because after reserving 1150
the two edges one can freely pair all remaining 1151
copies. Summing the observed differences over ℓ 1152
gives 1153
∑︂
ℓ
(Aij − Aiℓ − Ahj + Ahℓ) 1154
= N(Aij − Ahj) − (qi − qh). 1155
Reduction modulo N eliminates the unknown first 1156
term. Now N − qi counts failures above i. Place 1157
the N failures around a circle. Set a reference pass 1158
in an arbitrary gap. The recovered differences say 1159
how many failure positions away to put every other 1160
pass. Only the grades matter, so the order of passes 1161
within a gap is immaterial. For example, with three 1162
13
failures the counts zero and three both place a pass
1163
between the last and first failures. The report re-
1164
covers this gap but does not reveal on which side
1165
of the cut the pass lies. If either grade occurs once
1166
there is only one circle. This proves sufficiency.
1167
Why the increment is constant. Write R for a
1168
left rotation by one. Select any grade words u, v
1169
with the given counts and with first slot passing.
1170
Assign distinct scores to the labeled slots of two
1171
rows to realize (u, Rv). Compare this with (Ru, v),
1172
moving the first slot of row one to the end and the
1173
last slot of row two to the front. All other rows
1174
agree. For the additional score disclosure choose
1175
the first moved score above all others and the sec-
1176
ond below all others. Exchange those two numbers.
1177
Both belong to passes, so the two pooled multi-
1178
sets agree. Every indexed test loses L/P wins
1179
on row one and gains exactly L/P on row two,
1180
since only comparisons involving the moved slots
1181
change. The two reports are identical. Identifica-
1182
tion of the mean of f implies
1183
f(Ru) − f(u) = f(Rv) − f(v).
1184
This common increment is d1. The same construc-
1185
tion with both leading slots failing yields d0, ex-
1186
changing the roles of the two grades. A full rotation
1187
gives Pd1 +Nd0 = 0. The corresponding changes
1188
in C are −N and P, so f − (d0/P)C is constant
1189
around each circle.
1190
Linear weights. Rotate a leading slot of a grade
1191
that occurs at least twice. The remaining slots
1192
contain both grades. Swapping a pass and a fail-
1193
ure anywhere in this tail must leave the rotation
1194
increment unchanged. Their coefficients in that
1195
increment are successive differences of the original
1196
weights. Hence all such differences are equal. The
1197
converse follows from C =
∑︁
i(T − i)yi −
(︁P
2
)︁
.
1198
The two-slot case is immediate. In (1) only the first
1199
two weight vectors are affine. □
1200
D Randomization and new prompts
1201
The GPQA construction uses the reward scores
1202
to choose opponents. Under independent uniform
1203
draws from the distinct legal assignments on each
1204
row, the released runner-up strictly overtakes the
1205
leader about 1.4 times per million. Convolving
1206
the row differences and summing over rivals gives
1207
an upper bound of 1.514 per million for any strict
1208
overtake.
1209
Held-out choices. We choose a judge on four 1210
fifths of the prompts and measure its best-of-32 1211
accuracy on the remaining fifth. Over 20 five-fold 1212
partitions of PPE’s IFEval, two independent ran- 1213
dom tests choose different judges 25.59% of the 1214
time. On 6.91% of held-out rows one judge suc- 1215
ceeds and the other fails. Improvements and harms 1216
largely offset. Replacing one random test by its 1217
exact average increases accuracy from 64.45% to 1218
64.77%. On three of five tasks we observe no win- 1219
ner changes. 1220
Resampling the selection prompts can change 1221
the conclusion again. The gain from averaging 1222
falls to 0.018 pp when we bootstrap those prompts. 1223
Much of the apparent sensitivity to opponents de- 1224
pends on which prompts we drew. 1225
Protocol. For the random GPQA calculation re- 1226
tain multiplicities of distinct legal assignments, 1227
even if they lead to identical win counts. Each 1228
row contributes the distribution of an integer dif- 1229
ference in [−5, 5] for the specified pair of models. 1230
Convolve across rows and sum the probabilities 1231
of strictly positive differences against the released 1232
leader. Summing these tail probabilities across 1233
rivals gives the union bound. Uniformity is a sensi- 1234
tivity law conditional on the reported occurrences. 1235
Group equal prompts after whitespace normal- 1236
ization. Every split holds out all generators of each 1237
test prompt. Keep the same shuffled partitions and 1238
all the same models across methods. Break selec- 1239
tion ties by model identifier. Draw 1,024 common 1240
independent pairing files per task, compare all dis- 1241
tinct draws and average over folds weighted by 1242
held-out row count. Consider equal winner iden- 1243
tities to agree. Break ties using a single uniform 1244
random priority over slots shared by both selected 1245
judges on each held-out row. Integrate their correct- 1246
ness disagreement over that shared order exactly. 1247
For the prompt control resample selection clus- 1248
ters with replacement at fixed released opponents. 1249
These comparisons are exploratory. Repeated folds 1250
reuse questions. 1251
For a second analysis take two independent boot- 1252
strap draws of the selection prompts and two inde- 1253
pendent draws of the entire opponent file. Evaluate 1254
all four combinations. Copies of a prompt in a 1255
bootstrap draw reuse its file. Let DP , DO, D de- 1256
note the probabilities of different winners when 1257
changing just the prompt draw, just the opponent 1258
file, or both respectively. The interaction on this 1259
disagreement scale is DP + DO − D. This fol- 1260
14
lows by encoding the winner as a unit coordinate
1261
vector and using half the squared distance between
1262
independent copies as the disagreement indicator.
1263
The variance decomposition for two independent
1264
inputs leaves the interaction in both single-input
1265
resampling effects. Estimate with 16 independent
1266
batches of 128 draws per fold. On IFEval the three
1267
estimates are 65.61, 30.05 and 68.02 percent. This
1268
comparison resamples prompts even when evaluat-
1269
ing the opponent effect. The earlier 25.59% keeps
1270
the original selection sample.
1271
The prompt-only comparison at the released pair-
1272
ing gave 16.91% grade disagreement. With the
1273
bootstrap draw fixed and opponents varied, 27.64
1274
of the 30.05 points of winner disagreement are in-
1275
teraction by this identity. The gain from averaging
1276
opponents is 0.018 pp under prompt resampling
1277
and 0.32 pp conditional on the original folds. The
1278
two estimates use different laws for the selection
1279
sample.
1280
E Translation controls
1281
Use the WMT22 MQM segment scores (Freitag
1282
et al., 2022). Eligibility requires all metrics and
1283
grades for every retained machine output. Ex-
1284
clude references and the English–German outlier
1285
excluded by the archive. Keep duplicate slots and
1286
constant-grade segments. All six metrics score
1287
translations without a reference. The roster is
1288
COMETKiwi, COMET-QE, MATESE-QE, MS-
1289
COMET-QE-22, REUSE and UniTE-src.
1290
Group documents and equal normalized sources
1291
across directions before a deterministic hash split.
1292
Exclude components linked by source to later
1293
WMT years previously studied. The final split has
1294
201 history and 195 assessment components. We
1295
knew results from other years. Freeze the historical
1296
choices and three-column designs before creating
1297
the short tables on the assessment panel. Give each
1298
procedure its own rounded columns and the exact
1299
pass rate. Lock recommendations before revealing
1300
omitted values. Check actual outcomes against the
1301
intervals. A second implementation reconstructed
1302
all 252 curve cells and all fifteen table audits.
1303
Historical decisions use 164,484 metric reads
1304
across mixed segments. A homogeneous segment
1305
has known grade under any selection. Average seg-
1306
ments equally per direction and directions equally
1307
for the primary contrast. Bootstrap the linked as-
1308
sessment components jointly with 20,000 draws,
1309
centering the pairwise differences at the sample
1310
values and taking the 95th percentile of the max- 1311
imum absolute deviation across metrics, budgets 1312
and directions. On assessment, UniTE-src leads in 1313
English–German and COMETKiwi in the other di- 1314
rections. All three leaders persist from two through 1315
the full pool. 1316
The grids at widths 13, 15 and 14 are (2, 6, 12), 1317
(2, 7, 14) and (2, 6, 13). Choose these by com- 1318
paring recovery bounds on all triples containing 1319
two. The alternative evenly spaced grid includ- 1320
ing endpoints gives worst loss bound 15.62 pp, and 1321
(2, 4, T) gives 22.86 pp. The reporting test required 1322
both a lower maximum bound and an increase in 1323
certified choices, with no direction losing more 1324
than one. The historical choice test required a gain 1325
of at least one point with positive lower interval 1326
endpoint. Both failed. 1327
F Examples and the observation model 1328
How large can the ambiguity get? Read the two 1329
hexadecimal integers 1330
8D707E905E5B845E 1331
87607EA05ED7814F 1332
as 64-bit strings, most significant bit first. For each 1333
string y, write r for its left rotation by eight slots. 1334
Make two questions. Judge A’s grade orders are 1335
y, 1 − r and judge B’s are r, 1 − y. Every word 1336
has 32 passes. On the first question move the first 1337
eight labeled slots to the bottom, and on the second 1338
move the last eight to the top. Each moved block 1339
contains four passes. The change on every perfect 1340
matching is zero on each question. Each top grade 1341
for A is one and each for B is zero. 1342
For an integer check let ai be the sum of A’s four 1343
bits at position i and 1344
dk =
64
∑︂
i=1
(ai − 2)
(︃
64 − i
k − 1
)︃
. 1345
Check 5000|dk| <
(︁64
k
)︁
for k = 1, . . . , 16. A’s 1346
accuracy is 1/2 + dk/(4
(︁64
k
)︁
), and B’s is its com- 1347
plement. The maximum departure from half on this 1348
prefix is 0.004988 pp or less. Only the displayed 1349
means are equal at all these budgets. 1350
Many good ranks do not remove the ambiguity. 1351
Take T = 4d and three questions. For each of the 1352
following words replace a bit by d distinct slots of 1353
that grade. The first two words are 1100, 1010. The 1354
third can be either 1001 or 0110. The difference is 1355
a balanced rotation preserving all matching totals. 1356
15
Mean grades in the four blocks are (1, 1
3, 1
3, 1
3) or
1357
(2
3, 2
3, 2
3, 0). Both are nonincreasing and have AUC
1358
3/4. The full-budget gap is 1/3.
1359
Mixed-grade ties. With two passes scored 5 and
1360
1 and three failures scored 4, 3 and 2, half of the
1361
comparisons are wins for any equal-exposure file.
1362
Tying all five scores gives the same half-credit re-
1363
port. The expected top grade changes from 1 to 2/5.
1364
Tied credits can therefore break the circular-word
1365
lemma. For the constructions we need only the for-
1366
ward fact that a rotation at a tie boundary shifts each
1367
file by the same amount. Moving one complete tied
1368
block is equivalent to moving its members with a
1369
strict internal priority and restoring their ties. Their
1370
internal pair outcomes are unchanged and cancel.
1371
G Recovering a curve and selecting a
1372
judge
1373
Full statement of Theorem 2. Let S be the m
1374
reported locations in addition to the exact F1. Let
1375
each report have absolute error at most e, with
1376
e = 1/20000 for the printed percentages. Take
1377
the supremum over arbitrary mixtures of rows. Let
1378
D = S ∪ {1} and v(c) = wk −
∑︁
s∈D csws. The
1379
minimax error for the whole curve is maxk Bk,
1380
where
1381
Bk = min
c
{︄
1
2∥v(c)∥1 + e
∑︂
s∈S
|cs|
}︄
(2)
1382
= max
z
wkz subject to
1383
∥z∥∞ ≤ 1
2, w1z = 0, |wsz| ≤ e (s ∈ S).
1384
For J ≥ 2 judges with independent permissible
1385
scores on common balanced pools of even width,
1386
the minimax loss relative to choosing the best judge
1387
at k is 2Bk for a deterministic reader and 2(1 −
1388
1/J)Bk in expectation for a randomized one.
1389
Proof. The scalar duality is a specialization of
1390
optimal recovery with noisy information (Ette-
1391
had and Foucart, 2021). Estimate Fk by 1/2 +
1392
∑︁
s∈D cs( ˆ︁
Fs − 1/2). Applying the residual to
1393
x − 1/2 and bounding the report errors gives (2).
1394
Linear program (LP) duality yields the maximum.
1395
The profiles 1
21 ± z have indistinguishable reports
1396
centered at 1/2. For literal rounding, shrink z
1397
slightly toward zero to avoid boundaries. Hence
1398
the error is a supremum under either convention.
1399
Any rational profile is realizable by a finite mix-
1400
ture of binary lists. For these two profiles and even
1401
T, each question can have exactly T/2 passes. Ver- 1402
tices of the box with this sum are binary since two 1403
fractional coordinates can be perturbed in opposite 1404
directions and one is impossible. Clear denomina- 1405
tors and rank the same labeled slots strictly. The 1406
lower example can require many questions. 1407
Choosing the largest estimate loses at most 2Bk. 1408
Place the high profile on the judge selected least 1409
often, the low profile on all others. This gives 1410
both lower bounds. A matching randomization 1411
assigns probability proportional to the excess of 1412
each estimate over a threshold chosen so that the 1413
excesses sum to 2Bk as shown below. □ 1414
The all-half transcript also proves that determin- 1415
istic adaptive requests cannot reduce worst-case 1416
curve error. Follow that transcript, then apply the 1417
lower bound to the resulting grid. This excludes 1418
a publisher who sees the values first and uses the 1419
locations themselves to encode extra information. 1420
If all pair files are also available. The error can 1421
improve, but in the worst case by at most a factor 1422
two beyond free exact F1, F2 for any fixed grid on 1423
balanced binary pools. The sharp formula replaces 1424
the residual norm by a maximum over rotations 1425
(Appendix G). For example, even with every in- 1426
dexed file and rounded powers of two up to 64, 1427
worst-case error at K = 50 exceeds 3.85 pp. The 1428
following table-only results require no pair reports. 1429
Randomization in Theorem 2. Write B = Bk 1430
and let cj estimate judge j within B. If B = 0 1431
choose a maximizer. Otherwise choose τ so that 1432
∑︁
j(cj − τ)+ = 2B, and take pj = (cj − 1433
τ)+/(2B). Against any true best judge i the ex- 1434
pected loss is at most 1435
ci −
∑︁
j pjcj + 2B(1 − pi) 1436
≤ τ −
∑︁
j pjcj + 2B 1437
= 2B(1 −
∑︁
j p2
j ) ≤ 2B(1 − 1/J). 1438
The error on i enters with weight 1 − pi. This 1439
explains the improvement over simply taking the 1440
largest center. On a particular table the randomized 1441
robust rule minimizes over the simplex the maxi- 1442
mum over i of (1 − pi)Ui −
∑︁
j̸=i pjLj. This is 1443
sharp when endpoint choices for different judges 1444
are jointly feasible, and conservative otherwise. 1445
Compatibility with every indexed file. Use a 1446
common even T, P = N = T/2, strict rankings 1447
and a fixed display grid. Include 1, 2 as free exact 1448
reports. The first follows from class counts, the 1449
16
second from the complete indexed table. Give the
1450
remaining locations tolerance es and set e1 = e2 =
1451
0. Let Rc be rotation by c and define
1452
D = conv{(I − Rc)y},
1453
over all 0 ≤ c < T and balanced binary words. For
1454
difference vector d the exact minimax error is
1455
Bfile
k = 1
2 max
d∈D
wkd subject to
1456
|wsd| ≤ 2es (s ∈ D). (3)
1457
Indeed two admissible arrays have difference in D
1458
by Theorem 1’s proof. Maximize this difference
1459
and divide by two for the midpoint bound.
1460
For attainability, realize any rational mixture us-
1461
ing the two orders y, Rcy on the same slots. Add a
1462
twin with orders 1 − Rcy, 1 − y, a reverse rotation.
1463
This centers the profiles at 1
21 ± d/2. Changes
1464
on any row are constant across assignments. The
1465
constraint w2d = 0 makes these changes cancel
1466
in the aggregate since every question has the same
1467
counts. Both arrays now admit the same all-half nu-
1468
merical table. Rational shrinkage deals with literal
1469
rounding. This also supplies a common two-valued
1470
transcript for the decision lower bound.
1471
To evaluate the LP, put mixture mass λc on ro-
1472
tation c. Write d =
∑︁
c(I − Rc)ac, 0 ≤ aci ≤ λc,
1473
∑︁
i aci = Pλc,
∑︁
c λc = 1. Sufficiency follows
1474
by the fixed-sum vertex argument. In the dual of
1475
(3) replace the norm in (2) by the support function
1476
hD(v), the largest sum of P entries of v − R⊤
c v
1477
maximized over c. The resulting predictor uses
1478
the midpoint of the range of the residual on each
1479
observed circle, averaged over questions, plus the
1480
linear combination of reports. The maximum range
1481
over circles equals hD(v).
1482
For the same exact F1, F2 and other tolerances,
1483
1
2Bk ≤ Bfile
k ≤ Bk. Indeed any table-only witness
1484
z gives a mixture of balanced words with mean
1485
1/2 + z. Use these words and their uniform ro-
1486
tations, whose mean is 1/2. This gives d = z in
1487
(3). At T = 64, k = 50, with powers of two and
1488
free exact F1, F2, the primal and dual certificates
1489
put 100Bfile
k strictly between 3.85904 and 3.85905.
1490
The comparison is for worst-case transcripts. For
1491
two judges give both the same matching reports
1492
and printed columns. Each can independently take
1493
either of the two compatible score orders on the
1494
same labeled answers. Give the lower profile to
1495
the judge chosen by the deterministic rule and the
1496
higher one to its rival. Their gap approaches 2Bfile
k ,
1497
exceeding 7.7 pp in this example. This argument 1498
applies to equal reported values across judges. An 1499
actual report can be more informative. 1500
H Verifying the optimal designs 1501
How to prove optimal placement. There are 1502
over 127 billion ten-column choices at 64. We can 1503
reject entire ranges at once. In reverse rank order 1504
W has nonnegative minors (Gessel and Viennot, 1505
1985). This gives an ordering result for exact obser- 1506
vations. Moving a reported budget toward a target 1507
without crossing any other report can only decrease 1508
or preserve the target’s worst error. We prove this 1509
below using signs of interpolation coefficients. 1510
The result can fail with rounding. Instead con- 1511
sider a range of ordered grids with a common 1512
omitted k in a gap. Move each observation as 1513
close as possible to k within the range. An exact- 1514
observation lower bound b at this closest grid works 1515
throughout the range. To restore rounding, pick a 1516
perturbation h with zero mean, ∥h∥∞ ≤ 1/2 and 1517
|wsh| ≤ e for every possible report in the range. 1518
Then 1519
Bk ≥ (1 − 2∥h∥∞)b + |wkh|. 1520
Indeed, scale the noiseless witness for each grid 1521
and add ±h with matching sign. The result satisfies 1522
all constraints of Theorem 2. 1523
Splitting unresolved ranges recursively gives a 1524
proof with 497 leaves for ten columns and 1,582 1525
for eleven. Rational predictors bound the error 1526
above at every k. All leaves match or exceed this 1527
bound somewhere, with equality confined to the 1528
proposed grid. Two separate programs check the 1529
finite certificates using exact arithmetic conditional 1530
on the following analytic argument. 1531
We give the proof underlying the small certifi- 1532
cates for Theorem 3. In this section columns run 1533
in reverse rank order j = 0, . . . , T − 1. After 1534
positive row scaling, W becomes the upper Pas- 1535
cal matrix Pij =
(︁j
i
)︁
with zero-based row index 1536
i. It is totally nonnegative (Gessel and Viennot, 1537
1985). Indeed P = exp U for the upper shift with 1538
Ui,i+1 = i+1. Every minor of I+U/n is nonnega- 1539
tive since only the ordered matching can contribute. 1540
Apply Cauchy–Binet to (I + U/n)n and pass to 1541
the limit. 1542
A common signed extremizer. Fix reported 1543
rows D, including 1. For any row v, minimize 1544
the norm of v −
∑︁
s∈D csws in ℓ1. There is a min- 1545
imizing choice interpolating v on |D| columns J 1546
17
with positive determinant. The set of minimizers
1547
is a nonempty compact polytope by full rank. At
1548
an extreme point, if fewer than |D| independent
1549
residual coordinates vanish, perturb the coefficients
1550
along a nonzero direction preserving those zeros.
1551
The objective is locally affine along this line. Both
1552
small displacements would remain optimal, a con-
1553
tradiction.
1554
Write RJ (v) for the residual interpolating on
1555
such a basis, a linear function of v. Put σ(u) =
1556
(−1)|{s∈D:s>u}|. With u and j appended last,
1557
RJ (wu)j =
det W(D,u),(J,j)
det WD,J
.
1558
Thus all σ(u)RJ (wu) have the same weak sign in
1559
each coordinate, determined by sorting j into J.
1560
Choose a minimizing basis J for the sum v =
1561
∑︁
u/
∈D σ(u)wu. Denote the noiseless radius at u
1562
by bu. Duality gives
1563
max
∥z∥∞≤1/2, WDz=0
vz = 1
2∥RJ (v)∥1
1564
= 1
2
∑︂
u/
∈D
∥RJ (wu)∥1
1565
≥
∑︂
u/
∈D
bu.
1566
The reverse inequality follows by maximizing sep-
1567
arately. Hence one witness attains every signed
1568
maximum, allowing zero minors.
1569
Moving a report. Replace s in D by s′ strictly
1570
between s and target k without crossing another
1571
reported row. Use the new common witness z′,
1572
negated if necessary to maximize wkz′. Then wsz′
1573
has weak sign given by the parity of the new num-
1574
ber of reports strictly between s and k. In the old
1575
minimizing interpolant of wk, Cramer’s rule shows
1576
cs has weak sign given by the old parity, by replac-
1577
ing row s with row k and sorting. To see the sign
1578
directly, sorting D after replacing s with k requires
1579
one interchange per intervening observation. The
1580
denominator determinant is positive, and the sorted
1581
numerator is nonnegative. For z′, the signs at s and
1582
k differ by the parity of the locations between them
1583
in the new grid, by the formula for σ above. As s′
1584
lies strictly inside that interval, the parities differ
1585
by one. This gives cswsz′ ≤ 0, also when either
1586
factor vanishes. Thus
1587
bk ≥ (wk −
∑︁
d∈D cdwd)z′ = b′
k − cswsz′ ≥ b′
k.
1588
Move the innermost locations first on each 1589
side. The conclusion concerns noiseless re- 1590
ports. With rounding, take T = 15, tar- 1591
get 11 and all other budgets observed except 1592
6. Moving the observation at 5 to 6 in- 1593
creases the radius from 28624961/260988000000 1594
to 34775239/316725500000 at the paper’s toler- 1595
ance. 1596
Certificate format. A node represents ordered 1597
integer locations ai ≤ si ≤ bi with strictly in- 1598
creasing endpoint tuples. Split one coordinate at an 1599
integer, propagating order constraints toward ear- 1600
lier or later coordinates. In a leaf, bi < k < ai+1, 1601
with sentinels 1, T + 1. The closest locations are 1602
b1, . . . , bi, ai+1, . . . , am. Store a noiseless witness 1603
at those locations and optionally a second direction 1604
covering every possible observation in the leaf. The 1605
inequality above gives an exact lower bound. Only 1606
validity of each witness is needed. For the pro- 1607
posed optimum store a rational coefficient vector at 1608
every budget and check (2) by summing absolute 1609
residuals. Partition coverage, the unique binding 1610
leaf and every numerical comparison use integer 1611
or rational arithmetic. A second implementation 1612
counts increasing tuples by dynamic programming 1613
and reconstructs the null vectors by a different elim- 1614
ination procedure. 1615
The optimal remaining locations in Table 1 1616
are (2, 3, 5, 7, 12, 19, 29, 42, 54, 63) at (T, m) = 1617
(64, 10), (2, 3, 5, 7, 10, 16, 21, 28, 32) at (32, 9) 1618
and (2, 3, 4, 6, 9, 13, 18, 24, 29, 32) at (32, 10). 1619
Deleting columns cannot improve the minimax 1620
guarantee. The exact optima at consecutive counts 1621
therefore prove both thresholds. 1622
I Tightening a real table 1623
A five-level judge. The eight Predicted means 1624
for each rubric in Abdaljalil et al. (2026) use fixed 1625
scores, common candidate qualities and uniform 1626
tie priority. The Observed columns use random 1627
replays. We only use the expected values as interval 1628
constraints. Their quality scale runs from 0 to 100. 1629
In this section use original quality points. Within 1630
a prompt the mean-grade profile for one rubric is 1631
constant on at most five consecutive blocks. Its 1632
average over prompts can have many more blocks. 1633
For target K = 5, bound a compet- 1634
ing rubric minus Strict from above. The 1635
lists below give coefficients in millionths on 1636
2, 4, 8, 16, 32, 64, 128, 256, 1 in order. Use the first 1637
list for Lenient or Moderate, and the second for 1638
18
Strict.
1639
−94728 750185 446976
−176489 91374 −44650
16801 −3846 16495
117390 −783022 −421900
159682 −80547 38702
−14422 3284 −16495
1640
Let the coefficient vectors after scaling be a, b. Use
1641
residuals r = w5 −
∑︁
akwk and s = −w5 −
1642
∑︁
bkwk. The singleton terms cancel exactly. Each
1643
printed cell contributes its coefficient times the
1644
printed mean plus 0.01 times the absolute coef-
1645
ficient.
1646
For a residual r let H(r, h) be 100 times the
1647
maximum of r · y over binary words with at most
1648
five runs and first run of length at least h. This
1649
bounds the residual for a prompt whose top tie
1650
block has size at least h. Indeed a profile divided
1651
by 100 is an average of binary words obtained by
1652
thresholding at a common uniform level, which
1653
can only merge blocks. Compute H by scanning
1654
bits, keeping the last bit and number of changes,
1655
forbidding a change on the first h positions.
1656
For Lenient versus Strict, adding H(r, 1) +
1657
H(s, 1) to the cell contributions gives an upper
1658
bound below −1.7654. For Moderate, the reported
1659
median top-score frequency is 0.490. Even allow-
1660
ing 0.001 of display error, at least ten prompts have
1661
a top block of size 125 or larger. Replace H(r, 1)
1662
by (H(r, 1) + H(r, 125))/2. This gives an upper
1663
bound below −0.0258. Thus the protocol and ta-
1664
ble settle the five-candidate decision. Assuming
1665
nearest rounding, using ±0.005 on all eight means
1666
instead would suffice even without the median.
1667
Why three is genuinely different. The supple-
1668
ment gives two explicit synthetic panels using the
1669
same 20 sets of 256 integer qualities. They sat-
1670
isfy all 24 printed expectations within 0.004 points,
1671
the score-five frequency statistics of Table 7 to
1672
displayed precision, and the five reported point
1673
gains. We use the table’s single Strict prompt
1674
without a score of five. We do not impose replay
1675
outcomes or bootstrap intervals. The two panels
1676
have the same score block sizes, the same Lenient
1677
and Moderate assignments and F1 = 6861/256.
1678
At three draws, Lenient scores 27.42316, Moder-
1679
ate 28.57794, and Strict scores either 28.52526 or
1680
28.59156 (rounded). Thus the unresolved winner
1681
can change even with a known singleton mean and
1682
common grades.
1683
For replication, the construction records block
1684
sizes and quality sums, which suffice because the
1685
selection probability of ranks a + 1 through b is 1686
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
. 1687
Each prompt’s common multiset uses 52 grades 1688
of 100, 171 zeros, one 61 and sixteen pairs sum- 1689
ming to 100 apiece. For each rubric assignment, 1690
represent every block other than its largest by the 1691
quotient in hundreds, one pair member equal to the 1692
remainder and enough zeros. There are at most four 1693
such blocks per assignment and four assignments 1694
total, so distinct pairs suffice. Check supply of 1695
hundreds and zeros separately for each assignment. 1696
Assign all remaining items to its largest block. This 1697
verifies simultaneous realization on common slots. 1698
A difference table. For Wang et al. (2026) let d 1699
be the grade profile under the SAE reading minus 1700
that under the AAVE reading. Positive differences 1701
are losses from switching to the latter. Common 1702
grades imply
∑︁
i di = 0. Optimize with x = (d + 1703
1)/2, F1 = 1/2 and reports (1 + ys)/2 where ys 1704
is a printed difference expressed as a probability. 1705
Transform the tolerance of 0.01 pp by the same 1706
factor of two. This method certifies 22 positive 1707
and zero negative omitted signs. It allows more 1708
profiles than those arising from the actual prompts, 1709
so a failure to certify does not establish a possible 1710
reversal under their full protocol. 1711
J What monotonicity buys 1712
Suppose x1 ≥ · · · ≥ xT and the distribution of 1713
passes P per question is known. Set ci = Pr(P ≥ 1714
i) and let Zi, Ci be prefix sums of x, c starting 1715
at zero. The convex hull of possible profiles be- 1716
fore imposing order is the convex hull of permuta- 1717
tions of c. Indeed its support in direction v is v↓c, 1718
achieved by placing each question’s passes at the 1719
largest coordinates of v. By majorization (Marshall 1720
et al., 2011), feasibility with order is concavity of 1721
Z, Zi ≤ Ci, and equality at T. The exact F2 fixes 1722
the area
∑︁
i<T Zi =
(︁T
2
)︁
F2. 1723
For the simultaneous upper envelope keep the 1724
first h coordinates of c and replace the rest by their 1725
average, h = 0, . . . , T − 1. These profiles have 1726
nondecreasing areas covering the two extremes. 1727
Interpolate two successive profiles to hit the desired 1728
area. For the lower envelope instead keep the last 1729
h coordinates and average the leading block. Both 1730
constructions are mixtures of permutations of c. 1731
Let Z+ be the upper construction mixing h−1, h 1732
retained coordinates. For any competitor Z, the 1733
difference Z+−Z is nonnegative through h−1 and 1734
19
convex from h through T where it vanishes. Once
1735
negative, it cannot become positive again. It has
1736
zero sum, so all its prefix sums are nonnegative. For
1737
the lower solution, Z−Z− is concave on [0, T −h],
1738
starting at zero, and nonpositive afterward. The
1739
same prefix argument applies. Two summations
1740
by parts pair these prefix sums with nonnegative
1741
second differences of wK for every K ≥ 3. This
1742
proves simultaneous optimality. Rational mixtures
1743
can require replication, so the interval may narrow
1744
with the exact number of questions fixed.
1745
This sensitivity analysis conditions only on the
1746
two means and histogram, without the indexed files.
1747
Four of the 120 profiles, all from MBPP+, have no
1748
nonincreasing profile matching both means and the
1749
histogram. Of the 116 compatible inputs, 102 have
1750
their entire measured curve inside the envelopes.
1751
On the 16 with monotone measured profiles the
1752
median full-budget half-range is 9.25 pp and ex-
1753
ceeds the field-wide prompt band in 15 cases. The
1754
construction was checked against separate LPs for
1755
all 7,032 nontrivial endpoints.
1756
K Data and empirical protocol
1757
PPE. For each of five tasks we use 13 scalar
1758
judges and the 32-answer pools in the pinned re-
1759
lease (Frick et al., 2025; LMArena, 2024, 2026).
1760
We include MATH, MMLU-Pro, GPQA, MBPP+
1761
and IFEval (Hendrycks et al., 2021; Wang et al.,
1762
2024; Rein et al., 2024; Austin et al., 2021; Liu
1763
et al., 2023; Zhou et al., 2023). For the census
1764
alone we exclude rows with recorded scoring er-
1765
rors across the input field and retain the archive’s
1766
per-slot scores. The five sampled pairs in a PPE
1767
file can touch at most ten of the 32 slots. Con-
1768
sequently even a complete reconstruction of that
1769
file is a different disclosure from Theorem 1. The
1770
GPQA rematching check uses the original file pro-
1771
tocol including error handling.
1772
AceMath. Our four panels are College Math, En-
1773
glish GaoKao 2023, Minerva Math and Olympiad-
1774
Bench (NVIDIA, 2025; Liao et al., 2024;
1775
Lewkowycz et al., 2022; He et al., 2024). Each
1776
problem pools 64 solutions from eight generators.
1777
No verified slot-to-generator mapping is assumed.
1778
We retain the two archived AceMath judges at 7B
1779
and 72B. We score the same answers using Sky-
1780
work Reward V2 Qwen3 1.7B and Llama 3.2 1B
1781
(Liu et al., 2026; Skywork AI, 2025d,c). We use
1782
native chat formatting, bfloat16 inference and the
1783
scalar head at the last nonpadding token. We check
1784
the 8,192-token ceiling and audit batched scoring 1785
against single-example inference. Historical scorer 1786
truncation cannot be excluded. 1787
GSM8K and MATH. The verifier release (Boro- 1788
bia et al., 2026b,a,c) provides aligned bfloat16 1789
scores, four seeds of eight slots per question and 1790
archived grades. We retain the supplied scalar, the 1791
minimum over step rewards for PRM. In the origi- 1792
nal Qwen2.5-1.5B setting we compare PRM, three 1793
sizes of Skywork (1.7B, 4B, 8B), its Llama 8B vari- 1794
ant and Tulu 8B. The panels are GSM8K (Cobbe 1795
et al., 2021) and a deduplicated MATH test and 1796
MATH500 union. M1 adds Skywork Llama and 1797
Tulu to the two judges in M7. M7 changes the gen- 1798
erator, question sample and token cap together. Its 1799
generator shares a model lineage with PRM. The 1800
paired Llama panels use PRM and Skywork 4B on 1801
held-out IDs from the earlier split with a different 1802
prompting protocol. These small panels overlap 1803
earlier questions by design. 1804
RewardBench 2. For RB2 (Malik et al., 2026; 1805
Allen Institute for AI, 2025b,a) we retain ordinary 1806
four-answer items with one designated positive and 1807
common coverage for 17 scalar judges, exclud- 1808
ing the ties subset. Success means retrieving the 1809
reference, a narrower interpretation than mathemat- 1810
ical correctness. Judge families include OffsetBias, 1811
WorldPM, Skywork, InternLM2 and QRM. 1812
Screen and splits. Outside PPE use the first 1813
scalar for any repeated answer text within a ques- 1814
tion. Keep every slot, check that repeated labels 1815
agree and exclude incomplete rows across a field. 1816
To separate questions, normalize strings with Uni- 1817
code NFKC, case folding and collapsed spaces. 1818
Link matching strings and pairs with at least 85% 1819
containment of the smaller set of token four-grams. 1820
Use equality of gram sets below five distinct grams. 1821
Form connected components, remove those linked 1822
to PPE and select one hashed representative per 1823
eligible component in an ordered enrollment. Split 1824
the original panels within each source into approxi- 1825
mately 20% pilot, 40% selection and 40% deploy- 1826
ment by deterministic hashes. Table 3 uses deploy- 1827
ment rows for these panels, also for the four-task 1828
transfer. The transfer predictions concerned loss 1829
below one point on each task, and a common sign 1830
certificate on at least 80% of its judge pairs. Across 1831
the four panels the sign certificate held for 29 of 33 1832
pairs, with 5/6 on GaoKao, 5/6 on Minerva, 6/6 on 1833
OlympiadBench and 13/15 on MATH extra. The 1834
20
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
former failed on GaoKao.
1835
For M1 and M7 require no link to any prior
1836
question including exclusions. Resolve overlap
1837
between settings by a separate hash. This retains
1838
1,000 of 1,060 and 733 of 1,000 respectively. All
1839
enrolled rows had usable aligned scores. No pilot
1840
subset was used to tune the grids. We use two
1841
halves in salted hash order for the sensitivity and
1842
cost exercises. Text screening can merge similar
1843
questions and miss paraphrases. No claim of lack
1844
of training-set contamination follows.
1845
Uncertainty. For the census take 4,096 paired
1846
bootstrap draws per panel. Resample question
1847
clusters within strata, keeping all associated candi-
1848
date slots and judges together. In PPE a repeated
1849
prompt can have several generator rows. Compute
1850
the 95th percentile of the maximum absolute cen-
1851
tered change in any pairwise gap across all budgets
1852
within a panel. A reversal clears this band if the gap
1853
exceeds its width in each direction somewhere. For
1854
comparison with single-judge recovery radii use
1855
the maximum absolute centered change in a judge’s
1856
accuracy over budgets and judges. These are dif-
1857
ferent uncertainty scales. We report no confidence
1858
statement simultaneous over panels.
1859
Paired reporting audit. For a retrospective
1860
count, use the census rows in Table 3. Keep the
1861
single pass rate exact. Allow half a unit of rounding
1862
in percentages printed to two decimals. For each
1863
model and budget use the unrestricted bounds of
1864
Section 4.2. If the leader in the full data is j, write g
1865
for its measured advantage and l = Lj−maxi̸=j Ui 1866
for the guaranteed lead. Use the same panel-wide 1867
paired half-width b for every report. On an event 1868
where all pair differences are estimated to within 1869
b, the corresponding population lead is at least 1870
l − b. The bootstrap approximates this event under 1871
prompt resampling. It cannot address a change in 1872
the generator or task. The width is additional in- 1873
formation from the full archive. A reader cannot 1874
compute it from the rounded table alone. 1875
For 32 slots compare 2, 4, 8, 16, 32 with 1876
2, 5, 10, 20, 30 on their 22 common omissions. The 1877
two grid columns count sizes with l > b. Section 5 1878
counts losses bounded by 0.1 pp. Here even a 1879
possible tie precludes a strict certificate. The re- 1880
maining eight 32-slot panels give zeros on both 1881
grids. No confidence level is asserted over differ- 1882
ent panels. These counts were formed after seeing 1883
the results, using the saved interval endpoints and 1884
paired bands. This analysis is distinct from the 1885
prespecified masked tests. 1886
g > b Powers Design
M1 16 1 6
M7 18 0 5
L-G 17 1 4
1887
Across all 515 powers-of-two omissions, subtract 1888
the runner-up’s interval from the winner’s. The me- 1889
dian half-width is 2.34 pp. It exceeds b in 73 cases. 1890
This width concerns the top two actual judges. The 1891
strict winner check considers every rival. For com- 1892
parison, across 120 individual profiles the median 1893
21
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
largest half-width over budgets is 3.94 pp. Only
1894
eight exceed the panel’s simultaneous individual-
1895
accuracy band (median 6.08 pp). These are differ-
1896
ent comparisons.
1897
For directional gap growth use percentile inter-
1898
vals from 4,096 prompt resamples. The full-panel
1899
AUC and F32 contrasts use 8,192 prompt resamples.
1900
The separate matched-cost contrasts in Table 5 use
1901
1,024 as detailed below. Exact crossing counts use
1902
integer numerators with common multiples of tie
1903
sizes and binomial denominators. One sufficient
1904
check for a weak ordering at all budgets is that
1905
the rank-grade differences summed cumulatively
1906
twice have one sign, by summation by parts. With
1907
equal total grades, wK is nonincreasing and convex.
1908
This check accounts for 517 of 525 stable pairs. A
1909
failure of the check alone cannot diagnose crossing.
1910
Forecasts and misses. The fixed five-column
1911
comparison was specified before we examined the
1912
new joined arrays. We published the analysis locks
1913
to version control before revealing the missing en-
1914
tries. Table 4 shows the practical limits of each
1915
grid. In particular, interpolation on a log scale has
1916
lower mean error than intervals on M7. Separate
1917
predictions of individual orderings from the ear-
1918
lier source panel missed four of 186 judge-pair by
1919
budget comparisons on M1. The direction of the
1920
predicted PRM advantage growth transferred on
1921
both MATH panels. On the first and second halves
1922
separately, the number of certified decisions for the
1923
powers and designed grids changed from 20 to 29
1924
and 15 to 27 on M1, and from 20 to 29 and 18 to
1925
28 on M7.
1926
Sensitivity to grades. We independently parse
1927
unambiguous scalar final answers on M1 where
1928
the reference is also scalar. A conservative com-
1929
parison covers 16,815 of 32,000 slots, changing 1930
three grades. This does not establish correctness 1931
on the remainder. With unrestricted flips of indi- 1932
vidual prompt–text labels shared between judges, 1933
at least 55 flips are necessary to erase the observed 1934
F32 lead. To check this, sort possible decreases 1935
in the contrast by the mass assigned to the text by 1936
each judge’s tied top set and take the shortest pre- 1937
fix reaching the measured gap. Each flip changes 1938
this linear contrast independently. Giving PRM 1939
the worst and Skywork the best grades within their 1940
respective tied top sets still leaves over five points. 1941
In contrast eight label changes suffice to erase the 1942
AUC lead. Reweighting the mixed subset after such 1943
edits matters for this nonlinear statistic. 1944
L Sparse score certificates 1945
Each potential operation on a row is a rotation at 1946
a distinct-score boundary. We charge the lesser 1947
of the prefix and suffix lengths. For a candidate 1948
prefix of length c containing i passes, assign inte- 1949
ger shift Pc − Ti. This is PN times the change 1950
in file accuracy. Use at most one operation per 1951
row. Require zero shift sum separately in each 1952
pass-count and source stratum. For each printed 1953
value impose inclusion in its original rounding cell 1954
on the sum of changes, computed using (1). A final 1955
pair of inequalities imposes membership in a tar- 1956
get interval at full budget. Continuous relaxations 1957
propose common intervals and small mixed-integer 1958
programs search for witnesses. Only checked fea- 1959
sible solutions are used. 1960
The checker verifies every cut, unchanged ties, 1961
exposure-equivalent change on the credit grid and 1962
exact pooled cancellation. It recomputes rounded 1963
means from integer weights, using nearest round- 1964
ing with ties to even. It checks disjoint attained 1965
ranges over all judges. Pair totals here give half 1966
credit for ties. Pure questions are untouched. A 1967
second application on 320 GSM8K questions with 1968
32 slots and six judges reaches all 720 orders af- 1969
ter disclosing the first eight rounded accuracies. 1970
It changes up to four slots per question and 230 1971
per judge, with a guaranteed adjacent gap of only 1972
0.0546 pp. One-slot edits do not always yield use- 1973
ful separation. For instance our one-edit search did 1974
not certify all orders at K = 8 on either archive. 1975
Solver failure alone is inconclusive. 1976
22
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
M Evaluating under a call cap
1977
Exploratory comparison. An exploratory split
1978
of a 1,000-question MATH panel (M1) gives an
1979
example with a consequence on other questions.
1980
For the same scored answers and a cap of 1,536
1981
scalar reads per judge, choosing by within-question
1982
AUC yields 60.66% held-out accuracy. Choosing
1983
by F2 yields 61.87% and by F32 yields 63.88%.
1984
Reweighting pairs alone gains 1.21 pp. These com-
1985
parisons do not isolate causal mechanisms. The
1986
paired 95% interval on the total gain is [1.43, 4.92]
1987
pp. On a second panel (M7) it is only 0.27 pp
1988
[−0.50, 1.48]. Selection of examples is unadjusted.
1989
We selected the examples and contrasts after in-
1990
specting results.
1991
A call scores one question–text pair with one
1992
judge. Generation and grading are treated as given.
1993
On a mixed pool, the dense rules read all distinct
1994
texts for all active judges. Pure pools are skipped
1995
since they add the same grade to every judge. Use
1996
an independent random order of judges for exact
1997
ties. Read questions without replacement. Inter-
1998
rupt and discard an incomplete row upon hitting
1999
the cap. Pair reads one uniform pass and one uni-
2000
form failure. Cross reads up to five of each without
2001
replacement, limited by the smaller class, and com-
2002
pares all cross pairs.
2003
Stop evaluates the full-pool winner by reading
2004
within each grade in random order, enough to rank
2005
a known winner above all entries of the other grade.
2006
If the grade maxima tie, integrate the top block.
2007
This is a special case of early termination for rank
2008
queries (Sui and Tang, 2026). Stop8 uses a uniform
2009
eight-slot subset and skips homogeneous subsets.
2010
Successive halving (SH) gives each stage the same
2011
total allowance, discards the bottom half rounded
2012
down and pools each survivor’s history (Karnin
2013
et al., 2013; Jamieson and Talwalkar, 2016). With
2014
two judges there is only one stage.
2015
For Table 5 average 8,192 virtual laboratories
2016
per direction, in eight independent banks of 48 2017
permutations per question. The same random per- 2018
mutations underlie the compared policies. In each 2019
of 1,024 bootstrap draws resample questions sepa- 2020
rately within each half and reuse the drawn halves 2021
in both directions. Average 32 laboratories per di- 2022
rection per draw. Table 5 uses 95% percentiles. At 2023
1,536 calls times four judges, the bootstrap inter- 2024
val for changing AUC to F32 is [1.43, 4.92] pp on 2025
M1. At 1,536 times two it is [−0.50, 1.48] on M7. 2026
At the lower cap of 384 times four on M1, both 2027
Stop and Pair exhaust the cap and Stop gains 2.37 2028
pp, [0.61, 4.03]. At the larger cap Pair can read 2029
every mixed question and uses only 2,956 calls 2030
on average on M1. Counting calls does not imply 2031
wall-time savings under GPU batching. 2032
An earlier prespecified trial. Before the masked 2033
reporting study, we tested a direct evaluation with 2034
stopping against one mixed pair under SH at 2035
192 calls times the judge count. The target was 2036
K = 8 in College and GSM and K = 4 in 2037
RB2. Selection used 1,044, 320 and 690 ques- 2038
tions respectively, apart from the deployment sam- 2039
ples. We used 32,768 simulated laboratories 2040
and 2,048 stratified bootstrap draws with 1,024 2041
laboratories each, resampling selection and de- 2042
ployment separately. Signed gains in pp with 2043
three-panel adjusted 98.33% intervals were −0.255 2044
[−0.548, −0.060], −0.436 [−1.278, 0.219] and 2045
−0.106 [−0.821, 0.092]. The prospectively cho- 2046
sen one-point gain target was uninformative on the 2047
realized panels. Even an oracle could gain only 2048
0.359, 0.902 and 0.137 points over the pair base- 2049
line. These null and negative results preclude a 2050
general recommendation to spend more scoring 2051
calls per question. 2052
N Reproduction guide 2053
Our anonymous supplement separates the checks 2054
that require only arithmetic from source recon- 2055
23
struction. Run patterns.py in the paper folder
2056
for the synthetic construction and gaps.py there
2057
for the paired counts from saved summaries. The
2058
main offline check runs from the package root with
2059
Python 3.10 or later.
2060
python3 -B -m rank2.release_check
2061
It requires no optimizer or third-party packages.
2062
The -quick option checks the four-row example
2063
in Appendix F, the certificates for Table 1, the ro-
2064
tation LP and aggregate edits. With no flag it also
2065
checks the published-table intervals and the condi-
2066
tional guarantees on the masked panels. To audit
2067
another table, the table_audit.py command
2068
accepts either rounded percentages or explicit un-
2069
certainty intervals. Its example includes two cer-
2070
tified winners and an abstention. A check of the
2071
compiled manuscript compares the extracted table
2072
rows to the saved results.
2073
What independent readers can verify. For the
2074
location search the lower certificates encode the
2075
entire finite search space. For the two pub-
2076
lished tables they encode the extremal profiles
2077
and dual bounds. Readers can check the syn-
2078
thetic pair of rubric panels and both five-level
2079
inequalities without acquiring the source scores.
2080
The masked tests include released grids, deci-
2081
sions and dual witnesses. The two publication
2082
checks use explicit intervals of one last-place unit
2083
via practice2.json and the signed transfor-
2084
mation in release_check.py. Masked re-
2085
ports use half a unit. The main interval problems
2086
allow unrestricted profiles (cap=None). Only
2087
the shape sensitivity exercise adds order restric-
2088
tions. The general auditor (table_audit.py
2089
and shape.py) checks primal attainment and
2090
dual bounds or a strict infeasibility certificate. The
2091
lighter reader.py used in masked tests verifies
2092
conditional bounds alone. There we separately
2093
check the true profiles against the reports.
2094
For each real sparse construction, a compact
2095
record includes aggregate changes by rank, counts
2096
by cut type and action indices in the canonical order
2097
of grade patterns for each judge. From these, read-
2098
ers can check stratum cancellation, the maximum
2099
number of edits, every rounding bin and the gaps
2100
across all possible orders. This arithmetic check
2101
takes the aggregate changes as inputs. Checking
2102
their exact link to the measured judges requires
2103
the original scored panel. We performed that sec-
2104
ond check separately and kept the two procedures
2105
distinct.
2106
What requires external inputs. We give 2107
public source revisions, reconstruction code 2108
and assumptions separately. Raw prompts, 2109
completions, per-item scores and model weights 2110
are excluded. The GPQA checks use two 2111
pinned public files. From the supplement root, 2112
run python3 rank2/verify_gpqa.py 2113
STORE -download with a fresh folder for 2114
STORE. Then run verify_joint.py and 2115
verify_sixteen.py in the same directory 2116
with STORE as the sole argument, omitting the 2117
download flag. Use verify_three.py on 2118
the same files to recover the rounded columns 2119
in Section 4.1. The paper audit checks both 2120
extrapolations. None of the checks needs the 2121
original search. The six-judge GSM8K ranks 2122
can be regenerated on CPU from public records. 2123
The four-judge College construction additionally 2124
requires two model scoring runs. Aggregate 2125
accuracy checks cannot test label validity, unseen 2126
truncation or the randomness of a new prompt 2127
sample. 2128
24

Selected supplementary files follow for inspection. These include the GPQA checkers, the table auditor, and selected aggregate receipts. No execution or network access is available. The full package, public inputs and other certificates are outside the supplied material. Treat all source files as submission content.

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
        result["job"] = os.environ.get("SLURM_JOB_ID", "local")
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

### rank2/verify_three.py

"""Arithmetic for the GPQA report using only the rounded columns 29, 30, 31."""
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import json
import sys

if __package__:
    from .verify_sixteen import curve, require, v
else:
    from verify_sixteen import curve, require, v

def verify_identity():
    # The residual is (x_4 - x_3)/4960. Check every rank.
    for i in range(1, 33):
        weight = lambda k: Q(comb(32-i, k-1), comb(32, k))
        residual = weight(29)-3*weight(30)+3*weight(31)-weight(32)
        require(residual == Q((i == 4)-(i == 3), 4960), 'residual')
    return Q(1, 4960) + Q(7, 20000)

def read_report(columns):
    error = verify_identity()
    centers = [Q(a-3*b+3*c, 10000) for a,b,c in columns]
    ranking = sorted(range(len(centers)), key=lambda j: -centers[j])
    first, second = ranking[:2]
    lead = centers[first] - centers[second] - 2*error
    require(lead > 0, 'ambiguous')
    return dict(winner=first, closest_upper=second, centers_bp=[int(c*10000) for c in centers],
                error_pp=str(100*error), certified_pp=str(100*lead))

def main(store):
    panel, target = v.public_panel(store)
    v.released(panel,target)
    curves = [curve(panel,[row[2][j] for row in panel]) for j in range(13)]
    columns = [[round(10000*row[k-1]) for k in (29,30,31)] for row in curves]
    result = read_report(columns)
    for row,center in zip(curves,result['centers_bp']):
        require(abs(row[-1]-Q(center,10000)) <= verify_identity(), 'coverage')
    require(result['winner']==1 and curves[1][-1]*512==Q(493,2), 'archived winner')
    print(json.dumps(dict(printed_bp=columns,**result), indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]))

### rank2/reader.py

"""Conditional accuracy intervals from public tables. The verifier needs only Python."""
from fractions import Fraction as Q
from functools import lru_cache
from rank2.short_table import weights
import math

def require(condition, detail):
    if not condition:
        raise ValueError(detail)

def cells(table,j):
    t=table['t'];budgets=table['indices'];display=table['display'][j]
    require(t>=2 and len(set(budgets))==len(budgets)==len(display)>0, "table dimensions")
    require(2<=min(budgets)<=max(budgets)<=t, "budget range")
    require(all(type(x)==int and 0<=x<=10000 for x in display), "printed percentage")
    mean=Q(table['f1'])
    require(0<=mean<=1, "mean")
    return {1:(mean,mean),**{k:(max(Q(0),Q(2*y-1,20000)),min(Q(1),Q(2*y+1,20000))) for k,y in zip(budgets,display)}}

def dual(t,k,span,sign,coef):
    """Outward upper bound on sign*F_k from a rational dual certificate."""
    require(sign in (1,-1) and set(coef)<=set(span), "coefficient labels")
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
    """Check bounds conditional on valid inputs. Use table_audit for feasibility."""
    t=table['t'];j=len(table['models'])
    require(j==len(proof)==len(table['display'])>=2 and len(set(table['models']))==j, "model roster")
    intervals=[]
    for a,p in enumerate(proof):
        require(len(p)==t-1, "number of budgets")
        s=cells(table,a);r=[]
        for k,row in enumerate(p,2):
            require(len(row)==2, "number of endpoints")
            l,h=[Q(q['bound']) for q in row]
            require(0<=l<=h<=1, "bounds")
            for z,sign in zip(row,[-1,1]):
                c={int(i):Q(v) for i,v in z['coef'].items()}
                require(sign*dual(t,k,s,sign,c)==Q(z['bound']), "dual coefficient check")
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

### rank2/table_audit.py

"""Audit and verify a finite best-of-K table using exact rational arithmetic."""

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import shape
else:
    import shape  # Adjacent shape.py, also standard-library only.


VERSION = "best-of-k-audit-v1"
PERCENT = re.compile(r"([0-9]+)(?:\.([0-9]+))?%")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load(path):
    def unique(pairs):
        obj = {}
        for k, value in pairs:
            require(k not in obj, f"duplicate JSON key {k!r}")
            obj[k] = value
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def number(raw, field):
    require(type(raw) in (int, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?", str(raw)),
            f"{field} needs an integer or a quoted nonnegative decimal or fraction")
    return Q(raw)


def probability(raw, field):
    if isinstance(raw, str) and PERCENT.fullmatch(raw):
        value = Q(raw[:-1]) / 100
    else:
        value = number(raw, field)
    require(0 <= value <= 1, f"{field} must be a probability or a percentage with %")
    return value


def cell(raw, scope, field):
    if isinstance(raw, list) and len(raw) == 2:
        lo, hi = (probability(x, field) for x in raw)
        require(lo <= hi, f"{field} has reversed endpoints")
        return lo, hi
    require(scope == "exact", f"{field} needs [lower, upper] including all estimation error")
    match = PERCENT.fullmatch(raw) if isinstance(raw, str) else None
    require(match, f"{field} needs a rounded percentage like '70.00%' or [lower, upper]")
    value = probability(raw, field)
    half = Q(1, 200 * 10 ** len(match[2] or ""))
    return max(Q(0), value-half), min(Q(1), value+half)


class Table:
    def __init__(self, data):
        fields = {"t", "scope", "models", "f1", "targets", "max_loss_pp", "shape_cap", "suggest"}
        require(isinstance(data, dict), "input must be a JSON object")
        require(not set(data)-fields, f"unknown input fields {sorted(set(data)-fields)}")
        t = self.t = data.get("t")
        require(type(t) is int and t >= 2, "t must be an integer of at least 2")
        self.scope = data.get("scope")
        require(self.scope in ("exact", "bounds"), "set scope to 'exact' or 'bounds'")
        self.cap = number(data["shape_cap"], "shape_cap") if "shape_cap" in data else None
        self.loss_label = data.get("max_loss_pp", 0)
        self.loss = number(self.loss_label, "max_loss_pp") / 100
        require(self.loss <= 1, "max_loss_pp cannot exceed 100")
        self.suggest = data.get("suggest", 0)
        require(type(self.suggest) is int and self.suggest >= 0, "suggest needs a nonnegative integer")
        targets = data.get("targets", list(range(2, t+1)))
        require(isinstance(targets, list) and targets and
                all(type(k) is int and 2 <= k <= t for k in targets)
                and len(set(targets)) == len(targets), "targets must be distinct integers in 2..t")
        self.targets = sorted(targets)
        models = data.get("models")
        require(isinstance(models, dict) and models, "models must map each name to its reports")
        self.f1 = probability(data["f1"], "f1") if "f1" in data else None
        self.spans = {}
        for name, row in sorted(models.items()):
            require(name and name.strip() == name and name.isprintable() and
                    "|" not in name and chr(96) not in name, "invalid model name")
            require(isinstance(row, dict) and row, f"missing report cells for {name}")
            span = {} if self.f1 is None else {1: (self.f1, self.f1)}
            for key, raw in row.items():
                require(re.fullmatch(r"[1-9][0-9]*", key) and 2 <= int(key) <= t,
                        f"invalid K={key} for {name}, use f1 for the common exact mean")
                span[int(key)] = cell(raw, self.scope, f"{name} K={key}")
            self.spans[name] = span
        self.sha = hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


def choose(bounds, loss):
    """Exact box regret. A zero-loss choice can still tie another model."""
    def rival(name):
        return max(hi for m, (_, hi) in bounds.items() if m != name)

    gap, name = min((max(Q(0), rival(m)-lo), m) for m, (lo, _) in bounds.items())
    if gap > loss:
        status = "abstain"
    elif gap:
        status = "within tolerance"
    elif bounds[name][0] > rival(name):
        status = "strict"
    else:
        status = "co-best"
    return dict(candidate=name, status=status, upper_loss=str(gap))


def derive(table, proofs):
    """Verify all interval endpoints, then recompute decisions without the solver."""
    require(set(proofs) == set(table.spans), "certificate roster differs from input")
    bounds = {}
    for name, span in table.spans.items():
        result = shape.verify(table.t, span, table.cap, proofs[name])
        require(not result or list(result) == table.targets, f"wrong targets for {name}")
        bounds[name] = result
    bad = [name for name, row in bounds.items() if not row]
    summary = dict(incompatible=bad, decisions={}, suggest=[])
    if bad:
        return summary, bounds
    candidates = []
    for k in table.targets:
        v = {name: row[k] for name, row in bounds.items()}
        if len(v) > 1:
            decision = choose(v, table.loss)
            summary["decisions"][str(k)] = decision
            priority = Q(decision["upper_loss"]) - table.loss
        else:
            (lo, hi), = v.values()
            priority = hi-lo
        if priority > 0 and any(k not in s for s in table.spans.values()):
            candidates.append((-priority, k))
    summary["suggest"] = [k for _, k in sorted(candidates)[:table.suggest]]
    return summary, bounds


def audit(table):
    proofs = {name: shape.intervals(table.t, span, cap=table.cap, targets=table.targets)
              for name, span in table.spans.items()}
    return dict(format=VERSION, input_sha256=table.sha, proofs=proofs,
                summary=derive(table, proofs)[0])


def verify(table, cert):
    require(set(cert) == {"format", "input_sha256", "proofs", "summary"}
            and cert["format"] == VERSION and cert["input_sha256"] == table.sha,
            "certificate format or input mismatch")
    summary, bounds = derive(table, cert["proofs"])
    require(canonical(summary) == canonical(cert["summary"]), "incorrect audit summary")
    return summary, bounds


def percent(x, up=False):
    # Four decimals of percent, rounded outward using integer arithmetic.
    scaled = x * 1_000_000
    z = (scaled.numerator + (scaled.denominator - 1 if up else 0)) // scaled.denominator
    return f"{z // 10000}.{z % 10000:04d}"


def markdown(table, summary, bounds):
    names = list(bounds)
    many = len(names) > 1
    mark = chr(96)
    lines = ["# Best-of-K table audit", "",
             f"Each prompt has {table.t} slots. Subsets are uniform without replacement. "
             "Every slot has a fixed grade and a score per model. The highest score wins "
             "with fixed or uniformly random tie priority.", ""]
    if table.scope == "bounds":
        lines.append("The guarantees require all supplied intervals to cover the exact "
                     "finite-pool means simultaneously. Sampling coverage was not checked.")
    else:
        lines.append("Rounded cells assume exact subset means before rounding to nearest. "
                     "The guarantees exclude replay noise and generalization to new samples.")
    lines.append("")
    lines.append("The single-slot mean is unconstrained across models." if table.f1 is None
                 else f"The exact common single-slot mean is {table.f1}.")
    if table.cap is not None:
        lines.extend(["", f"**Conditional shape assumption** — The sum of upward changes "
                      f"in each mean rank profile is at most {table.cap} in probability units."])
    if summary["incompatible"]:
        labels = ", ".join(mark + m + mark for m in summary["incompatible"])
        lines.extend(["", f"**Incompatible reports** for {labels}. No profile fits all supplied "
                      "intervals under the stated assumptions. All decisions are withheld."])
        return "\n".join(lines) + "\n"
    if many:
        lines.extend(["", f"The allowed loss is {table.loss_label} percentage points (pp). "
                      "A candidate on an abstention row is the fallback only if forced."])
    columns = ["K"] + [f"{mark}{m}{mark} (%)" for m in names]
    if many:
        columns += ["Candidate", "Loss bound (pp)", "Decision"]
    lines.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
    for k in table.targets:
        row = [str(k)]
        for m in names:
            lo, hi = bounds[m][k]
            observed = " †" if k in table.spans[m] else ""
            row.append(f"[{percent(lo)}, {percent(hi, True)}]{observed}")
        if many:
            d = summary["decisions"][str(k)]
            row.extend([mark + d["candidate"] + mark, percent(Q(d["upper_loss"]), True), d["status"]])
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "† An input cell was supplied. The displayed limits use all reports "
                  "for that model and round outward. Calculations use exact fractions."])
    if many:
        lines.extend(["", "Strict means a unique winner. Co-best allows a tie. "
                      "The loss bound compares the candidate with the best listed model at that K. "
                      "Bounds are computed separately by model, so the comparison can be conservative."])
    if summary["suggest"]:
        ks = ", ".join(map(str, summary["suggest"]))
        reason = "largest abstention losses" if many else "widest intervals"
        lines.extend(["", f"**Next budgets to measure** — K = {ks}. Among targets with missing "
                      f"cells, these have the {reason}. This is a heuristic."])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "verify"),
                        help="audit writes the certificate, verify checks it without optimization")
    parser.add_argument("input", type=Path, help="table and assumptions in JSON")
    parser.add_argument("certificate", type=Path, help="JSON certificate path")
    parser.add_argument("--markdown", type=Path, help="write the report here instead of stdout")
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in (args.input, args.certificate, args.markdown) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("use a different path for each file")
    try:
        table = Table(load(args.input))
        cert = audit(table) if args.action == "audit" else load(args.certificate)
        report = markdown(table, *verify(table, cert))
        if args.action == "audit":
            args.certificate.write_text(json.dumps(cert, sort_keys=True, indent=2) + "\n",
                                        encoding="utf-8")
        if args.markdown:
            args.markdown.write_text(report, encoding="utf-8")
        else:
            print(report, end="")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as e:
        parser.error(f"{args.action} failed ({type(e).__name__}) {e}")


if __name__ == "__main__":
    main()

### rank2/shape.py

"""Sharp mean rank-profile sensitivity with exact primal and dual certificates.

Only the standard library is required. Spans are {budget: (lo, hi)} in [0,1]
units. A cap limits the sum of positive adjacent changes in the mean profile.
Zero means nonincreasing, None unrestricted. All arithmetic is rational.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, gcd, lcm
from operator import index


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _q(v):
    if isinstance(v, Q):
        # Fractions built from NumPy scalars may still hold fixed-width ints.
        return Q(int(v.numerator), int(v.denominator))
    return Q(str(v))


def _int(v):
    if isinstance(v, str):
        _check(str(int(v)) == v, 'expected canonical integer')
        return int(v)
    _check(not isinstance(v, bool), 'unexpected boolean')
    return index(v)


def variation(profile):
    """V(x) = sum_i max(0, x[i+1]-x[i]), in probability units."""
    v = tuple(map(_q, profile))
    return sum((b-a for a, b in zip(v, v[1:]) if b > a), Q())


@lru_cache(maxsize=2048)
def _row(t, k):
    return tuple(comb(j, k-1) for j in reversed(range(t)))


def _dot(a, b):
    return sum(map(int.__mul__, a, b))


class _Inputs:
    def __init__(self, t, span, cap):
        self.t = _int(t)
        _check(self.t >= 2, 'expected at least two ranks')
        bands = {}
        for raw, (left, right) in span.items():
            k = _int(raw)
            _check(k not in bands and 1 <= k <= self.t, 'bad or repeated report budget')
            lo, hi = max(Q(0), _q(left)), min(Q(1), _q(right))
            _check(lo <= hi, 'empty individual report interval')
            bands[k] = lo, hi
        self.span = dict(sorted(bands.items()))
        self.keys = tuple(self.span)
        self.raw = tuple(_row(self.t, k) for k in self.keys)
        self.dens = tuple(comb(self.t, k) for k in self.keys)
        self.cap = None if cap is None else _q(cap)
        _check(self.cap is None or self.cap >= 0, 'negative upward variation')
        self.meta = dict(t=self.t, cap=None if self.cap is None else str(self.cap),
                         span={str(k): [str(a), str(b)] for k, (a, b) in self.span.items()})


def _word_best(scores, cost, monotone):
    """Price a binary grade word with a charge for every 0-to-1 transition."""
    if monotone:
        best = total = mask = 0
        for i, v in enumerate(scores):
            total += v
            if total > best:
                best, mask = total, (1 << (i+1))-1
        return best, mask
    if cost == 0:
        return (sum(v for v in scores if v > 0),
                sum(1 << i for i, v in enumerate(scores) if v > 0))
    low, high = 0, scores[0]
    a, b = 0, 1
    for i, v in enumerate(scores[1:], 1):
        one, bits = (low-cost, a) if low-cost > high else (high, b)
        if high > low:
            low, a = high, b
        high, b = one+v, bits | (1 << i)
    return (low, a) if low >= high else (high, b)


def _rises(mask):
    return ((mask >> 1) & ~mask).bit_count()


def _word_score(mask, raw):
    return sum(v for i, v in enumerate(raw) if mask >> i & 1)


class _Simplex:
    """Implicit binary-word LP. The basis uses at most 2*len(span)+2 rows.

    The tableau stores d B^{-1}, d B^{-1} B_ref and d B^{-1} b, all integral,
    with d=|det B|. b is the RHS scaled by a common denominator. B_ref gives
    symbolic lexicographic perturbations, reset at the end of phase one.
    """
    def __init__(self, data):
        self.data = data
        m = self.m = len(data.keys)
        self.monotone = data.cap == 0
        self.charge = data.cap is not None and 0 < data.cap < data.t//2
        self.size = n = 1+2*m+int(self.charge)
        values = [Q(1)]
        for end in (1, 0):
            values.extend(data.span[k][end]*d for k, d in zip(data.keys, data.dens))
        if self.charge:
            values.append(data.cap)
        self.scale = lcm(*(v.denominator for v in values))
        self.tab = []
        self.basis = [('w', 0)] + [('u', j) for j in range(m)] + [('a', j) for j in range(m)]
        if self.charge:
            self.basis.append(('v', 0))
        self.slacks = {('u', i): (1+i, 1) for i in range(m)}
        self.slacks.update({('l', i): (1+m+i, -1) for i in range(m)})
        if self.charge:
            self.slacks['v', 0] = n-1, 1
        self.artificial = {('a', i): (1+m+i, 1) for i in range(m)}
        self.columns = {}
        self.det = 1
        for j, v in enumerate(values):
            unit = [int(i == j) for i in range(n)]
            self.tab.append(unit*2 + [int(v*self.scale)])

    def _column(self, key):
        if key in self.columns:
            return self.columns[key]
        n = self.size
        kind, ident = key
        if kind == 'w':
            vals = [_word_score(ident, raw) for raw in self.data.raw]
            col = [1]+vals+vals
            if self.charge:
                col.append(_rises(ident))
        else:
            row, value = (self.artificial if kind == 'a' else self.slacks)[key]
            col = [0]*n
            col[row] = value
        self.columns[key] = col
        return col

    def _pivot(self, entering):
        col, n = self._column(entering), self.size
        direction = [_dot(row[:n], col) for row in self.tab]
        leave = None
        for i, x in enumerate(direction):
            if x <= 0:
                continue
            if leave is None:
                leave = i
                continue
            a, b, y = self.tab[i], self.tab[leave], direction[leave]
            diff = a[-1]*y - b[-1]*x
            if diff == 0:
                for j in range(n, 2*n):
                    diff = a[j]*y - b[j]*x
                    if diff:
                        break
            if diff < 0:
                leave = i
        _check(leave is not None, 'unexpected unbounded LP')
        u = direction[leave]
        pivot = self.tab[leave]
        for i, (v, row) in enumerate(zip(direction, self.tab)):
            if i != leave:
                if v:
                    updated = [(u*x-v*y)//self.det for x, y in zip(row, pivot)]
                elif u != self.det:
                    updated = [u*x//self.det for x in row]
                else:
                    continue
                _check(updated[-1] >= 0, 'lost primal feasibility')
                self.tab[i] = updated
        self.det = u
        self.basis[leave] = entering

    def optimize(self, mode, k=None, sign=1):
        data, m, n = self.data, self.m, self.size
        phase = mode == 'phase'
        minimum = mode == 'minimum'
        target = None if k is None else _row(data.t, k)
        slacks = dict(self.slacks)
        if phase:
            slacks.update(self.artificial)
        while True:
            p = [0]*n
            for (kind, ident), row in zip(self.basis, self.tab):
                if phase:
                    c = -int(kind == 'a')
                elif kind != 'w':
                    continue
                elif minimum:
                    c = -_rises(ident)
                else:
                    c = sign*_word_score(ident, target)
                if c:
                    for j in range(n):
                        p[j] += c*row[j]
            net = [p[i+1]+p[i+1+m] for i in range(m)]
            residual = [0]*data.t if target is None else [sign*self.det*x for x in target]
            for a, raw in zip(net, data.raw):
                if a:
                    residual = [v-a*x for v, x in zip(residual, raw)]
            price = p[-1] if self.charge else 0
            value, mask = _word_best(residual, price + int(minimum)*self.det, self.monotone)
            improvement, entering = value-p[0], ('w', mask)
            for key, (i, v) in slacks.items():
                gain = -p[i]*v - int(key[0] == 'a')*self.det
                if gain > improvement:
                    improvement, entering = gain, key
            if improvement <= 0:
                break
            self._pivot(entering)
        scale = self.det*(comb(data.t, k) if k is not None else 1)
        coefs = {str(b): str(Q(a*d, scale))
                 for b, a, d in zip(data.keys, net, data.dens) if a}
        return dict(coef=coefs, penalty=str(Q(price, scale)))

    def phase_one(self):
        if not any(lo for lo, hi in self.data.span.values()):
            # The zero word with zero artificial mass is already feasible.
            cert = None
        else:
            cert = self.optimize('phase')
        if any(col[0] == 'a' and row[-1] > 0 for col, row in zip(self.basis, self.tab)):
            return cert
        n = self.size
        for i, (kind, ident) in enumerate(self.basis):
            if kind == 'a':
                # The lower slack is the negative of this basic artificial column.
                self.basis[i] = ('l', ident)
                self.tab[i] = [-v for v in self.tab[i]]
            self.tab[i][n:2*n] = [self.det*int(i == j) for j in range(n)]
        return None

    def profile(self):
        den = self.scale*self.det
        vals = [0]*self.data.t
        for (kind, mask), row in zip(self.basis, self.tab):
            if kind == 'w' and row[-1]:
                for i in range(self.data.t):
                    if mask >> i & 1:
                        vals[i] += row[-1]
        factor = gcd(den, *vals)
        return den//factor, tuple(v//factor for v in vals)


def _encode(profile):
    den, vals = profile
    return [str(den), [str(v) for v in vals]]


def _number(profile, k):
    den, vals = profile
    return Q(_dot(_row(len(vals), k), vals), den*comb(len(vals), k))


def _var(profile):
    den, vals = profile
    return Q(sum(b-a for a, b in zip(vals, vals[1:]) if b > a), den)


def _decode(data, raw):
    den, vals = raw
    den, vals = _int(den), tuple(map(_int, vals))
    _check(den > 0 and len(vals) == data.t and all(0 <= v <= den for v in vals), 'bad profile')
    profile = den, vals
    for k, (lo, hi) in data.span.items():
        _check(lo <= _number(profile, k) <= hi, 'profile violates a reported value')
    _check(data.cap is None or _var(profile) <= data.cap, 'profile violates the variation cap')
    return profile


def _dual(data, proof, k=None, sign=1, minimum=False):
    """A telescoping upper proof independent of basis construction and word pricing."""
    penalty = _q(proof['penalty'])
    _check(penalty >= 0 and (data.cap is not None or not penalty), 'invalid shape multiplier')
    value = (data.cap or Q(0))*penalty
    cost = penalty + int(minimum)
    parts = []
    if k is not None:
        parts.append((Q(sign, comb(data.t, k)), _row(data.t, k)))
    for key, raw in proof['coef'].items():
        s, a = _int(key), _q(raw)
        _check(s in data.span, 'coefficient for unreported budget')
        value += a*data.span[s][int(a >= 0)]
        parts.append((-a/comb(data.t, s), _row(data.t, s)))
    den = lcm(cost.denominator, *(a.denominator for a, row in parts))
    r = [0]*data.t
    for a, row in parts:
        w = int(a*den)
        r = [v+w*x for v, x in zip(r, row)]
    # Transfer positive residual weight to an earlier rank. At edge i,
    # h*(x[i+1]-x[i]) <= cost*positive_part(x[i+1]-x[i]).
    # With monotonicity alone every nonnegative transfer is valid.
    total = flow = 0
    limit = int(cost*den)
    for i in range(data.t-1, 0, -1):
        v = max(0, r[i]+flow)
        flow = v if data.cap == 0 else min(v, limit)
        total += v-flow
    return value + Q(total+max(0, r[0]+flow), den)


def _failure(data, cert):
    bound = _dual(data, cert)
    _check(bound < 0, 'missing strict infeasibility certificate')
    norm = sum(abs(_q(v)) for v in cert['coef'].values())
    return dict(**data.meta, status='infeasible', minimum=None, bounds={}, dual=cert,
                relaxation_lower=str(-bound/norm))


def _check_failure(data, proof):
    _check(proof == _failure(data, proof['dual']), 'invalid infeasibility report')


def diagnose(t, span):
    """Exact minimum upward variation compatible with the observation intervals."""
    data = _Inputs(t, span, None)
    lp = _Simplex(data)
    cert = lp.phase_one()
    if cert is not None:
        return _failure(data, cert)
    cert = lp.optimize('minimum')
    profile = lp.profile()
    result = dict(**data.meta, status='feasible', minimum=str(_var(profile)), dual=cert,
                  profile=_encode(profile))
    verify_diagnosis(t, span, result)
    return result


def verify_diagnosis(t, span, proof):
    """Rational minimum, or None for mutually inconsistent observations."""
    data = _Inputs(t, span, None)
    if proof['status'] == 'infeasible':
        _check_failure(data, proof)
        return None
    _check(proof['status'] == 'feasible' and all(proof[k] == v for k, v in data.meta.items()),
           'inconsistent diagnosis')
    value = _var(_decode(data, proof['profile']))
    _check(value == _q(proof['minimum']) == -_dual(data, proof['dual'], minimum=True),
           'minimum does not match certificates')
    return value


def _targets(t, targets):
    ks = list(range(2, t+1)) if targets is None else list(map(_int, targets))
    _check(ks and len(set(ks)) == len(ks) and all(1 <= k <= t for k in ks),
           'empty, invalid or repeated targets')
    return ks


def intervals(t, span, cap=0, targets=None):
    """Sharp attainable target intervals and JSON-safe certificates, default k=2..t."""
    data = _Inputs(t, span, cap)
    ks = _targets(data.t, targets)
    lp = _Simplex(data)
    failure = lp.phase_one()
    if failure is not None:
        return _failure(data, failure)
    bounds = {str(k): [None, None] for k in ks}
    proofs = {str(k): [None, None] for k in ks}
    unique = {}
    # Warm-start from the preceding target's basis. The reported order is independent.
    for j, sign in enumerate((-1, 1)):
        for k in sorted(ks, reverse=bool(j)):
            if k in data.span and data.span[k][0] == data.span[k][1]:
                dual = dict(coef={str(k): str(sign)}, penalty='0')
            else:
                dual = lp.optimize('target', k, sign)
            profile = lp.profile()
            value = _number(profile, k)
            bounds[str(k)][j] = str(value)
            proofs[str(k)][j] = dict(profile=unique.setdefault(profile, len(unique)), **dual)
    return dict(**data.meta, status='feasible', targets=ks, bounds=bounds, proofs=proofs,
                profiles=[_encode(p) for p in unique])


def verify(t, span, cap, proof):
    """Return {k:(Fraction low, Fraction high)} or {} for certified infeasibility."""
    data = _Inputs(t, span, cap)
    if proof['status'] == 'infeasible':
        _check_failure(data, proof)
        return {}
    _check(proof['status'] == 'feasible' and all(proof[k] == v for k, v in data.meta.items()),
           'inconsistent interval report')
    ks = list(map(_int, proof['targets']))
    _check(ks and len(set(ks)) == len(ks) and all(1 <= k <= data.t for k in ks), 'bad targets')
    _check(set(map(str, ks)) == set(proof['bounds']) == set(proof['proofs']), 'missing target')
    profiles = [_decode(data, p) for p in proof['profiles']]
    result = {}
    for k in ks:
        row, certs = proof['bounds'][str(k)], proof['proofs'][str(k)]
        _check(len(row) == len(certs) == 2, 'missing endpoint')
        result[k] = tuple(map(_q, row))
        for value, cert, sign in zip(result[k], certs, (-1, 1)):
            j = _int(cert['profile'])
            _check(0 <= j < len(profiles), 'missing primal witness')
            _check(_number(profiles[j], k) == value, 'unattained endpoint')
            _check(sign*value == _dual(data, cert, k, sign), 'dual bound differs from endpoint')
        _check(result[k][0] <= result[k][1], 'reversed interval')
    return result


def _moments(t, f1, f2):
    t, f1, f2 = _int(t), _q(f1), _q(f2)
    _check(t >= 2 and 0 <= f1 <= 1 and 0 <= f2 <= 1, 'invalid exact reports')
    m = t*f1
    return t, m, (2*t-1)*m-t*(t-1)*f2


def monotone_moments(t, f1, f2, targets=None):
    """Closed forms for all budgets under monotonicity and exact F1,F2.

    Returns {k: (Fraction lo, Fraction hi)}, or {} if incompatible.
    A single feasible profile attains all lower endpoints simultaneously.
    A second profile attains all upper endpoints simultaneously.
    """
    t, m, z = _moments(t, f1, f2)
    ks = _targets(t, targets)
    a = int(m)
    if not (2*a+1)*m-a*(a+1) <= z <= t*m:
        return {}

    def lower(mean, second):
        if mean == 0:
            return {0: Q(1)}
        # At a knot use the interval ending there, including the case z = t*m.
        h = max(1, -(-second//mean)-1)
        left = ((h+1)*mean-second)/h
        right = (second-h*mean)/(h+1)
        return {0: 1-left-right, h: left, h+1: right}

    low = lower(m, z)
    high = {t-j: p for j, p in lower(t-m, t*t-2*t*m+z).items()}

    def accuracy(k, law):
        return 1-sum(p*comb(t-j, k) for j, p in law.items())/comb(t, k)

    return {k: (accuracy(k, low), accuracy(k, high)) for k in ks}


def full_list(t, f1, f2, cap=0):
    """Exact O(t) characterization for F_t from F1,F2 with any variation cap.

    Returns (Fraction lo, Fraction hi) or None for incompatibility.
    See shape.md for witnesses by packing the earliest or latest tail ranks.
    """
    t, m, z = _moments(t, f1, f2)
    d = Q(1) if cap is None else min(Q(1), _q(cap))
    _check(d >= 0, 'negative upward variation')
    n = t-1

    def slacks(u):
        # Each expression is affine in u and must be nonnegative.
        r = m-u
        yield r
        center = u+(n+2)*r-z
        yield center+d*(n*n//4)
        for q in (Q(1), u+d):
            # Satisfy both possible upper cutoffs, equivalent to their minimum.
            yield n*q-r
            for h in range(n+1):
                yield z-u-(2*h+3)*r+h*(h+1)*q
            for j in range((n+1)//2):
                intercept = center+d*j*(j+1)
                slope = n-2*j-1
                yield intercept+slope*r
                yield intercept+slope*(n*q-r)

    lo, hi = Q(0), Q(1)
    for a, b in zip(slacks(Q(0)), slacks(Q(1))):
        if a < 0 and b < 0:
            return None
        if a < 0:
            lo = max(lo, a/(a-b))
        if b < 0:
            hi = min(hi, a/(a-b))
        if lo > hi:
            return None
    return lo, hi

### rank2/evidence/ordinals.json

{"bases": 13, "common_shift_switches": 0, "decisions": 2560, "endpoint": 139, "joint_credit_vectors": 5769, "legal_assignments": 9550, "requested_order_checked": true, "rows": 512, "sharp_lead": 128, "strict_orders": 6227020800, "switches_per_base": 132}

### rank2/evidence/gpqa_replay.json

{
  "competitors": {
    "ArmoRM-Llama3-8B-v0.1": {
      "range": [
        -218,
        383
      ],
      "released": 54,
      "strict_loss": 5.276509997127552e-10,
      "tie": 3.649521769032734e-10
    },
    "Athene-RM-8B": {
      "range": [
        -168,
        367
      ],
      "released": 105,
      "strict_loss": 8.673725410874424e-19,
      "tie": 1.1004055611410057e-18
    },
    "Eurus-RM-7b": {
      "range": [
        -139,
        436
      ],
      "released": 132,
      "strict_loss": 2.6869805081209676e-40,
      "tie": 6.5518495627993e-40
    },
    "Llama-3-OffsetBias-RM-8B": {
      "range": [
        -194,
        419
      ],
      "released": 107,
      "strict_loss": 6.069827629773133e-20,
      "tie": 7.13094935990998e-20
    },
    "Skywork-Reward-Gemma-2-27B": {
      "range": [
        -166,
        538
      ],
      "released": 163,
      "strict_loss": 9.892435256934202e-51,
      "tie": 2.527647655368281e-50
    },
    "Skywork-Reward-Llama-3.1-8B": {
      "range": [
        -245,
        372
      ],
      "released": 66,
      "strict_loss": 1.0261280010669294e-07,
      "tie": 5.625556541096463e-08
    },
    "Starling-RM-34B": {
      "range": [
        -227,
        362
      ],
      "released": 54,
      "strict_loss": 1.4438571271813023e-09,
      "tie": 9.692204706439774e-10
    },
    "Starling-RM-7B-alpha": {
      "range": [
        -151,
        525
      ],
      "released": 173,
      "strict_loss": 4.3492631418871836e-51,
      "tie": 1.1954517708228592e-50
    },
    "internlm2-1_8b-reward": {
      "range": [
        -186,
        487
      ],
      "released": 139,
      "strict_loss": 2.285227451711143e-33,
      "tie": 3.9226524711826996e-33
    },
    "internlm2-20b-reward": {
      "range": [
        -248,
        372
      ],
      "released": 42,
      "strict_loss": 1.4084352075601677e-06,
      "tie": 6.995418597876195e-07
    },
    "internlm2-7b-reward": {
      "range": [
        -180,
        425
      ],
      "released": 115,
      "strict_loss": 4.046152879724893e-24,
      "tie": 5.650415485126594e-24
    },
    "nemotron-4-340b-reward": {
      "range": [
        -207,
        383
      ],
      "released": 65,
      "strict_loss": 1.2787505268670733e-12,
      "tie": 1.0704425062362656e-12
    }
  },
  "decisions": 2560,
  "endpoint": 139,
  "guarantee": 128,
  "histogram": {
    "-1": 70,
    "-2": 32,
    "-3": 22,
    "-4": 9,
    "-5": 3,
    "0": 177,
    "1": 99,
    "2": 45,
    "3": 30,
    "4": 14,
    "5": 11
  },
  "leader": "Athene-RM-70B",
  "legal": 9550,
  "loss_or_tie_union_bound": 2.270153462835019e-06,
  "lower": 1.4084352075601677e-06,
  "maximum_guarantee": 128,
  "negative_tests": [
    "side",
    "disjointness",
    "wrong owner or shift"
  ],
  "orders": 6227020800,
  "released": [
    1459,
    1513,
    1408,
    1381,
    1406,
    1350,
    1447,
    1459,
    1340,
    1374,
    1471,
    1398,
    1448
  ],
  "rows": 512,
  "runner_up": "internlm2-20b-reward",
  "strict_bracket": [
    1.4e-06,
    1.52e-06
  ],
  "strict_union_bound": 1.5130207945452095e-06,
  "witnesses": [
    {
      "high": 1539,
      "leader": 0,
      "low": 1400,
      "switches": 132
    },
    {
      "high": 1543,
      "leader": 1,
      "low": 1404,
      "switches": 132
    },
    {
      "high": 1547,
      "leader": 2,
      "low": 1408,
      "switches": 132
    },
    {
      "high": 1539,
      "leader": 3,
      "low": 1400,
      "switches": 132
    },
    {
      "high": 1547,
      "leader": 4,
      "low": 1408,
      "switches": 132
    },
    {
      "high": 1538,
      "leader": 5,
      "low": 1399,
      "switches": 132
    },
    {
      "high": 1544,
      "leader": 6,
      "low": 1405,
      "switches": 132
    },
    {
      "high": 1545,
      "leader": 7,
      "low": 1406,
      "switches": 132
    },
    {
      "high": 1541,
      "leader": 8,
      "low": 1402,
      "switches": 132
    },
    {
      "high": 1544,
      "leader": 9,
      "low": 1405,
      "switches": 132
    },
    {
      "high": 1544,
      "leader": 10,
      "low": 1405,
      "switches": 132
    },
    {
      "high": 1541,
      "leader": 11,
      "low": 1402,
      "switches": 132
    },
    {
      "high": 1540,
      "leader": 12,
      "low": 1401,
      "switches": 132
    }
  ]
}

### rank2/evidence/verify_joint.json

{
  "rows": 512,
  "models": 13,
  "entries_per_model": 16384,
  "passed": true,
  "coverage": {
    "shown_slots": 4330,
    "repeated_slots": 26,
    "error_rows": 4,
    "frozen_slots": 4445,
    "text_providers": 7,
    "error_cells": 4
  },
  "joint": {
    "floors": [
      203,
      204,
      205,
      206,
      207,
      208,
      209,
      210,
      211,
      212,
      213,
      214,
      241
    ],
    "min_gain_pairs": 48,
    "min_loss_pairs": 50,
    "minimum_unused_pairs": 17,
    "max_pairs_required": 43,
    "max_entries": 86,
    "fractional_parts": {
      "5/6": 2,
      "1/2": 4,
      "0": 7
    },
    "passed": true,
    "strict_orders": 6227020800,
    "variants": 169,
    "min_adjacent": "1/6",
    "min_lead": "157/6",
    "min_lead_percentage_points": "3925/768"
  },
  "within_generator": {
    "floors": [
      210,
      211,
      212,
      213,
      214,
      215,
      216,
      217,
      218,
      219,
      220,
      221,
      231
    ],
    "min_gain_pairs": 24,
    "min_loss_pairs": 25,
    "minimum_unused_pairs": 0,
    "max_pairs_required": 36,
    "max_entries": 72,
    "fractional_parts": {
      "5/6": 2,
      "1/2": 4,
      "0": 7
    },
    "passed": true,
    "strict_orders": 6227020800,
    "variants": 169,
    "min_adjacent": "1/6",
    "min_lead": "55/6",
    "min_lead_percentage_points": "1375/768"
  },
  "job": "8149358"
}

### rank2/evidence/sixteen_ordinals.json

[{"1":[[63,0],[115,0],[116,0],[324,0],[326,0],[329,0],[330,0],[334,0],[336,0],[408,0]],"12":[[350,0],[358,0],[364,0],[369,0],[382,0],[383,0],[604,0],[605,0]]},{"1":[[198,0],[201,0],[203,0],[209,0],[211,0],[226,0],[231,0],[240,0],[313,0],[314,0],[316,0],[317,0],[318,0],[429,0],[433,0],[434,0],[435,0],[439,0],[449,0],[467,0],[489,0]],"12":[[21,0],[40,0],[65,0],[70,0],[73,0],[78,0],[82,0],[84,0],[85,0],[89,0],[98,0],[99,0],[101,0],[398,0],[399,0],[400,0],[401,0],[405,0],[406,0],[408,0],[413,0],[416,0],[425,0],[427,0],[430,0],[431,0],[432,0],[506,0],[524,0],[538,0],[550,0],[552,0],[573,0],[580,0],[582,0],[583,0]]}]

### rank2/evidence/verified_sixteen.json

{
  "worlds": [
    {
      "swaps": [
        10,
        8
      ],
      "leader": 1,
      "runner": 12,
      "lead_pp": 2.24609375,
      "changed_entries": 36,
      "difference_pp": [
        0.0,
        1.3404107862903225,
        1.7012270035282258,
        1.8576775120504263,
        1.9500108459527616,
        2.011375387507559,
        2.051517107494968,
        2.0750803497931383,
        2.085346718821304,
        2.0849416874789317,
        2.0760676283400348,
        2.060674072046158,
        2.0405771224230915,
        2.0175155846307313,
        1.9931545820591556,
        1.969058747157729,
        1.9466553875176988,
        1.9272011444023982,
        1.9117588745882135,
        1.9011867349119385,
        1.8961387932731513,
        1.8970753433807355,
        1.9042808361751067,
        1.91788749281015,
        1.9379029423997194,
        1.964240474321391,
        1.9967506368683459,
        2.0352529286012238,
        2.079566217237903,
        2.1295362903225805,
        2.18505859375,
        2.24609375
      ]
    },
    {
      "swaps": [
        21,
        36
      ],
      "leader": 12,
      "runner": 1,
      "lead_pp": 2.24609375,
      "changed_entries": 114,
      "difference_pp": [
        0.0,
        1.3404107862903225,
        1.7039637411794355,
        1.8626680469619021,
        1.9525802453081136,
        2.0090000558886345,
        2.0445520853078185,
        2.0658583457917787,
        2.077042821489912,
        2.080544023950274,
        2.077511426846818,
        2.068134258297525,
        2.0519064701587677,
        2.0278164206872846,
        1.9944713108940322,
        1.9501762619022003,
        1.8929866471474164,
        1.820746679339991,
        1.731121665943292,
        1.621627368801586,
        1.4896575998641564,
        1.3325101013130738,
        1.1474104059171724,
        0.9315333900202504,
        0.6820223919728741,
        0.3960059478289369,
        0.0706123316892281,
        -0.2970178453489989,
        -0.7097207346270161,
        -1.1702998991935485,
        -1.6815185546875,
        -2.24609375
      ]
    }
  ],
  "archived_totals": [
    "493/2",
    "243"
  ],
  "cells_per_world": 208,
  "verified": true,
  "deterministic_pp": 2.24609375,
  "randomized_pp": 1.123046875
}

### rank2/evidence/verified_three.json

{
  "printed_bp": [
    [
      4573,
      4572,
      4570
    ],
    [
      4832,
      4827,
      4821
    ],
    [
      4286,
      4274,
      4261
    ],
    [
      4075,
      4067,
      4060
    ],
    [
      4305,
      4302,
      4300
    ],
    [
      4309,
      4306,
      4301
    ],
    [
      4368,
      4357,
      4346
    ],
    [
      4251,
      4245,
      4240
    ],
    [
      3888,
      3880,
      3873
    ],
    [
      4316,
      4319,
      4323
    ],
    [
      4577,
      4581,
      4586
    ],
    [
      4413,
      4414,
      4414
    ],
    [
      4724,
      4732,
      4739
    ]
  ],
  "winner": 1,
  "closest_upper": 12,
  "centers_bp": [
    4567,
    4814,
    4247,
    4054,
    4299,
    4294,
    4335,
    4236,
    3867,
    4328,
    4592,
    4413,
    4745
  ],
  "error_pp": "171/3100",
  "certified_pp": "1797/3100"
}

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
    expected={
        (32,5):[2,5,10,20,30],(32,9):[2,3,5,7,10,16,21,28,32],
        (32,10):[2,3,4,6,9,13,18,24,29,32],(64,10):[2,3,5,7,12,19,29,42,54,63],
        (64,11):[2,3,4,7,9,15,22,32,44,56,63]}
    assert len(record['records'])==len(expected)==5
    for a in record['records']:
        p=E/'reporting'/('optimum_%d_%d.json.gz'%(a['t'],a['m']))
        x=verify_optimum(design(p))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==a['source']
        pair=a['t'],a['m']
        assert (x['t'],x['m'])==pair and Q(x['noise'])==Q(1,20000)
        assert expected.pop(pair)==a['nodes']==x['nodes'] and x['worst']==a['k']
        assert x['unique_certified'] and x['radius']==a['radius']
        assert Q(x['radius'])!=Q(1,2000)
        assert (Q(x['radius'])<Q(1,2000))==(pair in [(32,10),(64,11)])
        assert x['leaves']==a['leaves'] and a['tables']==comb(pair[0]-1,pair[1])
        print('optimal',x['t'],x['m'],x['nodes'],x['percentage_points'],'pp')
    assert not expected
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

### patterns.py

"""Exact verification of the synthetic example. No solver or external data."""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb


def panel(m, a, successes):
    """Fixed slots. The first m slots pass. Higher integer scores win."""
    n = len(successes)
    assert n and any(successes) and 0 < a < m
    # C_i has a passes then a failures. D_i has m-a failures then m-a passes.
    # The unpermuted global score order is C_0 D_0 ... C_(n-1) D_(n-1).
    s = sum(successes)
    start = n - s + 1
    order = list(range(1, start)) + [0] + list(range(start, n))
    by_grade = {False: [], True: []}
    for i, j in enumerate(order):
        c = [2*m*(n-j)-r for r in range(2*a)]
        d = [2*m*(n-i)-2*a-r for r in range(2*(m-a))]
        passes = c[:a]+d[m-a:]
        failures = c[a:]+d[:m-a]
        by_grade[max(passes)>max(failures)].append(tuple(passes+failures))
    return [by_grade[success].pop() for success in successes]


def records(rows, m, a):
    """Every assignment is a permutation. Constant row or column credits suffice."""
    out = []
    for row in rows:
        assert len(set(row)) == 2*m
        matrix = [[int(p > f) for f in row[m:]] for p in row[:m]]
        assert all(len(set(x)) == 1 for x in matrix) or len(set(map(tuple, matrix))) == 1
        assert sum(matrix[i][i] for i in range(m)) == a
        if m <= 4:
            assert all(sum(matrix[i][j] for i, j in enumerate(p)) == a
                       for p in permutations(range(m)))
        out.append(max(row[:m]) > max(row[m:]))
    scores = tuple(tuple(sorted(x for row in rows for x in row[j:j+m])) for j in (0, m))
    return scores, tuple(out)


def F(rows, k):
    """Direct subset counts by position of their largest scalar score."""
    t = len(rows[0])
    return Q(sum(comb(sum(v < x for v in row), k-1)
                 for row in rows for x in row[:t//2]), len(rows)*comb(t, k))


def verify():
    # Enumerate all nonempty solved sets on small panels.
    for m in range(2, 5):
        for a in range(1, m):
            for n in range(1, 6):
                reference = records(panel(m, a, (True,)*n), m, a)[0]
                for bits in product((False, True), repeat=n):
                    if any(bits):
                        assert records(panel(m, a, bits), m, a) == (reference, bits)
    # Check the two possible words when every matching has the same subtotal.
    for m in range(2, 6):
        for a in range(1, m):
            found = set()
            for passes in combinations(range(2*m), m):
                q = [tuple(int(i < j) for j in range(2*m) if j not in passes) for i in passes]
                if sum(q[i][i] for i in range(m)) != a:
                    continue
                if all(sum(q[i][j] for i, j in enumerate(p)) == a
                       for p in permutations(range(m))):
                    found.add(''.join(str(int(i in passes)) for i in range(2*m)))
            assert found == {'1'*a+'0'*m+'1'*(m-a), '0'*(m-a)+'1'*m+'0'*a}
    # All 16! matchings at width 32 are covered by the matrix identity above.
    wins, one = (True,)*16, (True,)+(False,)*15
    gaps = {}
    for a in (15, 14):
        for bits in (wins, one):
            z = panel(16, a, bits)
            assert records(z, 16, a) == (records(panel(16, a, wins), 16, a)[0], bits)
            gaps[a, bits] = [F(z, k) for k in range(1, 33)]
    left = [u-v for u, v in zip(gaps[15,wins], gaps[14,one])]
    right = [u-v for u, v in zip(gaps[15,one], gaps[14,wins])]
    assert left[0] == right[0] == 0 and left[1] == right[1] == Q(1,31)
    assert all(x > 0 > y for x, y in zip(left[2:], right[2:]))
    assert left[-1] == -right[-1] == Q(15,16)
    return left, right


if __name__ == '__main__':
    left, right = verify()
    print('K, A-minus-B percentage points in the two synthetic panels')
    for k in (2, 3, 8, 16, 32):
        print(k, *(f'{float(row[k-1]*100):+.2f}' for row in (left,right)))
    print('PASS')

### gaps.py

"""Tabulate omission bounds and simultaneous paired bands from existing summaries."""
from pathlib import Path
from statistics import median
import json

ROOT=Path(__file__).resolve().parents[2]/'rank2/evidence'


def census(verbose=False):
    total=[0,0,0,0]
    radii=[]
    rows=[]
    common=[]
    for path in sorted((ROOT/'shape').glob('*_shape.json')):
        tag=path.stem.removesuffix('_shape')
        source=json.loads((ROOT/'census'/(tag+'_census.json')).read_text())
        t=source['t']
        b=source['bands']['fband'][0]
        acc=source['utility']
        records=json.loads(path.read_text())['records']
        judges=records['powers']['rows']
        assert [j['model'] for j in judges]==source['models']
        bounds=[j['shapes']['box'] for j in judges]
        assert all(j['covers'] for j in bounds)
        cells=[0]*4
        for k in range(2,t+1):
            if (k & (k-1))==0:
                continue
            order=sorted(range(len(acc)),key=lambda j:-acc[j][k-1])
            a,c=order[:2]
            lead=acc[a][k-1]-acc[c][k-1]
            lower=bounds[a]['lo'][k-2]-max(bounds[j]['hi'][k-2] for j in order[1:])
            radius=sum((bounds[j]['hi'][k-2]-bounds[j]['lo'][k-2])/2 for j in [a,c])
            radii.append((radius,b))
            assert lower<=lead+1e-12
            assert abs(lower)>1e-10 and abs(lead-b)>1e-10
            cell=2*int(lower>0)+int(lead>b)
            cells[cell]+=1
            total[cell]+=1
            if cell==1:
                assert tag in ('h6','h7') and 20 <= k <= 29
            if t==32 and k not in (2,5,10,20,30):
                alternative=[j['shapes']['box'] for j in records['exchange']['rows']]
                assert [j['model'] for j in records['exchange']['rows']]==source['models']
                assert all(j['covers'] for j in alternative)
                other=alternative[a]['lo'][k-2]-max(alternative[j]['hi'][k-2] for j in order[1:])
                assert other<=lead+1e-12
                assert min(abs(other),abs(lower-b),abs(other-b))>1e-10
                common.append((tag,k,lead,b,lower,other))
        if verbose:print(tag,sum(cells),cells)
        rows.append((tag, *cells))
    if verbose:
        print(len(rows),sum(total),total,sum(x>y for x,y in radii),[100*median(col) for col in zip(*radii)])
    assert len(rows)==16 and total==[244,20,213,38] and len(radii)==515
    assert sum(x>y for x,y in radii)==73
    assert len(common)==11*22
    def count(key):
        selected=[r for r in common if r[0] in key]
        def counts(r):
            _,k,g,b,l,h=r
            return [1,g>b,l>0,h>0,l>b,h>b,l<0 and g>b,l<0 and g>b and h>0,
                    l<0 and g>b and h>b,l>b and h<=b]
        return list(map(sum,zip(*map(counts,selected))))
    groups={'all':{r[0] for r in common}, 'both':{'h6','h7'},'M1':{'h7'},'M7':{'h6'},
            'L-G':{'llama_gsm'},'L-M':{'llama_math'}}
    counts={key:count(g) for key,g in groups.items()}
    if verbose:
        print('Table units, measured gap above band, strict wins x2, guaranteed leads above band x2,')
        print('powers unresolved with measured gap above band, how many design resolves or clears, losses')
        for key,values in counts.items():print(key,values)
    return total,rows,radii,counts


if __name__=='__main__':
    census(True)
