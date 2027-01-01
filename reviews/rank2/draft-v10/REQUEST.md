Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

When Does a Best-of-K Leaderboard Determine the Winner?
Anonymous ACL submission
Abstract
001
Across 16 archived panels, interpolation picked
002
the winning reward model at all 515 candidate
003
counts omitted from short best-of-K tables. Yet
004
the rounded columns and exact pass rate estab-
005
lish only 251 winners when the number of ques-
006
tions is unrestricted. We characterize which
007
accuracy curves multiple judges can realize on
008
the same binary-graded answers. The fraction
009
of questions with any passing answer gives a
010
common upper bound at every rank. Adding
011
this coverage statistic certifies 316 winners, in-
012
cluding all 58 whose measured leads exceed a
013
paired prompt bootstrap band. The full distri-
014
bution of pass counts certifies 377, though only
015
15 guaranteed leads exceed that band. Even
016
with the GPQA answers fixed, sixteen early
017
columns leave the winner at 32 open while two
018
late columns settle it. Certification changes no
019
interpolated choice.
020
1 Introduction
021
Which reward model best selects an answer from
022
32 candidates? On GPQA the answer is Athene. It
023
beats Nemotron by 0.684 percentage points (pp).
024
Suppose a reader sees the same questions, answers
025
and grades, every score used in the pairwise test and
026
the rounded selection accuracies of all 13 judges
027
at every size from one through sixteen. Could the
028
reader establish that Athene wins at 32?
029
Figure 1 shows why the answer is no. Yet the
030
rounded columns at 30 and 31 alone suffice. We
031
will verify this with a subtraction and a bound on
032
its error.
033
The full scores are public. Indeed, the original
034
pairwise leader wins at 32 on all five tasks in Pref-
035
erence Proxy Evaluations (PPE) (Frick et al., 2025;
036
LMArena, 2024). Our question arises when only a
037
report is available. A reader may want to compare
038
judges at a different budget. For example, Nguyen
039
et al. (2025) use the RewardBench leader among
040
four judges to rerank 30 responses. That appli-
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
Figure 1: Two ways to fill in untested scores on the same
GPQA answers. The curves show Athene’s unrounded
lead over Nemotron. All 13 × 16 early accuracies agree
at two decimals in percent. Each completion makes a
different judge win at 32 by 2.246 points.
cation also changes tasks. We ask what a report 042
establishes even before such a transfer. 043
A reward model ranks answers. The leaderboard 044
ranks reward models, which we call judges. We 045
say a report certifies a judge at a given size if that 046
judge wins strictly in every evaluation consistent 047
with the disclosed information. This separates three 048
questions. 049
Prediction Which judge does interpolation pick on
the evaluated answers?
Identification Could another judge win while every
reported number stays the same?
Sampling How large is the lead compared with
variation from resampling prompts?
050
The distinction has a practical consequence. Sup- 051
pose a lab publishes a new judge’s results on an 052
existing pool of graded answers. A reader who 053
lacks the new scores may still know how many 054
answers pass on each question. Even the fraction 055
with no passing answer can decide a comparison. 056
Our contribution is an exact test for what these dis- 057
closures imply. Bounds computed for one judge at 058
a time might appear too pessimistic. After all, the 059
judges have to rank the same answers. We prove 060
that under the stated information constraints the 061
1
extreme judges can coexist. This lets us count gen-
062
uine ambiguities and resolve comparisons in tables
063
already in print.
064
2 Sixteen columns or two?
065
Selection from a fixed pool. Each row contains
066
T answers to one question. A judge scores each
067
answer independently of which others are offered.
068
Draw K slots uniformly without replacement, take
069
the highest score and break top ties uniformly.
070
Write FK for the expected grade, averaged over
071
equally weighted rows. For binary pass labels this
072
is selection accuracy. A panel consists of the same
073
rows and grades for every judge.
074
Let xi be the mean grade at rank i, best first.
075
Within each row replace the grades in each tied
076
block by their average before averaging across
077
rows. Rank i wins when all K − 1 other slots
078
rank lower. Thus (Hosseini et al., 2024; Gui et al.,
079
2026; Wang et al., 2026)
080
FK = wKx, wKi =
(︁T−i
K−1
)︁
(︁T
K
)︁ . (1)
081
A uniform random ordering within ties gives the
082
same expectation. In particular F1 is the overall
083
pass rate and FT = x1. Equation 1 also works for
084
grades in [0, 1].
085
2.1 A certificate a reader can check
086
Consider the following percentages from the 512
087
GPQA rows in PPE. The final column extrapolates
088
one step using 2F31 − F30.
089
Judge 30 31 Estimate at 32
Athene 48.27 48.21 48.15
Nemotron 47.32 47.39 47.46
Other eleven ≤ 45.91
090
Why trust the estimated 0.69 pp lead? When one
091
or two slots are omitted, only the top three ranks
092
can win. Substituting their weights gives
093
2F31 − F30 = F32 +
x2 − x3
496
.
094
Each judge’s error is at most 100/496 pp plus
095
3(0.005) pp for rounding. Subtract the allowance
096
twice. Athene must lead by at least 0.256 pp.
097
Adding column 29 raises this to 0.579 pp (Ap-
098
pendix B). The calculation establishes a fact about
099
the evaluated answers. A claim about future
100
prompts needs separate evidence.
101
2.2 Why the early columns fail 102
Could a different calculation certify a winner from 103
columns one through sixteen? We rule out any 104
such calculation at the stated precision, even with 105
unusually detailed information about the original 106
evaluation. 107
Each GPQA row contains 32 responses from 108
one generator to one prompt. PPE tests five pass– 109
failure pairs per row, with a score tie going to the 110
answer on the right (LMArena, 2026). We keep 111
every tested score fixed. A completion assigns 112
scores to the remaining slots. We additionally keep 113
each judge’s distribution of scores on passes and 114
on failures, separately for each pass count. This 115
preserves pooled calibration within each group. 116
Exchanging two scores. Suppose a judge’s 117
unique highest score on one row and unique lowest 118
on another are both on untested passes. Require 119
the rows to have the same pass count m. Exchange 120
the scores if each moves to the opposite extreme on 121
its new row. The first row may now have a failure 122
on top while the second already had a pass on top. 123
Selection accuracy at 32 drops by one success. 124
Even an exhaustive extra comparison can miss 125
this change. In each row form L mixed pairs, using 126
each pass equally often and each failure equally of- 127
ten. For every such balanced assignment the judge 128
loses L/m wins on one row and gains L/m on the 129
other. Its pooled total stays fixed. The same con- 130
struction applies to failures. This cancellation con- 131
cerns totals. Individual pair outcomes can change. 132
Two witnesses. Using disjoint exchanges for 133
each of the two leaders, we obtain the following 134
numbers of successes at 32, counting tied choices 135
fractionally. The remaining judges score at most 136
235. 137
Scores Athene Nemotron Swaps
Archived 246.5 243 0
Completion A 250.5 239 18
Completion B 241.5 253 57
138
Both reproduce all 208 archived entries rounded 139
to two decimals in percent. Athene wins in A and 140
Nemotron in B, each by 11.5/512. These hypo- 141
thetical movements between extremes can cross 142
generators. They show what a report allows. We 143
have no evidence that retraining would produce 144
them. Three decimal places distinguish this partic- 145
ular pair already at K = 3, leaving open whether 146
that precision suffices in general (Appendix C). 147
2
More generally, with strict scores and fixed non-
148
trivial grade counts on at least two rows, even all
149
indexed balanced pairing totals pooled across rows
150
universally identify only F1, F2 among the FK.
151
They recover each row’s grades around a circle
152
while potentially hiding where the top lies (Ap-
153
pendix D). This is a different report from the five
154
PPE pairs or a table of selection accuracies.
155
3 What a short table determines
156
We now consider a reader who sees no individual
157
scores. The table gives the pool width T, the exact
158
fraction of passing slots F1 and, for each judge, a
159
set of reported accuracies at sizes s ∈ S. A printed
160
value ys imposes
161
|wsx − ys| ≤ es. (2)
162
For percentages rounded to two decimals, es =
163
1/20000 in accuracy units. Sampled estimates need
164
intervals covering their sampling error as well. Our
165
sharp results concern expectations on binary an-
166
swers with arbitrary scalar orders. We allow any
167
finite number of rows.
168
3.1 Can rival judges share the answers?
169
For a target K, minimize and maximize wKx sep-
170
arately for each judge j. Denote the endpoints by
171
Lj, Uj. If Lj exceeds every rival’s upper endpoint,
172
the proof is complete. The harder question arises
173
when the intervals overlap. Could the two judges
174
attain those extremes on the same answers?
175
Let M count passing slots on a uniformly drawn
176
row. A reader may also know the fractions hm =
177
Pr(M = m) from public grades. A row with three
178
passes can contribute at most three passes to any
179
five ranks, regardless of which judge orders it. This
180
gives the only extra constraints we need.
181
Theorem 1 (common answers). Fix a rational
182
distribution h on 0, . . . , T. For each judge, let x ∈
183
[0, 1]T be a rational profile of mean grades by rank,
184
and x↓ its decreasing rearrangement. All profiles
185
are realizable together on common binary answers
186
with proportions h if and only if each satisfies
187
r
∑︂
i=1
x↓
i ≤
T
∑︂
m=0
hm min(m, r) (1 ≤ r ≤ T),
(3)
188
with equality at T. Realization can require replicat-
189
ing the proportions. The sort finds the largest sum
190
over r ranks. We impose no monotonicity in score
191
order.
192
Proof. The row bound proves necessity, includ- 193
ing for averages over tied orders. For sufficiency 194
we use the Gale–Ryser binary matrix criterion of 195
Ryser (1957). Choose a common multiple N of all 196
denominators. Create Nhm rows with m passing 197
slots. 198
For one judge, send Nxi units from each rank i 199
to the rows, with capacity one per rank–row edge. 200
Each row requires its prescribed number of passes. 201
For any set of r ranks, a row with m passes can 202
absorb at most min(m, r) units. These are exactly 203
the cut conditions. Once the ranks on the source 204
side are fixed, putting a row on the cheaper side 205
costs the smaller of m and r. By (3) every cut 206
has sufficient capacity. An integral maximum flow 207
therefore fills every demand. 208
The flow specifies which ranks must pass on 209
each row. Assign that row’s passing slots to those 210
ranks and the remaining slots to the others. Repeat 211
for each judge using the same passing slots. Strict 212
scores suffice. □ 213
If only the pass rate is known. Set µ = TF1. 214
Among all distributions of M with mean µ, put all 215
mass on the adjacent integers bracketing µ. This 216
maximizes every right-hand side of (3) simultane- 217
ously. Indeed, min(m, r) is concave and linear 218
between adjacent integers. Its mean now equals 219
min(µ, r). Thus the only restrictions beyond the 220
printed columns are 221
0 ≤ xi ≤ 1,
∑︂
i
xi = µ. 222
Every judge can use this same distribution. The 223
argument also works if the first few fractions 224
h0, h1, . . . are given. Retain those masses and ap- 225
ply the construction to the unknown tail with its 226
remaining mean (Appendix A). 227
One additional number. Let C = Pr(M > 0), 228
the fraction of rows on which an oracle could select 229
a passing answer from all T slots. We call this 230
coverage. At a fixed pass rate, learning C changes 231
just one line of the reader’s problem. 232
Corollary 1 (coverage). Given µ and C, a col- 233
lection of rational profiles is jointly feasible exactly 234
when each satisfies 235
0 ≤ xi ≤ C,
∑︂
i
xi = µ. (4) 236
Here 0 ≤ C ≤ 1 and C ≤ µ ≤ TC are ratio- 237
nal. To see sufficiency for C > 0, leave mass 238
3
1 − C at zero and concentrate the remaining mass
239
around µ/C as above. Every right-hand side be-
240
comes min(rC, µ). The box and sum imply all
241
these bounds. For C = 0 all profiles vanish.
242
Learning coverage therefore replaces the ceiling
243
of one on each coordinate by C. For example, two
244
pools can each contain half passing slots. If every
245
row has half passes, a perfect judge is possible. If
246
half the rows have only passes and the others have
247
none, every judge scores exactly one half at every
248
size. Coverage alone distinguishes these settings.
249
3.2 Sharp guarantees for a given report
250
Intersect (2) with the relevant constraints above.
251
These are linear programs since each sorted sum
252
represents an inequality for every subset of that size.
253
Equivalently, optimize over fractional allocations
254
of passes by row type (Appendix A).
255
Corollary 2 (decision loss). For rational, com-
256
patible interval reports, the exact worst loss from
257
choosing j is
258
ρj = max{0, max
i̸=j
Ui − Lj}. (5)
259
Indeed, choose a rational minimizing profile for j,
260
a maximizing one for the strongest rival and any
261
feasible profile for each other judge. Theorem 1
262
realizes them jointly. The witnesses may differ
263
across proposed choices and target sizes. With
264
literal rounding the loss is a supremum, since some
265
rounding cells exclude an endpoint (Appendix L).
266
A positive guarantee remains valid at the origi-
267
nal row count. A possible loss may require a larger
268
panel. The fixed-answer construction in Section 2
269
makes the stronger claim of ambiguity on the origi-
270
nal rows under its particular disclosures.
271
3.3 Checking a certificate
272
The GPQA calculation combined two columns so
273
that the remaining error depended on just two ranks.
274
For a general upper or lower bound choose a sign
275
d ∈ {−1, 1} and coefficients as. Let v = dwK −
276
∑︁
s∈S asws. Then
277
dFK ≤
∑︂
s∈S
(asys + es|as|)
278
+
T
∑︂
m=0
hm
m
∑︂
i=1
v↓
i . (6)
279
The first term pays for rounding. The second puts
280
the m passing answers on the largest m residual
281
coefficients in each row. Use the adjacent-integer 282
distribution when only the mean is known. A reader 283
can check this inequality with arithmetic alone. 284
Finding the coefficients may require optimization. 285
To prove a reversal possible, supply feasible pro- 286
files instead. The anonymous supplement includes 287
both kinds of evidence. 288
4 How much do pass counts reveal? 289
4.1 One number can settle a comparison 290
Consider a process reward model (PRM) and Sky- 291
work 8B on M7, a MATH panel with 733 questions 292
and 32 responses per question from Qwen2.5-Math- 293
7B (Borobia et al., 2026b,a). We ask who wins at 294
28. The overall pass rate is 14903/23456. Here 295
are the percentages a reader sees. 296
Judge 2 4 8 16 32
PRM 69.52 73.07 74.95 76.16 77.08
Skywork 69.09 71.95 73.08 73.38 73.56
297
PRM leads in every column. Yet under the 298
table-only model of Section 3, the limiting val- 299
ues at 28 are as low as 74.911% for PRM and as 300
high as 76.132% for Skywork on common answers 301
(rounded). Skywork can win by over 1.22 pp. 302
Add one fact about the generator. On 123 ques- 303
tions no answer passes. Thus every rank mean is 304
at most the full-pool coverage C = 610/733. No 305
judge scores are needed to compute it. For either 306
judge, 307
F28 ≥ 21
32F32 + 7
16F16 − 3
32C, 308
F28 ≤ 7
8F32 + 1
8C. 309
For the first inequality, subtract the two weighted 310
columns from w28. The first two coefficients van- 311
ish. All others are nonpositive and sum to −3/32. 312
For the second, rank one wins with probability 313
28/32 and the remaining ranks contribute at most 314
C/8. 315
Use the lower bound for PRM and the upper 316
one for Skywork, allowing 0.005 pp rounding in 317
each printed cell. PRM scores at least 76.096%, 318
Skywork at most 74.772%. Three printed values 319
and one shared coverage statistic prove a lead of 320
at least 1.324 pp. Even knowing only that coverage 321
is at most 84% proves a lead above 1.15 pp. 322
The measured lead is 3.453 pp. The panel’s 323
paired prompt uncertainty allowance is 2.046 pp. 324
The measured lead clears it. The guarantee just 325
derived does not. We chose this example after 326
4
inspecting the results. Appendix A gives a direct
327
check.
328
4.2 A retrospective audit of 16 panels
329
We reconstruct tables from PPE, AceMath, Re-
330
wardBench 2 and an archive of verifier scores
331
(LMArena, 2024; NVIDIA, 2025; Allen Institute
332
for AI, 2025b; Borobia et al., 2026a). Each panel
333
fixes a set of judges and evaluated rows. Widths
334
range from 4 to 64, with 2 to 17 judges and 38
335
to 1,043 rows per panel (Appendix L). The pan-
336
els form a convenience sample and share model
337
families.
338
Print F1 exactly and the powers of two through
339
T, rounded to two decimals in percent. Withhold
340
everything else, including the row count. Unlike
341
Figure 1, this report includes the last column. We
342
count one decision per panel and omitted size. The
343
eleven panels of width 32 contribute 26 decisions
344
each, four of width 64 contribute 57 each and one
345
of width four contributes one.
346
How difficult is prediction? Linear interpola-
347
tion in K or log K between the nearest bracketing
348
columns selects the unique archived winner at all
349
515 omissions. Choosing the nearest printed size
350
in absolute distance misses just three (prefer the
351
smaller size, then break ties alphabetically). Only
352
seven omissions have disjoint sets of leaders at their
353
two neighbors.
354
Retaining the printed F2 leader misses 79 win-
355
ners, all on GaoKao (53) and IFEval (26). The
356
median losses among misses are 1.39 and 3.17 pp
357
respectively. F2 samples a uniform pair of slots.
358
A benchmark comparing passes only against fail-
359
ures weights questions differently. Indeed on PPE’s
360
original IFEval rows the benchmark leader wins at
361
32 while the F2 leader loses by 4.49 pp.
362
How often is the winner determined? The table
363
alone proves 251 of the 515 choices. In the other
364
264, a different judge can win without changing any
365
printed cell or the pass rate. At 183 of them every
366
deterministic choice can lose over one percentage
367
point. For example, at 25 on IFEval, InternLM2-
368
7B beats its 20B counterpart by 0.88 pp. Both
369
interpolators select 7B. Yet a compatible report
370
allows 7B near 61.06% and 20B near 68.20%. No
371
choice guarantees loss below 7.13 pp. These worst
372
cases apply to individual budgets.
373
How much does coverage alone buy? One pro-
374
portion shared across judges resolves 65 additional
375
Short With With all
table coverage counts
Strict winner proved 251 316 377
Winner can change 264 199 138
Risk above 1 pp 183 109 80
Proved among 58 38 58 58
Lead above band 2 8 15
Table 1: The same 515 omitted sizes under three dis-
closures. Risk above 1 pp means each fixed choice can
lose more than a point. The last two rows count signs
proved among the 58 measured leads above the paired
prompt band and leads guaranteed to exceed that band,
respectively.
winners on nine panels. It is pass@T on the 376
same fixed pools. Coverage estimated on differ- 377
ent draws cannot be substituted. Adding the full 378
histogram settles a further 61 winners. The counts 379
are unchanged if the single coverage percentage 380
is rounded to two decimals (Appendix A). We use 381
exact proportions for the full histogram. 382
Table 1 gives sharp counts at each threshold. 383
Where the winner can change, we give compatible 384
profiles on which the archived winner loses. For ev- 385
ery positive finding we supply coefficients proving 386
the bound. In an initial check, reusing coefficients 387
from the other reports certified just 297 winners 388
with coverage. Directly solving the problem with 389
(4) added 19. Failure to find a proof is insufficient 390
evidence of ambiguity. 391
These are retrospective results. We examined 392
multiple summaries, including partial histograms. 393
The full histogram adds 126 certificates across 12 394
panels. The 377 positive guarantees hold at the 395
original row counts. The 138 remaining ambigu- 396
ities and 80 large-loss cases are upper bounds on 397
the corresponding counts if the original number of 398
rows must also be preserved. 399
4.3 What is large relative to prompt 400
uncertainty? 401
Let g be the archived winner’s measured lead over 402
its closest rival at K. Let ℓ = Lj − maxi̸=j Ui be 403
the smallest lead the report guarantees that winner. 404
From 4,096 paired bootstrap draws we estimate a 405
95% half-width b simultaneous over judge pairs 406
and sizes within each panel, resampling prompt 407
clusters. The table alone cannot provide b. On the 408
event that all population gaps are within b of their 409
measured values, the population lead is at least ℓ−b. 410
The band is approximate and gives no protection 411
5
2 4 8 12 16 20 24 28 32 40 48 56 64
College
GaoKao
Minerva
Olympiad
GSM8K
MATH extra
MATH M1
MATH M7
Llama GSM
Llama MATH
PPE MATH
PPE MMLU-Pro
PPE GPQA
PPE IFEval
PPE MBPP+
RewardBench 2
Candidate count K →
White columns are printed sizes
or outside a panel’s range.
■Table (251) ■Coverage (+65) ■Histogram (+61) ■Still open (138) ● Measured lead > band (58)
Figure 2: Every omitted size on the 16 panels. Interpolation selects the archived winner in every colored cell. Blue
means the table establishes the winner. Gold adds those settled by coverage and green those requiring the full
histogram among these three reports. Gray permits a reversal under replication. Dots mark measured leads above
the paired band. All 20 gold dots lie on M1 and M7 at sizes 20–29.
against task or generator shift.
412
Table 1 distinguishes proving a winner from
413
proving a lead larger than that allowance. All 58
414
measured leads above b come from just three pan-
415
els. All 20 left open by the short table occur at ten
416
adjacent sizes on each of two MATH panels shar-
417
ing judges. Coverage settles all 20. None of the
418
20 guaranteed leads then exceeds b. Even with the
419
full histogram, only two do. Of the 126 additional
420
certificates, 106 concern measured leads inside the
421
band.
422
GPQA illustrates the scale. The census excludes
423
four rows with scoring errors. On its 508 com-
424
plete rows (301 prompt clusters), Athene leads
425
Nemotron at 32 by 0.886 pp against b = 8.891
426
pp. This band belongs to the complete rows, a
427
different sample from the 512-row construction.
428
What do the remaining 138 cases mean? Ev-
429
ery one has a measured lead inside the prompt
430
band. The ambiguity concerns the fixed evaluation.
431
We cannot conclude that the underlying judges are
432
equally good. In the reverse direction, 319 of the
433
377 proved winners also have measured leads in-
434
side the band. Full disclosure can eliminate report-
435
ing uncertainty while leaving prompt uncertainty
436
intact.
437
Would asking for missing results change a
438
choice? Start with interpolation. When the short
439
table fails to certify its choice, request the rounded
440
target column on those same rows. This makes 264
441
requests and changes zero choices. The smallest
442
printed winner gap is 0.06 pp. There is no selection
443
benefit to measure on fresh prompts when the same 444
judge is deployed either way. 445
5 Reading published tables 446
What could an independent reader add to an ex- 447
isting publication? We found two preprints with 448
usable finite-pool expectations in a targeted search. 449
We assume one unit of the last printed place as 450
the tolerance in each direction. This assumption is 451
explicit because display precision alone gives no 452
error guarantee. Neither paper reports the binary 453
histogram used above. We use the rank constraints 454
that their measurements support. 455
5.1 Which rubric wins at five? 456
Abdaljalil et al. (2026, Table 8) evaluate Lenient, 457
Moderate and Strict rubrics for the same judge on 458
20 prompts with 256 answers each. The outcome 459
is mean selected quality on a 0–100 scale. Their 460
Observed columns use random replays. At four 461
these favor Moderate over Strict, 29.60 to 28.08. 462
Their Predicted columns integrate over subsets and 463
score ties, giving Strict the lead, 29.16 to 29.04. 464
Only the latter columns constrain the expectations 465
in (1) to the assumed precision. 466
For each rubric, use all eight Predicted entries 467
with tolerance 0.01 quality points. The common 468
singleton mean is unknown. These graded out- 469
comes allow the box constraints on rank means. 470
We make no claim of sharpness from the binary 471
realization theorem here. 472
6
Six or more. Strict wins at every size from six
473
to 256. For example, at six, Strict scores at least
474
29.8149 and Moderate at most 29.7977. This re-
475
solves 245 of the 247 missing decisions.
476
Five. At the stated tolerance, the intervals alone
477
leave five open. If rounding to nearest were assured,
478
a tolerance of 0.005 would already settle it. The
479
published median frequency of the highest score
480
implies that on at least half the prompts, Moderate
481
ties at least 125 answers at the top. Together with
482
the five possible scores, this limits how much qual-
483
ity can change across ranks. It puts Strict ahead
484
of Moderate by at least 0.0258 quality points and
485
also rules out Lenient (Appendix J). The additional
486
disclosure brings the count to 246 of 247.
487
Three. Moderate wins at two, Strict at four. We
488
construct two panels with the published dimen-
489
sions, common grades, identical tie sizes and the
490
reported top-score frequency statistics. Both repro-
491
duce all 24 printed expectations. Moderate scores
492
28.578 at three in both. Strict can score 28.525 or
493
28.592. The difference is small, but the printed con-
494
straints genuinely permit either winner. A reader
495
interested in three should request that column.
496
5.2 Does a wording effect persist?
497
Wang et al. (2026, Table 7) report 15 comparisons
498
of selection accuracy under two prompt wordings
499
on the same 64 responses at K = 4, 16, 64. Mean
500
grades by rank can differ by at most one and their
501
differences sum to zero. With 0.01 pp tolerance
502
the report proves only 22 of 900 missing signs. For
503
Sky-Qwen3 on Algorithm, the reported loss at 16
504
is 4.22 pp. Losses at 15 and 17 must exceed 0.96
505
and 1.16 pp, respectively. At 32 the bounds span
506
both signs. The other 878 signs remain unresolved.
507
An interval spanning zero need not imply that a
508
reversal is feasible under the full protocol.
509
6 What should a benchmark release?
510
When the target is known, print it. For reuse
511
across budgets, release the full curve or each
512
judge’s mean grade by rank, the tie policy and
513
paired uncertainty. Ranking the pool once suffices.
514
Equation 1 maps the rank means to the curve and,
515
after reversing columns, has a triangular weight
516
matrix with nonzero diagonal. Each representation
517
determines the other. Rounding each rank mean to
518
within ϵ costs at most ϵ at every size because the
519
weights are probabilities.
520
When only a few columns are available. If the 521
grades are public, readers can compute coverage 522
for themselves. Otherwise report the pass counts on 523
the same rows. If space is limited even a bound on 524
coverage can help, as in Section 4.1. The location 525
of the printed columns also matters. A grid that 526
minimizes worst-case reconstruction error need not 527
establish the most leads above a prompt band. 528
For four reasoning panels we can compare three 529
five-column layouts at 80 sizes omitted by all three. 530
Powers of two, even spacing and the minimax grid 531
certify 54, 70 and 75 strict winners, respectively. 532
Requiring ℓ > b changes the counts to 2, 34 and 533
15. The comparison is retrospective. We have 534
no basis for recommending one layout universally 535
(Appendix M). 536
Checking a new binary table. The supplement 537
includes a reader for this setting. Give it the printed 538
intervals, exact pass rate, target sizes and optionally 539
the coverage. For C > 0 it divides all intervals and 540
rank means by C, solves the original problem with 541
ceiling one and rescales the endpoints. It returns the 542
smallest lead for each judge, together with profiles 543
attaining the endpoints and coefficients a second 544
reader can verify without an optimizer. 545
For example, using all five columns for both 546
judges in Section 4.1 raises the guaranteed lead at 547
28 from the hand calculation’s 1.324 pp to 1.659 pp, 548
rounded down. Even this sharp lower bound falls 549
short of the 2.046 pp prompt band. No stronger 550
argument from the same report can close that gap 551
under the stated assumptions. 552
Can we assume a better ordering? Only 16 of 553
120 measured profiles have nonincreasing mean 554
grade in score order. Even for those 16, disclos- 555
ing monotonicity, the histogram and exact F1, F2 556
leaves a median full-budget half-range of 9.25 pp. 557
As a sensitivity check, give each judge’s total up- 558
ward variation in mean grade as an upper bound, in 559
addition to the short table. This certifies 461 win- 560
ners. Computing these limits requires the original 561
profiles. A common cap of 0.10 holds for only 43 562
of 120 (Appendix K). 563
When a certificate fails. On a prespecified 564
WMT22 translation test (Freitag et al., 2022), re- 565
designed columns lower the worst loss bound from 566
64.36 to 11.02 pp. Yet both layouts certify only the 567
nine printed decisions out of 39. Neither certifies a 568
single omitted decision within 0.1 pp. The transfer 569
failed. Under a separate report giving only F1, F2, 570
7
all full-pool intervals are [0, 1]. Our prespecified
571
minimax rule then breaks ties alphabetically and
572
loses 7.79 pp on Chinese to English. Keeping the
573
leader at two loses nothing. Under such a report we
574
recommend requesting the target column or with-
575
holding the claim.
576
7 Related work
577
From agreement to selection. Pairwise tests can
578
predict reranking performance (Zhou et al., 2025;
579
Malik et al., 2026), with documented limitations
580
(Wen et al., 2025). Dorner et al. (2026) link se-
581
lection on fresh draws to a full ROC curve and
582
exhibit opposite limits compatible with close early
583
observations. Viola (2026) bounds regret at fixed
584
evaluator agreement. Wang et al. (2026) connect
585
F2 to AUC and explain the difficulty at larger sizes.
586
We ask which winners are logically determined at a
587
specified finite size by a particular rounded report,
588
even when simple predictions work.
589
What is unknown? For generator pass@K,
590
counts of successful rollouts constrain a latent dis-
591
tribution of success probabilities (Dewasurendra,
592
2026; Singh and Singh, 2026). Here the histogram
593
itself can be observed. The missing information
594
is how each judge orders the available answers.
595
We use the established finite-pool formula (1), bi-
596
nary matrix realization (Ryser, 1957), majorization
597
(Marshall et al., 2011) and optimal recovery (Ette-
598
had and Foucart, 2021). Their combination makes
599
it possible to certify a comparison or exhibit com-
600
peting outcomes on shared answers.
601
8 Conclusion
602
Interpolation predicted every archived winner. The
603
short tables established 251 winners. One statistic
604
shared by every judge, full-pool coverage, estab-
605
lished 65 more, including every remaining case
606
whose measured lead exceeded the paired prompt
607
band. A small disclosure can settle the order of
608
judges on a benchmark while leaving the question
609
of performance on new prompts open.
610
Limitations
611
We assume fixed scalar scores, common answer
612
slots, uniform subsets without replacement and
613
consistent tie resolution. Fresh generation, joint
614
scoring and majority voting are different tasks. The
615
sharp table-only results permit arbitrary orderings
616
and potentially many more rows than the original.
617
They describe logical possibilities. Their frequency 618
under realistic training is unknown. We require 619
exact mean pass rates and use exact proportions 620
for the full histogram. Rounded histograms would 621
require additional error allowances. 622
The 16 panels share models, prompts and 623
graders. The retrospective counts estimate no popu- 624
lation prevalence. Grading errors, scoring failures, 625
truncation, duplicates and training overlap may af- 626
fect small margins. Prompt bootstrap bands are 627
approximate, particularly on small samples, and 628
are simultaneous only within each panel. Our two 629
published audits are conditional on the stated proto- 630
cols and tolerances. We have no evidence that those 631
authors made a mistaken choice. Existing scores 632
may make releasing the entire curve inexpensive. 633
We demonstrate no improvement in deployed deci- 634
sions. 635
References 636
Samir Abdaljalil, Erchin Serpedin, and Hasan Kur- 637
ban. 2026. Best-of-N selection with discrete 638
judges: Exact analysis and rubric design. Preprint, 639
arXiv:2612.10757. Preprint, version 1. Appendix J.6, 640
Tables 7 and 8. 641
Allen Institute for AI. 2025a. reward-bench-2-results. 642
Hugging Face dataset, revision b19c703. 643
Allen Institute for AI. 2025b. RewardBench 2 Evalua- 644
tion Dataset. Hugging Face dataset, revision 7ff0885. 645
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten 646
Bosma, Henryk Michalewski, David Dohan, Ellen 647
Jiang, Carrie Cai, Michael Terry, Quoc Le, and 648
Charles Sutton. 2021. Program Synthesis with Large 649
Language Models. arXiv:2108.07732. 650
Hector Borobia, Elies Seguí-Mas, and Guillermina 651
Tormo-Carbó. 2026a. Quantized reward-model veri- 652
fiers in Best-of-N: candidate pools and verifier scores. 653
Hugging Face dataset, revision eaa2378. 654
Hector Borobia, Elies Seguí-Mas, and Guillermina 655
Tormo-Carbó. 2026b. Quantized reward-model ver- 656
ifiers in Best-of-N mathematical answer selection: 657
accuracy, memory and value retention. Manuscript 658
submitted to Neurocomputing. 659
Hector Borobia, Elies Seguí-Mas, and Guillermina 660
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code, 661
analysis plans and analysis scripts. GitHub reposi- 662
tory, tag v1.0-submission. 663
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, 664
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias 665
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro 666
Nakano, Christopher Hesse, and John Schulman. 667
2021. Training Verifiers to Solve Math Word Prob- 668
lems. arXiv:2110.14168. 669
8
Pahan Dewasurendra. 2026. Extrapolation Is an As-
670
sumption: Sharp Limits for Pass@k Forecasting.
671
Preprint, July 24.
672
Florian E. Dorner, Yatong Chen, André F. Cruz, and
673
Fanny Yang. 2026. ROC-n-reroll: How verifier im-
674
perfection affects test-time scaling. In International
675
Conference on Learning Representations.
676
Mahmood Ettehad and Simon Foucart. 2021. Instances
677
of Computational Optimal Recovery: Dealing with
678
Observation Errors. SIAM/ASA Journal on Uncer-
679
tainty Quantification, 9(4):1438–1456.
680
Markus Freitag, Ricardo Rei, Nitika Mathur, Chi-kiu Lo,
681
Craig Stewart, Eleftherios Avramidis, Tom Kocmi,
682
George Foster, Alon Lavie, and André F. T. Martins.
683
2022. Results of WMT22 metrics shared task: Stop
684
using BLEU – neural metrics are better and more
685
robust. In Proceedings of the Seventh Conference
686
on Machine Translation (WMT), pages 46–68, Abu
687
Dhabi, United Arab Emirates (Hybrid). Association
688
for Computational Linguistics.
689
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang,
690
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua
691
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How
692
to Evaluate Reward Models for RLHF. In Interna-
693
tional Conference on Learning Representations.
694
Ira Gessel and Gérard Viennot. 1985. Binomial deter-
695
minants, paths, and hook length formulae. Advances
696
in Mathematics, 58(3):300–321.
697
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and
698
Maolin Wang. 2026. Whether or Where? Tail Cal-
699
ibration Signals Finite-Budget Reward Hacking in
700
Best-of-N Selection. arXiv:2610.34375.
701
Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu,
702
Zhen Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie
703
Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan
704
Liu, and Maosong Sun. 2024. OlympiadBench: A
705
Challenging Benchmark for Promoting AGI with
706
Olympiad-Level Bilingual Multimodal Scientific
707
Problems. In Proceedings of the 62nd Annual Meet-
708
ing of the Association for Computational Linguistics
709
(Volume 1: Long Papers), pages 3828–3850.
710
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul
711
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja-
712
cob Steinhardt. 2021. Measuring Mathematical Prob-
713
lem Solving With the MATH Dataset. In Proceedings
714
of the Neural Information Processing Systems Track
715
on Datasets and Benchmarks, volume 1.
716
Arian Hosseini, Xingdi Yuan, Nikolay Malkin, Aaron
717
Courville, Alessandro Sordoni, and Rishabh Agar-
718
wal. 2024. V-STaR: Training verifiers for self-
719
taught reasoners. In First Conference on Language
720
Modeling. Also available as arXiv:2402.06457,
721
doi:10.48550/arXiv.2402.06457.
722
Kevin Jamieson and Ameet Talwalkar. 2016. Non- 723
stochastic Best Arm Identification and Hyperparame- 724
ter Optimization. In Proceedings of the 19th Interna- 725
tional Conference on Artificial Intelligence and Statis- 726
tics, volume 51 of Proceedings of Machine Learning 727
Research, pages 240–248. 728
Zohar Karnin, Tomer Koren, and Oren Somekh. 2013. 729
Almost Optimal Exploration in Multi-Armed Bandits. 730
In Proceedings of the 30th International Conference 731
on Machine Learning, volume 28 of Proceedings of 732
Machine Learning Research, pages 1238–1246. 733
Aitor Lewkowycz, Anders Andreassen, David Dohan, 734
Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, 735
Ambrose Slone, Cem Anil, Imanol Schlag, Theo 736
Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy 737
Gur-Ari, and Vedant Misra. 2022. Solving Quantita- 738
tive Reasoning Problems with Language Models. In 739
Advances in Neural Information Processing Systems, 740
volume 35. 741
Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai 742
Fan. 2024. MARIO: MAth Reasoning with code 743
Interpreter Output – A Reproducible Pipeline. In 744
Findings of the Association for Computational Lin- 745
guistics: ACL 2024, pages 905–924. 746
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji- 747
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang 748
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork- 749
Reward-V2: Scaling Preference Data Curation via 750
Human-AI Synergy. In International Conference on 751
Learning Representations. 752
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and 753
Lingming Zhang. 2023. Is Your Code Generated 754
by ChatGPT Really Correct? Rigorous Evaluation 755
of Large Language Models for Code Generation. In 756
Advances in Neural Information Processing Systems, 757
volume 36. 758
LMArena. 2024. ppe-result-data. Hugging Face dataset, 759
revision e12638f. 760
LMArena. 2026. PPE: Scoring implementation. 761
GitHub repository, revision d10a92f. 762
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob 763
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and 764
Nathan Lambert. 2026. RewardBench 2: Advancing 765
Reward Model Evaluation. In International Confer- 766
ence on Learning Representations. 767
Albert W. Marshall, Ingram Olkin, and Barry C. Arnold. 768
2011. Inequalities: Theory of Majorization and Its 769
Applications, second edition. Springer. 770
Duy M. H. Nguyen, Archiki Prasad, Elias Stengel-Eskin, 771
and Mohit Bansal. 2025. LASeR: Learning to adap- 772
tively select reward models with multi-arm bandits. 773
In Advances in Neural Information Processing Sys- 774
tems, volume 38. 775
NVIDIA. 2025. AceMath-RewardBench. Hugging 776
Face dataset, revision 4dcc58e. 777
9
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack-
778
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju-
779
lian Michael, and Samuel R. Bowman. 2024. GPQA:
780
A Graduate-Level Google-Proof Q&A Benchmark.
781
In First Conference on Language Modeling.
782
Herbert John Ryser. 1957. Combinatorial properties
783
of matrices of zeros and ones. Canadian Journal of
784
Mathematics, 9:371–377.
785
Pranav Singh and Prashant Singh. 2026. What
786
Fixed-Rollout pass@k Evaluations Can Identify.
787
arXiv:2609.09245.
788
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.2-
789
1B. Hugging Face model card, revision b755d39.
790
Skywork AI. 2025b. Skywork-Reward-V2-Qwen3-
791
1.7B. Hugging Face model card, revision e51ea3e.
792
Yuhe Sui and Yingzhi Tang. 2026. Certify the Decision,
793
Not Every Score: Exact Top-k Selection from Few
794
Evaluations. arXiv:2610.14996.
795
Michele Viola. 2026. Ninety-Six Percent Correct: What
796
an Evaluator’s Agreement with Reality Guarantees
797
About Decision Regret. arXiv:2611.41627.
798
Xiaoyang Wang, Tianrui Wang, and Christo-
799
pher C. Yang. 2026. The Harm Audits Can’t
800
See: How Reward-Model Bias Reaches Users.
801
arXiv:2612.02240.
802
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni,
803
Abhranil Chandra, Shiguang Guo, Weiming Ren,
804
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max
805
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang
806
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More
807
Robust and Challenging Multi-Task Language Un-
808
derstanding Benchmark. In Advances in Neural In-
809
formation Processing Systems, volume 37.
810
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu,
811
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and
812
Le Sun. 2025. Rethinking Reward Model Evaluation:
813
Are We Barking up the Wrong Tree? In International
814
Conference on Learning Representations.
815
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng
816
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong,
817
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui,
818
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com-
819
prehensively Benchmarking Reward Models in LLM
820
Alignment. In International Conference on Learning
821
Representations.
822
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha
823
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and
824
Le Hou. 2023. Instruction-Following Evaluation for
825
Large Language Models. arXiv:2311.07911.
826
A Proofs with partial pass information 827
A small linear program. Let zmi be the mass 828
of rows with m passes on which rank i passes, 829
resolving ties uniformly. For each judge use 830
0 ≤ zmi ≤ hm,
∑︂
i
zmi = mhm, xi =
∑︂
m
zmi. 831
With the reported columns, this gives at most 832
T(T + 1) allocation variables per judge. Each 833
set of r ranks satisfies (3) by the constraints on 834
z. Conversely, the flow in Theorem 1 gives the re- 835
quired variables by counting the assigned passes at 836
each rank, divided by the number of rows. Rational 837
optima suffice for our rational inputs. The dual up- 838
per bound (6) can be minimized over a to recover 839
the endpoint by linear programming duality. For 840
fixed multipliers on reported columns the remain- 841
ing maximization separates over m. Its optimum 842
fills the m largest residual coordinates. Combining 843
the positive and negative multipliers for a column 844
leaves the absolute error charge in (6). 845
Partial information. Suppose h0, . . . , hr−1 and 846
µ = TF1 are given. The undisclosed tail has mass 847
A = 1 −
∑︁
m<r hm. When A > 0 its mean is 848
q =
(︄
µ −
∑︂
m<r
mhm
)︄
/A. 849
Keep the reported bins. Split A between ⌊q⌋ and 850
⌈q⌉ to preserve the mean, using a single atom if 851
q is an integer. For each rank subset size s, the 852
average of min(M, s) on this tail equals min(q, s), 853
its largest possible value by concavity. This single 854
histogram thus contains all possible profiles in the 855
sense of (3), and is itself allowed. If A = 0 the 856
histogram is known. The same construction for 857
r = 0 proves the box case in Section 3. 858
What can be verified exactly? At each omitted 859
size we check both upper and lower bounds. To 860
establish a lead, combine rational coefficients with 861
the indicated disclosure. To refute it, provide pro- 862
files satisfying the capacity inequalities, exact pass 863
rate and every printed cell under nearest rounding 864
with ties to even. The flow proof allows clearing 865
denominators together across judges. At a fixed 866
finite row count the required degrees need not be in- 867
tegers. We do not count the remaining ambiguities 868
as proved attainable at that count. 869
The supplied checks classify both sides of the 870
thresholds zero, one percentage point of worst loss, 871
10
and the archived b. We do this separately for no
872
coverage information, exact coverage and the full
873
histogram. The checks require opposing witnesses
874
at each threshold, without exact attainment of lim-
875
iting endpoints.
876
Rounding coverage. For C printed as a percent-
877
age to two decimals, let C+ be the upper endpoint
878
of its rounding interval, capped at one. All com-
879
patible profiles satisfy xi ≤ C+. To maximize
880
the residual with sum µ, fill entries in decreasing
881
order of their coefficients up to C+, putting the re-
882
maining mass in the next entry. This gives an outer
883
bound even if C+ itself is infeasible. It proves all
884
316 positive signs, all eight leads above b and 406
885
choices within one pp. Counterexamples for the
886
exact C remain valid with this less informative re-
887
port. Thus none of the three counts changes under
888
rounding. The overall slot pass rate remains exact.
889
Why distinguish failed searches from ambigu-
890
ity? We initially reused only coefficients from
891
the table-only and full-histogram problems at inter-
892
mediate disclosures. The resulting sufficient counts
893
were
894
Extra bins Strict Of 58 ℓ > b
0 297 53 7
0, 1 310 55 8
0, 1, 2 316 57 8
0, 1, 2, 3 324 58 8
895
Here 0 means revealing h0 = 1 − C. The mid-
896
dle column counts successes among the measured
897
leads above the band. Only M1 at 24 separated the
898
last two rows. These counts describe one certificate
899
search and are lower bounds on what each disclo-
900
sure establishes. In particular, one could incorrectly
901
infer that all four bins were needed. Solving the
902
coverage problem directly, we find 19 more strict
903
certificates than in the first row, including all five
904
missing cases above the band. A reader can discard
905
additional information. Consequently at least 316,
906
316, 316 and 324 strict winners, respectively, fol-
907
low in these settings and all four resolve the same
908
58 signs. We examined these summaries, both
909
endpoints and bounds on truncated pass counts ret-
910
rospectively.
911
Checking M7. For the lower bound in Sec-
912
tion 4.1, the coefficient ratio w28,i/w16,i is non-
913
increasing over the support of w16 and equals 7/16
914
at rank two. This follows by canceling consecutive
915
binomials. At rank one, w28,1 − (7/16)w16,1 =
916
21/32. In percentage units the verified lower and
917
upper bounds are 918
21
32(77.075) + 7
16(76.155) − 3
32
61000
733 , 919
7
8(73.565) + 1
8
61000
733 . 920
The difference is 1242801/938240 pp. For the 921
looser bound replace 61000/733 by 84. The two es- 922
timates are independent of the number of replicated 923
rows. Run coverage.py to check these expres- 924
sions, all rank coefficients, the archived means and 925
the table-only counterexample endpoints. 926
An alternative sharpness proof for the table 927
alone. For each judge, write Si =
∑︁
a≤i xa and 928
S0 = 0. Take one uniform u ∈ [0, 1) shared across 929
judges and put yi = ⌊Si + u⌋ − ⌊Si−1 + u⌋. This 930
binary list has means xi. The total is ⌊µ + u⌋ for 931
every judge. Give each judge the same passing 932
slots to order as specified. Rational breakpoints 933
permit equally weighted rows. This construction 934
also suffices for any finite collection of alternative 935
orderings under that report. 936
B A third column on GPQA 937
Here are the three columns used by the conditional 938
check in the supplement. 939
Judge 29 30 31
Athene 48.32 48.27 48.21
Nemotron 47.24 47.32 47.39
940
Include the column at 29. We can cancel rank two, 941
F29 − 3F30 + 3F31 = F32 +
x4 − x3
4960
. 942
The estimates become 48.14 and 47.45, with all 943
others at most 45.92. The gap stays the same but 944
the error falls to 100/4960 + 7 · 0.005 pp. The 945
guaranteed lead rises to 0.579 pp. Both calculations 946
use the same answers for which the first sixteen 947
columns left the choice open. 948
How many late columns? For 1 ≤ m < T the 949
following finite difference gives an estimate, 950
Hm =
m
∑︂
s=1
(−1)s+1
(︃
m
s
)︃
FT−s. 951
The exact error is 952
FT − Hm = (−1)m xm+1 − xm
(︁T
m
)︁ . 953
Indeed, when excluding s answers, rank i + 1 or 954
worse wins precisely if all first i ranks are excluded. 955
11
This has probability
(︁s
i
)︁
/
(︁T
i
)︁
. Thus
956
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
)︁.
957
Taking the mth forward difference at zero leaves
958
only the i = m term. With reporting error at most e,
959
add (2m − 1)e to the absolute error bound. At T =
960
32 and e = 0.005 pp, two, three and four columns
961
cost at most 0.217, 0.056, 0.078 pp respectively,
962
rounding up. Using a fourth column in this formula
963
amplifies rounding. A reader can always ignore it.
964
C Reproducing the GPQA completions
965
Original test. We pin the PPE result archive and
966
board (LMArena, 2024, 2026). Align question and
967
generator keys, verify identical grade vectors and
968
displayed pairs across models and check agreement
969
of all files with answer text. Exclude the verbosity
970
control. As in the source scorer replace each error
971
by the minimum valid value in its model file. This
972
affects four cells. For every allowable assignment
973
count passing wins using the right-hand tie rule.
974
The original assignments reproduce the board.
975
Score exchanges. Freeze the 4,330 distinct
976
slots used by original comparisons, all repeated
977
whitespace-normalized prompt and answer pairs
978
and all rows with any score error, 4,445 slots in the
979
union. For each model enumerate pairs of eligible
980
unique extrema. Require equal pass counts and
981
equal grades of the exchanged slots. A swap must
982
place the high score strictly above the other row’s
983
maximum and the low one below the first row’s
984
minimum. It must change one row’s expected top
985
grade by a full unit and the other’s by zero. We
986
verify both possible display sides on every edge.
987
All tie blocks and unedited scores remain fixed.
988
The sixteen-column test. Use the same eligible
989
exchanges, with both signs allowed. A mixed-
990
integer program selects disjoint row pairs for a
991
target change while keeping every rounded mean
992
fixed. The candidate exchanges induce linear
993
changes in the mean grade at each rank. We store
994
only ordinals of those effects among sorted groups
995
of eligible swaps, with a second index inside a
996
group. Verification uses no optimization. Recon-
997
struct each exchange, check disjointness, check the
998
pair invariants separately by sign and recompute
999
(1) exactly on every resulting column. Round each
1000
percentage to nearest with ties to even. The differ-
1001
ences in Figure 1 are computed before rounding.
1002
Completion A uses ten and eight exchanges, B uses 1003
21 and 36. The proof requires feasibility alone. No 1004
minimality or probability claim is attached to these 1005
particular counts. 1006
The unrounded leads at three are 1.701227 and 1007
1.703964 pp to six decimals. If each model agreed 1008
to three decimal places across assignments, their 1009
leads could differ by at most 0.002 pp. Distin- 1010
guishing these two constructions does not prove 1011
identification at higher precision. 1012
D What can exhaustive pairing identify? 1013
What is being ranked? A judge assigns each 1014
answer a score. Pair accuracy is the fraction of 1015
comparisons on which the judge prefers the passing 1016
answer to the failing one. Best-of-K accuracy, FK, 1017
is the probability that the judge’s highest-scoring 1018
answer passes when given K uniformly sampled 1019
slots without replacement. We average uniformly 1020
over tied maxima and then over rows. These are 1021
two leaderboards of judges. Each judge ranks an- 1022
swers within a row. 1023
D.1 A four-answer example 1024
Suppose the report gives the number of wins from 1025
each matching, with no details of who beat whom. 1026
Let a, b pass and c, d fail. Consider two possible 1027
orders for a judge, best first. The entries give the 1028
passing answers’ wins against each failure. 1029
a c d b c d d b a c c d
a 1 1 a 1 0
b 0 0 b 1 0
1030
Either perfect matching takes a diagonal or an an- 1031
tidiagonal. Each sums to one in both matrices. 1032
The winner among four changes from a to d. The 1033
second order rotates the first two slots to the end, 1034
costing one win for moving a and gaining one for 1035
moving c. Seeing individual comparisons would 1036
distinguish the orders. 1037
D.2 Which summaries survive pooling? 1038
The report. Fix at least two rows, each with P 1039
passes, N failures, T = P + N and P, N > 0. 1040
Assume strict scores. Each row contributes L pairs, 1041
using every pass L/P times and every failure L/N 1042
times for a common multiple L. Allow all assign- 1043
ments of these copies, independently across rows. 1044
A reader knows slot identities, grades, and one 1045
pooled total for each such test. The reader sees 1046
neither individual wins nor row subtotals. 1047
12
Theorem 2 (identification). Write y for a row’s
1048
binary grades in score order, C(y) for its number
1049
of passing wins on the complete P by N grid, and
1050
[y] for the grades on a circle, forgetting the starting
1051
point. The average of a function f(y) is determined
1052
for every report if and only if
1053
f(y) = aC(y) + b([y])
1054
for a constant a and an arbitrary function b. This
1055
holds even if we also disclose the multiset of all
1056
passing scores and that of all failing scores pooled
1057
across rows. For weighted sums of grades, exactly
1058
the weights affine in rank work. Among the FK,
1059
this leaves only F1 and F2.
1060
Why a circle? Draw the failures around a circle
1061
in score order and insert each pass in its gap. A
1062
swap of two opponents on one row changes the
1063
pooled total by a difference of four comparisons.
1064
Such differences reveal the distance between any
1065
two passes in units of intervening failures, mod-
1066
ulo N. This recovers all the gaps up to rotation.
1067
Averaging the reports also gives the sum of C.
1068
What remains hidden is where to cut each circle
1069
to read the scores from highest to lowest. Move a
1070
leading pass to the bottom. Every test loses L/P
1071
wins. Undo such a move on a different row and the
1072
reports stay fixed. The two moves can exchange
1073
the highest and lowest numbers between passes,
1074
preserving both score multisets. The two rows can
1075
have arbitrary grade orders, so any identifiable f
1076
must change by a constant under the first move,
1077
regardless of the other slots. The same holds for
1078
failures. Subtracting a multiple of C removes both
1079
changes, leaving only a function of the circle. Ap-
1080
pendix D.5 proves both directions and the claim
1081
about weights.
1082
What transfers. For varying grade counts, group
1083
totals by count. The theorem applies within mixed
1084
groups of at least two rows. Each row contributes
1085
(
(︁P
2
)︁
+ C)/
(︁T
2
)︁
to F2. This remains true with half
1086
credit for ties. The circular argument requires strict
1087
ranks (Appendix F). Averaging within-row AUC,
1088
C/(PN), equally over mixed rows weights them
1089
differently from F2. The reported PPE pairs use
1090
yet another weighting.
1091
D.3 Can we fix this by reporting each row?
1092
A lab might keep every matching total separately
1093
for each question, so errors cannot cancel across
1094
questions. This can still hide almost the entire
1095
result.
1096
Proposition (which questions are solved). Take 1097
n equally weighted questions with m passes and 1098
m failures each. Assume strict scores. Fix any 1099
integer 0 < a < m. There is one report giving a 1100
wins on every perfect matching of every question, 1101
plus both pooled score multisets, compatible with 1102
every nonempty subset of questions being solved 1103
at K = 2m. This is sharp. The largest score must 1104
win somewhere, and its grade is disclosed. 1105
Here is the mechanism. Write the grades from 1106
highest score down as two blocks, 1107
C = 1a
0a
, D = 0m−a
1m−a
. 1108
In CD the first a passes beat every failure. In 1109
DC every pass beats the last a failures. Either 1110
way every matching gives a wins. Only CD has a 1111
passing answer on top. Cycling the scores of the C 1112
blocks between questions switches the top grades 1113
while preserving both multisets (Appendix D.4). 1114
For example, take 16 questions and 32 slots. 1115
Judge A scores 15/16 and B scores 14/16 on ev- 1116
ery matching of every row. Yet either judge can 1117
solve 16 questions while the other solves one. In 1118
this synthetic example these fixed reports allow ei- 1119
ther judge to lead at every budget from three to 32. 1120
The individual pair outcomes would distinguish the 1121
rankings. 1122
D.4 Every nonempty set of solved questions 1123
Use a separate copy Ci, Di of the blocks from Ap- 1124
pendix D on each row. Give the slots distinct inte- 1125
ger scores decreasing across the entire sequence 1126
C1D1C2D2 · · · CnDn. 1127
Initially every row solves. To leave s solved, let 1128
r = n−s+1. For each i < r give row i the scores 1129
from Ci+1 in place of Ci, preserving grade and 1130
position within the block. Give row r the scores of 1131
C1. Leave every other block in place. For i < r, 1132
Di now outranks Ci+1, so exactly those r − 1 rows 1133
fail. Reindexing the rows of scores onto fixed slots 1134
of the same grades realizes any subset of size s. All 1135
matching totals remain a in each row. 1136
Conversely, even if the largest score occurs in 1137
multiple rows, one of its disclosed grades must oc- 1138
cur on top somewhere by strict within-row scoring. 1139
Thus at most 2n − 1 sets are possible. The largest 1140
possible range of full-pool accuracy given the two 1141
multisets is 1−1/n. Our report attains both bounds. 1142
With the same construction for each judge, their 1143
choices of solved sets are independent on the same 1144
answers. 1145
13
The two judges. For a row CD with T = 2m,
1146
let
1147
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
1148
Success requires sampling a leading pass or only
1149
trailing passes. Complementation gives 1 −
1150
Um−a(K) on DC. Average the two formulas with
1151
weights s/n, 1 − s/n. Setting n = m = 16 and
1152
a = 15, 14 respectively gives the following differ-
1153
ences in pp.
1154
Solved by A, B K = 2 3 8 32
16, 1 +3.23 +11.21 +41.40 +93.75
1, 16 +3.23 −1.79 −23.09 −93.75
1155
The supplemental patterns.py verifies all 32
1156
budgets directly by counting subsets, and verifies
1157
constancy across all matchings via identical rows
1158
or identical columns of each binary comparison
1159
matrix. This construction preserves only the stated
1160
reports. It does not preserve scores on specified
1161
pairs as in GPQA.
1162
D.5 Proof of Theorem 2
1163
Recovering a circular grade order. Keep the
1164
number of rows and their labeled slots fixed. Each
1165
pass beats a suffix of the failures in strict score
1166
order. Consequently the number of failures preced-
1167
ing each pass determines the linear grade sequence,
1168
even though the order of the passes among them-
1169
selves may be unknown. Modulo N these counts
1170
instead specify gaps between cyclically consecu-
1171
tive failures, up to a common choice of origin.
1172
Averaging over uniformly paired copies reveals
1173
the sum of C across rows up to the known factor
1174
L/(PN). We first show how to read the circle on
1175
a single row.
1176
Let Aij be the win of pass i against failure j,
1177
and let qi be the sum across that pass’s grid row.
1178
Compare two tests that exchange the opponents of
1179
passes i, h between failures j, ℓ. They agree every-
1180
where else. Such tests exist because after reserving
1181
the two edges one can freely pair all remaining
1182
copies. Summing the observed differences over ℓ
1183
gives
1184
∑︂
ℓ
(Aij − Aiℓ − Ahj + Ahℓ)
1185
= N(Aij − Ahj) − (qi − qh).
1186
Reduction modulo N eliminates the unknown first
1187
term. Now N − qi counts failures above i. Place
1188
the N failures around a circle. Set a reference pass
1189
in an arbitrary gap. The recovered differences say 1190
how many failure positions away to put every other 1191
pass. Only the grades matter, so the order of passes 1192
within a gap is immaterial. For example, with three 1193
failures the counts zero and three both place a pass 1194
between the last and first failures. The report re- 1195
covers this gap but does not reveal on which side 1196
of the cut the pass lies. If either grade occurs once 1197
there is only one circle. This proves sufficiency. 1198
Why the increment is constant. Write R for a 1199
left rotation by one. Select any grade words u, v 1200
with the given counts and with first slot passing. 1201
Assign distinct scores to the labeled slots of two 1202
rows to realize (u, Rv). Compare this with (Ru, v), 1203
moving the first slot of row one to the end and the 1204
last slot of row two to the front. All other rows 1205
agree. For the additional score disclosure choose 1206
the first moved score above all others and the sec- 1207
ond below all others. Exchange those two numbers. 1208
Both belong to passes, so the two pooled multi- 1209
sets agree. Every indexed test loses L/P wins 1210
on row one and gains exactly L/P on row two, 1211
since only comparisons involving the moved slots 1212
change. The two reports are identical. Identifica- 1213
tion of the mean of f implies 1214
f(Ru) − f(u) = f(Rv) − f(v). 1215
This common increment is d1. The same construc- 1216
tion with both leading slots failing yields d0, ex- 1217
changing the roles of the two grades. A full rotation 1218
gives Pd1 +Nd0 = 0. The corresponding changes 1219
in C are −N and P, so f − (d0/P)C is constant 1220
around each circle. 1221
Linear weights. Rotate a leading slot of a grade 1222
that occurs at least twice. The remaining slots 1223
contain both grades. Swapping a pass and a fail- 1224
ure anywhere in this tail must leave the rotation 1225
increment unchanged. Their coefficients in that 1226
increment are successive differences of the original 1227
weights. Hence all such differences are equal. The 1228
converse follows from C =
∑︁
i(T − i)yi −
(︁P
2
)︁
. 1229
The two-slot case is immediate. In (1) only the first 1230
two weight vectors are affine. □ 1231
E Translation controls 1232
Use the WMT22 MQM segment scores (Freitag 1233
et al., 2022). A translation passes exactly when its 1234
segment MQM score is zero. Eligibility requires all 1235
metrics and grades for every retained machine out- 1236
put. Exclude references and the English–German 1237
14
outlier excluded by the archive. Keep duplicate
1238
slots and constant-grade segments. All six metrics
1239
score translations without a reference. The ros-
1240
ter is COMETKiwi, COMET-QE, MATESE-QE,
1241
MS-COMET-QE-22, REUSE and UniTE-src.
1242
Group documents and equal normalized sources
1243
across directions before a deterministic hash split.
1244
Exclude components linked by source to later
1245
WMT years previously studied. The final split has
1246
201 history and 195 assessment components. We
1247
knew results from other years. Freeze the historical
1248
choices and three-column designs before creating
1249
the short tables on the assessment panel. Give each
1250
procedure its own rounded columns and the exact
1251
pass rate. Lock recommendations before revealing
1252
omitted values. Check actual outcomes against the
1253
intervals. A second implementation reconstructed
1254
all 252 curve cells and all fifteen table audits.
1255
Historical decisions use 164,484 metric reads
1256
across mixed segments. A homogeneous segment
1257
has known grade under any selection. Average seg-
1258
ments equally per direction and directions equally
1259
for the primary contrast. Bootstrap the linked as-
1260
sessment components jointly with 20,000 draws,
1261
centering the pairwise differences at the sample
1262
values and taking the 95th percentile of the max-
1263
imum absolute deviation across metrics, budgets
1264
and directions. On assessment, UniTE-src leads in
1265
English–German and COMETKiwi in the other di-
1266
rections. All three leaders persist from two through
1267
the full pool.
1268
The grids at widths 13, 15 and 14 are (2, 6, 12),
1269
(2, 7, 14) and (2, 6, 13). Choose these by com-
1270
paring recovery bounds on all triples containing
1271
two. The alternative evenly spaced grid includ-
1272
ing endpoints gives worst loss bound 15.62 pp, and
1273
(2, 4, T) gives 22.86 pp. The reporting test required
1274
both a lower maximum bound and an increase in
1275
certified choices, with no direction losing more
1276
than one. The historical choice test required a gain
1277
of at least one point with positive lower interval
1278
endpoint. Both failed.
1279
F Examples and the observation model
1280
How large can the ambiguity get? Read the two
1281
hexadecimal integers
1282
8D707E905E5B845E
1283
87607EA05ED7814F
1284
as 64-bit strings, most significant bit first. For each
1285
string y, write r for its left rotation by eight slots.
1286
Make two questions. Judge A’s grade orders are
1287
y, 1 − r and judge B’s are r, 1 − y. Every word 1288
has 32 passes. On the first question move the first 1289
eight labeled slots to the bottom, and on the second 1290
move the last eight to the top. Each moved block 1291
contains four passes. The change on every perfect 1292
matching is zero on each question. Each top grade 1293
for A is one and each for B is zero. 1294
For an integer check let ai be the sum of A’s four 1295
bits at position i and 1296
dk =
64
∑︂
i=1
(ai − 2)
(︃
64 − i
k − 1
)︃
. 1297
Check 5000|dk| <
(︁64
k
)︁
for k = 1, . . . , 16. A’s 1298
accuracy is 1/2 + dk/(4
(︁64
k
)︁
), and B’s is its com- 1299
plement. The maximum departure from half on this 1300
prefix is 0.004988 pp or less. Only the displayed 1301
means are equal at all these budgets. 1302
Many good ranks do not remove the ambiguity. 1303
Take T = 4d and three questions. For each of the 1304
following words replace a bit by d distinct slots of 1305
that grade. The first two words are 1100, 1010. The 1306
third can be either 1001 or 0110. The difference is 1307
a balanced rotation preserving all matching totals. 1308
Mean grades in the four blocks are (1, 1
3, 1
3, 1
3) or 1309
(2
3, 2
3, 2
3, 0). Both are nonincreasing and have AUC 1310
3/4. The full-budget gap is 1/3. 1311
Mixed-grade ties. With two passes scored 5 and 1312
1 and three failures scored 4, 3 and 2, half of the 1313
comparisons are wins for any equal-exposure file. 1314
Tying all five scores gives the same half-credit re- 1315
port. The expected top grade changes from 1 to 2/5. 1316
Tied credits can therefore break the circular-word 1317
lemma. For the constructions we need only the for- 1318
ward fact that a rotation at a tie boundary shifts each 1319
file by the same amount. Moving one complete tied 1320
block is equivalent to moving its members with a 1321
strict internal priority and restoring their ties. Their 1322
internal pair outcomes are unchanged and cancel. 1323
G Choosing which columns to print 1324
Fix a set of columns, exact F1 and a rounding al- 1325
lowance of 0.005 pp per entry. Let BK be the 1326
smallest possible worst absolute error estimating 1327
one judge’s FK over all reports and binary pan- 1328
els of arbitrary size. This differs from ρj, which 1329
concerns a given table. 1330
Theorem 3 (decision loss). For even T and at 1331
least two judges, the smallest worst-case loss of a 1332
15
T m Error (pp) Worst K
32 5 1.581763 32
32 9 0.053711 4
32 10 0.022237 7
64 10 0.050428 9
64 11 0.030805 5
Table 2: Exact minimax designs for rounded accuracies
given F1. Worst absolute errors are rounded up. Each
displayed size has a unique best fixed grid.
deterministic choice at K is 2BK. This holds even
1333
with half the slots passing on every row.
1334
Choosing the largest estimate costs at most 2BK.
1335
For the lower bound give every judge the same re-
1336
port and place opposite extremes on two of them
1337
(Appendix H). Even revealing every indexed pair
1338
total alongside powers of two through 64 can leave
1339
worst-case loss above 7.7 pp at K = 50 on syn-
1340
thetic pools (Appendix H).
1341
Theorem 4 (column count). For fixed locations
1342
the fewest rounded columns beyond F1 giving
1343
maxK BK ≤ 0.05 pp is ten at T = 32 and eleven
1344
at T = 64. The latter has a unique minimizer of
1345
maxK BK,
1346
2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63.
1347
This grid omits 64 but guarantees decision loss at
1348
most 0.062 pp at any budget (Table 2). The last
1349
observation nearly isolates rank one. The others
1350
help remove the effect of rank two.
1351
How we verify the optimum. For exact reports,
1352
moving an observation toward a missing budget
1353
without crossing another observation cannot hurt
1354
recovery there. The analogous claim is false with
1355
rounding. Our proof uses the exact result to lower-
1356
bound whole ranges of choices and adds a pertur-
1357
bation valid throughout each range. Appendix I
1358
proves the ordering lemma and describes the finite
1359
certificates. Arithmetic verification relies on that
1360
lemma.
1361
H Recovering a curve and selecting a
1362
judge
1363
Full statement of Theorem 3. Let S be the m
1364
reported locations in addition to the exact F1. Let
1365
each report have absolute error at most e, with
1366
e = 1/20000 for the printed percentages. Take
1367
the supremum over arbitrary mixtures of rows. Let
1368
D = S ∪ {1} and v(c) = wk −
∑︁
s∈D csws. The
1369
minimax error for the whole curve is maxk Bk, 1370
where 1371
Bk = min
c
{︄
1
2∥v(c)∥1 + e
∑︂
s∈S
|cs|
}︄
(7) 1372
= max
z
wkz subject to 1373
∥z∥∞ ≤ 1
2, w1z = 0, |wsz| ≤ e (s ∈ S). 1374
For J ≥ 2 judges with independent permissible 1375
scores on common balanced pools of even width, 1376
the minimax loss relative to choosing the best judge 1377
at k is 2Bk for a deterministic reader and 2(1 − 1378
1/J)Bk in expectation for a randomized one. 1379
Proof. The scalar duality is a specialization of 1380
optimal recovery with noisy information (Ette- 1381
had and Foucart, 2021). Estimate Fk by 1/2 + 1382
∑︁
s∈D cs( ˆ︁
Fs − 1/2). Applying the residual to 1383
x − 1/2 and bounding the report errors gives (7). 1384
Linear program (LP) duality yields the maximum. 1385
The profiles 1
21 ± z have indistinguishable reports 1386
centered at 1/2. For literal rounding, shrink z 1387
slightly toward zero to avoid boundaries. Hence 1388
the error is a supremum under either convention. 1389
Any rational profile is realizable by a finite mix- 1390
ture of binary lists. For these two profiles and even 1391
T, each question can have exactly T/2 passes. Ver- 1392
tices of the box with this sum are binary since two 1393
fractional coordinates can be perturbed in opposite 1394
directions and one is impossible. Clear denomina- 1395
tors and rank the same labeled slots strictly. The 1396
lower example can require many questions. 1397
Choosing the largest estimate loses at most 2Bk. 1398
Place the high profile on the judge selected least 1399
often, the low profile on all others. This gives 1400
both lower bounds. A matching randomization 1401
assigns probability proportional to the excess of 1402
each estimate over a threshold chosen so that the 1403
excesses sum to 2Bk as shown below. □ 1404
The all-half transcript also proves that determin- 1405
istic adaptive requests cannot reduce worst-case 1406
curve error. Follow that transcript, then apply the 1407
lower bound to the resulting grid. This excludes 1408
a publisher who sees the values first and uses the 1409
locations themselves to encode extra information. 1410
If all pair files are also available. The error can 1411
improve, but in the worst case by at most a factor 1412
two beyond free exact F1, F2 for any fixed grid on 1413
balanced binary pools. The sharp formula replaces 1414
the residual norm by a maximum over rotations 1415
(Appendix H). For example, even with every in- 1416
dexed file and rounded powers of two up to 64, 1417
16
worst-case error at K = 50 exceeds 3.85 pp. The
1418
following table-only results require no pair reports.
1419
Randomization in Theorem 3. Write B = Bk
1420
and let cj estimate judge j within B. If B = 0
1421
choose a maximizer. Otherwise choose τ so that
1422
∑︁
j(cj − τ)+ = 2B, and take pj = (cj −
1423
τ)+/(2B). Against any true best judge i the ex-
1424
pected loss is at most
1425
ci −
∑︁
j pjcj + 2B(1 − pi)
1426
≤ τ −
∑︁
j pjcj + 2B
1427
= 2B(1 −
∑︁
j p2
j ) ≤ 2B(1 − 1/J).
1428
The error on i enters with weight 1 − pi. This
1429
explains the improvement over simply taking the
1430
largest center. On a particular table the random-
1431
ized robust rule minimizes over the simplex the
1432
maximum over i of (1 − pi)Ui −
∑︁
j̸=i pjLj. The
1433
common construction of Section 3 proves sharp-
1434
ness when only the table, T and common F1 are
1435
known. Additional constraints on the rows may
1436
tighten it.
1437
Compatibility with every indexed file. Use a
1438
common even T, P = N = T/2, strict rankings
1439
and a fixed display grid. Include 1, 2 as free exact
1440
reports. The first follows from class counts, the
1441
second from the complete indexed table. Give the
1442
remaining locations tolerance es and set e1 = e2 =
1443
0. Let Rc be rotation by c and define
1444
D = conv{(I − Rc)y},
1445
over all 0 ≤ c < T and balanced binary words. For
1446
difference vector d the exact minimax error is
1447
Bfile
k = 1
2 max
d∈D
wkd subject to
1448
|wsd| ≤ 2es (s ∈ D). (8)
1449
Indeed two admissible arrays have difference in D
1450
by Theorem 2’s proof. Maximize this difference
1451
and divide by two for the midpoint bound.
1452
For attainability, realize any rational mixture us-
1453
ing the two orders y, Rcy on the same slots. Add a
1454
twin with orders 1 − Rcy, 1 − y, a reverse rotation.
1455
This centers the profiles at 1
21 ± d/2. Changes
1456
on any row are constant across assignments. The
1457
constraint w2d = 0 makes these changes cancel
1458
in the aggregate since every question has the same
1459
counts. Both arrays now admit the same all-half nu-
1460
merical table. Rational shrinkage deals with literal
1461
rounding. This also supplies a common two-valued
1462
transcript for the decision lower bound.
1463
To evaluate the LP, put mixture mass λc on ro- 1464
tation c. Write d =
∑︁
c(I − Rc)ac, 0 ≤ aci ≤ λc, 1465
∑︁
i aci = Pλc,
∑︁
c λc = 1. Sufficiency follows 1466
by the fixed-sum vertex argument. In the dual of 1467
(8) replace the norm in (7) by the support function 1468
hD(v), the largest sum of P entries of v − R⊤
c v 1469
maximized over c. The resulting predictor uses 1470
the midpoint of the range of the residual on each 1471
observed circle, averaged over questions, plus the 1472
linear combination of reports. The maximum range 1473
over circles equals hD(v). 1474
For the same exact F1, F2 and other tolerances, 1475
1
2Bk ≤ Bfile
k ≤ Bk. Indeed any table-only witness 1476
z gives a mixture of balanced words with mean 1477
1/2 + z. Use these words and their uniform ro- 1478
tations, whose mean is 1/2. This gives d = z in 1479
(8). At T = 64, k = 50, with powers of two and 1480
free exact F1, F2, the primal and dual certificates 1481
put 100Bfile
k strictly between 3.85904 and 3.85905. 1482
The comparison is for worst-case transcripts. For 1483
two judges give both the same matching reports 1484
and printed columns. Each can independently take 1485
either of the two compatible score orders on the 1486
same labeled answers. Give the lower profile to 1487
the judge chosen by the deterministic rule and the 1488
higher one to its rival. Their gap approaches 2Bfile
k , 1489
exceeding 7.7 pp in this example. This argument 1490
applies to equal reported values across judges. An 1491
actual report can be more informative. 1492
I Verifying the optimal designs 1493
How to prove optimal placement. There are 1494
over 127 billion ten-column choices at 64. We can 1495
reject entire ranges at once. In reverse rank order 1496
W has nonnegative minors (Gessel and Viennot, 1497
1985). This gives an ordering result for exact obser- 1498
vations. Moving a reported budget toward a target 1499
without crossing any other report can only decrease 1500
or preserve the target’s worst error. We prove this 1501
below using signs of interpolation coefficients. 1502
The result can fail with rounding. Instead con- 1503
sider a range of ordered grids with a common 1504
omitted k in a gap. Move each observation as 1505
close as possible to k within the range. An exact- 1506
observation lower bound b at this closest grid works 1507
throughout the range. To restore rounding, pick a 1508
perturbation h with zero mean, ∥h∥∞ ≤ 1/2 and 1509
|wsh| ≤ e for every possible report in the range. 1510
Then 1511
Bk ≥ (1 − 2∥h∥∞)b + |wkh|. 1512
17
Indeed, scale the noiseless witness for each grid
1513
and add ±h with matching sign. The result satisfies
1514
all constraints of Theorem 3.
1515
Splitting unresolved ranges recursively gives a
1516
proof with 497 leaves for ten columns and 1,582
1517
for eleven. Rational predictors bound the error
1518
above at every k. All leaves match or exceed this
1519
bound somewhere, with equality confined to the
1520
proposed grid. Two separate programs check the
1521
finite certificates using exact arithmetic conditional
1522
on the following analytic argument.
1523
We give the proof underlying the small certifi-
1524
cates for Theorem 4. In this section columns run
1525
in reverse rank order j = 0, . . . , T − 1. After
1526
positive row scaling, W becomes the upper Pas-
1527
cal matrix Pij =
(︁j
i
)︁
with zero-based row index
1528
i. It is totally nonnegative (Gessel and Viennot,
1529
1985). Indeed P = exp U for the upper shift with
1530
Ui,i+1 = i+1. Every minor of I+U/n is nonnega-
1531
tive since only the ordered matching can contribute.
1532
Apply Cauchy–Binet to (I + U/n)n and pass to
1533
the limit.
1534
A common signed extremizer. Fix reported
1535
rows D, including 1. For any row v, minimize
1536
the norm of v −
∑︁
s∈D csws in ℓ1. There is a min-
1537
imizing choice interpolating v on |D| columns J
1538
with positive determinant. The set of minimizers
1539
is a nonempty compact polytope by full rank. At
1540
an extreme point, if fewer than |D| independent
1541
residual coordinates vanish, perturb the coefficients
1542
along a nonzero direction preserving those zeros.
1543
The objective is locally affine along this line. Both
1544
small displacements would remain optimal, a con-
1545
tradiction.
1546
Write RJ (v) for the residual interpolating on
1547
such a basis, a linear function of v. Put σ(u) =
1548
(−1)|{s∈D:s>u}|. With u and j appended last,
1549
RJ (wu)j =
det W(D,u),(J,j)
det WD,J
.
1550
Thus all σ(u)RJ (wu) have the same weak sign in
1551
each coordinate, determined by sorting j into J.
1552
Choose a minimizing basis J for the sum v =
1553
∑︁
u/
∈D σ(u)wu. Denote the noiseless radius at u
1554
by bu. Duality gives
1555
max
∥z∥∞≤1/2, WDz=0
vz = 1
2∥RJ (v)∥1
1556
= 1
2
∑︂
u/
∈D
∥RJ (wu)∥1
1557
≥
∑︂
u/
∈D
bu.
1558
The reverse inequality follows by maximizing sep- 1559
arately. Hence one witness attains every signed 1560
maximum, allowing zero minors. 1561
Moving a report. Replace s in D by s′ strictly 1562
between s and target k without crossing another 1563
reported row. Use the new common witness z′, 1564
negated if necessary to maximize wkz′. Then wsz′ 1565
has weak sign given by the parity of the new num- 1566
ber of reports strictly between s and k. In the old 1567
minimizing interpolant of wk, Cramer’s rule shows 1568
cs has weak sign given by the old parity, by replac- 1569
ing row s with row k and sorting. To see the sign 1570
directly, sorting D after replacing s with k requires 1571
one interchange per intervening observation. The 1572
denominator determinant is positive, and the sorted 1573
numerator is nonnegative. For z′, the signs at s and 1574
k differ by the parity of the locations between them 1575
in the new grid, by the formula for σ above. As s′ 1576
lies strictly inside that interval, the parities differ 1577
by one. This gives cswsz′ ≤ 0, also when either 1578
factor vanishes. Thus 1579
bk ≥ (wk −
∑︁
d∈D cdwd)z′ = b′
k − cswsz′ ≥ b′
k. 1580
Move the innermost locations first on each 1581
side. The conclusion concerns noiseless re- 1582
ports. With rounding, take T = 15, tar- 1583
get 11 and all other budgets observed except 1584
6. Moving the observation at 5 to 6 in- 1585
creases the radius from 28624961/260988000000 1586
to 34775239/316725500000 at the paper’s toler- 1587
ance. 1588
Certificate format. A node represents ordered 1589
integer locations ai ≤ si ≤ bi with strictly in- 1590
creasing endpoint tuples. Split one coordinate at an 1591
integer, propagating order constraints toward ear- 1592
lier or later coordinates. In a leaf, bi < k < ai+1, 1593
with sentinels 1, T + 1. The closest locations are 1594
b1, . . . , bi, ai+1, . . . , am. Store a noiseless witness 1595
at those locations and optionally a second direction 1596
covering every possible observation in the leaf. The 1597
inequality above gives an exact lower bound. Only 1598
validity of each witness is needed. For the pro- 1599
posed optimum store a rational coefficient vector at 1600
every budget and check (7) by summing absolute 1601
residuals. Partition coverage, the unique binding 1602
leaf and every numerical comparison use integer 1603
or rational arithmetic. A second implementation 1604
counts increasing tuples by dynamic programming 1605
and reconstructs the null vectors by a different elim- 1606
ination procedure. 1607
18
The optimal remaining locations in Table 2
1608
are (2, 3, 5, 7, 12, 19, 29, 42, 54, 63) at (T, m) =
1609
(64, 10), (2, 3, 5, 7, 10, 16, 21, 28, 32) at (32, 9)
1610
and (2, 3, 4, 6, 9, 13, 18, 24, 29, 32) at (32, 10).
1611
Deleting columns cannot improve the minimax
1612
guarantee. The exact optima at consecutive counts
1613
therefore prove both thresholds.
1614
J Tightening a real table
1615
A five-level judge. The eight Predicted means
1616
for each rubric in Abdaljalil et al. (2026) use fixed
1617
scores, common candidate qualities and uniform
1618
tie priority. The Observed columns use random
1619
replays. We only use the expected values as interval
1620
constraints. Their quality scale runs from 0 to 100.
1621
In this section use original quality points. Within
1622
a prompt the mean-grade profile for one rubric is
1623
constant on at most five consecutive blocks. Its
1624
average over prompts can have many more blocks.
1625
For target K = 5, bound a compet-
1626
ing rubric minus Strict from above. The
1627
lists below give coefficients in millionths on
1628
2, 4, 8, 16, 32, 64, 128, 256, 1 in order. Use the first
1629
list for Lenient or Moderate, and the second for
1630
Strict.
1631
−94728 750185 446976
−176489 91374 −44650
16801 −3846 16495
117390 −783022 −421900
159682 −80547 38702
−14422 3284 −16495
1632
Let the coefficient vectors after scaling be a, b. Use
1633
residuals r = w5 −
∑︁
akwk and s = −w5 −
1634
∑︁
bkwk. The singleton terms cancel exactly. Each
1635
printed cell contributes its coefficient times the
1636
printed mean plus 0.01 times the absolute coef-
1637
ficient.
1638
For a residual r let H(r, h) be 100 times the
1639
maximum of r · y over binary words with at most
1640
five runs and first run of length at least h. This
1641
bounds the residual for a prompt whose top tie
1642
block has size at least h. Indeed a profile divided
1643
by 100 is an average of binary words obtained by
1644
thresholding at a common uniform level, which
1645
can only merge blocks. Compute H by scanning
1646
bits, keeping the last bit and number of changes,
1647
forbidding a change on the first h positions.
1648
For Lenient versus Strict, adding H(r, 1) +
1649
H(s, 1) to the cell contributions gives an upper
1650
bound below −1.7654. For Moderate, the reported
1651
median top-score frequency is 0.490. Even allow-
1652
ing 0.001 of display error, at least ten prompts have
1653
a top block of size 125 or larger. Replace H(r, 1) 1654
by (H(r, 1) + H(r, 125))/2. This gives an upper 1655
bound below −0.0258. Thus the protocol and ta- 1656
ble settle the five-candidate decision. Assuming 1657
nearest rounding, using ±0.005 on all eight means 1658
instead would suffice even without the median. 1659
Why three is genuinely different. The supple- 1660
ment gives two explicit synthetic panels using the 1661
same 20 sets of 256 integer qualities. They sat- 1662
isfy all 24 printed expectations within 0.004 points, 1663
the score-five frequency statistics of Table 7 to 1664
displayed precision, and the five reported point 1665
gains. We use the table’s single Strict prompt 1666
without a score of five. We do not impose replay 1667
outcomes or bootstrap intervals. The two panels 1668
have the same score block sizes, the same Lenient 1669
and Moderate assignments and F1 = 6861/256. 1670
At three draws, Lenient scores 27.42316, Moder- 1671
ate 28.57794, and Strict scores either 28.52526 or 1672
28.59156 (rounded). Thus the unresolved winner 1673
can change even with a known singleton mean and 1674
common grades. 1675
For replication, the construction records block 1676
sizes and quality sums, which suffice because the 1677
selection probability of ranks a + 1 through b is 1678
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
. 1679
Each prompt’s common multiset uses 52 grades 1680
of 100, 171 zeros, one 61 and sixteen pairs sum- 1681
ming to 100 apiece. For each rubric assignment, 1682
represent every block other than its largest by the 1683
quotient in hundreds, one pair member equal to the 1684
remainder and enough zeros. There are at most four 1685
such blocks per assignment and four assignments 1686
total, so distinct pairs suffice. Check supply of 1687
hundreds and zeros separately for each assignment. 1688
Assign all remaining items to its largest block. This 1689
verifies simultaneous realization on common slots. 1690
A difference table. For Wang et al. (2026) let d 1691
be the grade profile under the SAE reading minus 1692
that under the AAVE reading. Positive differences 1693
are losses from switching to the latter. Common 1694
grades imply
∑︁
i di = 0. Optimize with x = (d + 1695
1)/2, F1 = 1/2 and reports (1 + ys)/2 where ys 1696
is a printed difference expressed as a probability. 1697
Transform the tolerance of 0.01 pp by the same 1698
factor of two. This method certifies 22 positive 1699
and zero negative omitted signs. It allows more 1700
profiles than those arising from the actual prompts, 1701
so a failure to certify does not establish a possible 1702
reversal under their full protocol. 1703
19
K What monotonicity buys
1704
Suppose x1 ≥ · · · ≥ xT and the distribution of
1705
passes P per question is known. Set ci = Pr(P ≥
1706
i) and let Zi, Ci be prefix sums of x, c starting
1707
at zero. The convex hull of possible profiles be-
1708
fore imposing order is the convex hull of permuta-
1709
tions of c. Indeed its support in direction v is v↓c,
1710
achieved by placing each question’s passes at the
1711
largest coordinates of v. By majorization (Marshall
1712
et al., 2011), feasibility with order is concavity of
1713
Z, Zi ≤ Ci, and equality at T. The exact F2 fixes
1714
the area
∑︁
i<T Zi =
(︁T
2
)︁
F2.
1715
For the simultaneous upper envelope keep the
1716
first h coordinates of c and replace the rest by their
1717
average, h = 0, . . . , T − 1. These profiles have
1718
nondecreasing areas covering the two extremes.
1719
Interpolate two successive profiles to hit the desired
1720
area. For the lower envelope instead keep the last
1721
h coordinates and average the leading block. Both
1722
constructions are mixtures of permutations of c.
1723
Let Z+ be the upper construction mixing h−1, h
1724
retained coordinates. For any competitor Z, the
1725
difference Z+−Z is nonnegative through h−1 and
1726
convex from h through T where it vanishes. Once
1727
negative, it cannot become positive again. It has
1728
zero sum, so all its prefix sums are nonnegative. For
1729
the lower solution, Z−Z− is concave on [0, T −h],
1730
starting at zero, and nonpositive afterward. The
1731
same prefix argument applies. Two summations
1732
by parts pair these prefix sums with nonnegative
1733
second differences of wK for every K ≥ 3. This
1734
proves simultaneous optimality. Rational mixtures
1735
can require replication, so the interval may narrow
1736
with the exact number of questions fixed.
1737
This sensitivity analysis conditions only on the
1738
two means and histogram, without the indexed files.
1739
Four of the 120 profiles, all from MBPP+, have no
1740
nonincreasing profile matching both means and the
1741
histogram. Of the 116 compatible inputs, 102 have
1742
their entire measured curve inside the envelopes.
1743
On the 16 with monotone measured profiles the
1744
median full-budget half-range is 9.25 pp and ex-
1745
ceeds the field-wide prompt band in 15 cases. The
1746
construction was checked against separate LPs for
1747
all 7,032 nontrivial endpoints.
1748
Variation sensitivity. For each archived profile
1749
x let V (x) =
∑︁
i<T max(0, xi+1 − xi). Take
1750
each judge’s measured value as an upper limit.
1751
Add that constraint to the short table for this
1752
judge alone, without histogram information. The
1753
archived bounds certify 461 signs and give 46 min-
1754
imum leads above the paired band. This is an opti- 1755
mistic sensitivity analysis. A new reader generally 1756
lacks the limit. The checker recomputes V and 1757
uses saved interval endpoints for this comparison. 1758
L Data and empirical protocol 1759
PPE. For each of five tasks we use 13 scalar 1760
judges and the 32-answer pools in the pinned re- 1761
lease (Frick et al., 2025; LMArena, 2024, 2026). 1762
We include MATH, MMLU-Pro, GPQA, MBPP+ 1763
and IFEval (Hendrycks et al., 2021; Wang et al., 1764
2024; Rein et al., 2024; Austin et al., 2021; Liu 1765
et al., 2023; Zhou et al., 2023). For the census 1766
alone we exclude rows with recorded scoring er- 1767
rors across the input field and retain the archive’s 1768
per-slot scores. The five sampled pairs in a PPE 1769
file can touch at most ten of the 32 slots. Con- 1770
sequently even a complete reconstruction of that 1771
file is a different disclosure from Theorem 2. The 1772
GPQA rematching check uses the original file pro- 1773
tocol including error handling. 1774
AceMath. Our four panels are College Math, En- 1775
glish GaoKao 2023, Minerva Math and Olympiad- 1776
Bench (NVIDIA, 2025; Liao et al., 2024; 1777
Lewkowycz et al., 2022; He et al., 2024). Each 1778
problem pools 64 solutions from eight generators. 1779
No verified slot-to-generator mapping is assumed. 1780
We retain the two archived AceMath judges at 7B 1781
and 72B. We score the same answers using Sky- 1782
work Reward V2 Qwen3 1.7B and Llama 3.2 1B 1783
(Liu et al., 2026; Skywork AI, 2025b,a). We use 1784
native chat formatting, bfloat16 inference and the 1785
scalar head at the last nonpadding token. We check 1786
the 8,192-token ceiling and audit batched scoring 1787
against single-example inference. Historical scorer 1788
truncation cannot be excluded. 1789
GSM8K and MATH. The verifier release (Boro- 1790
bia et al., 2026b,a,c) provides aligned bfloat16 1791
scores, four seeds of eight slots per question and 1792
archived grades. We retain the supplied scalar, the 1793
minimum over step rewards for PRM. In the origi- 1794
nal Qwen2.5-1.5B setting we compare PRM, three 1795
sizes of Skywork (1.7B, 4B, 8B), its Llama 8B vari- 1796
ant and Tulu 8B. The panels are GSM8K (Cobbe 1797
et al., 2021) and a deduplicated MATH test and 1798
MATH500 union. M1 adds Skywork Llama and 1799
Tulu to the two judges in M7. M7 changes the gen- 1800
erator, question sample and token cap together. Its 1801
generator shares a model lineage with PRM. The 1802
paired Llama panels use PRM and Skywork 4B on 1803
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
held-out IDs from the earlier split with a different
1804
prompting protocol. These small panels overlap
1805
earlier questions by design.
1806
RewardBench 2. For RB2 (Malik et al., 2026;
1807
Allen Institute for AI, 2025b,a) we retain ordinary
1808
four-answer items with one designated positive and
1809
common coverage for 17 scalar judges, exclud-
1810
ing the ties subset. Success means retrieving the
1811
reference, a narrower interpretation than mathemat-
1812
ical correctness. Judge families include OffsetBias,
1813
WorldPM, Skywork, InternLM2 and QRM.
1814
Screen and splits. Outside PPE use the first
1815
scalar for any repeated answer text within a ques-
1816
tion. Keep every slot, check that repeated labels
1817
agree and exclude incomplete rows across a field.
1818
To separate questions, normalize strings with Uni-
1819
code NFKC, case folding and collapsed spaces.
1820
Link matching strings and pairs with at least 85%
1821
containment of the smaller set of token four-grams.
1822
Use equality of gram sets below five distinct grams.
1823
Form connected components, remove those linked
1824
to PPE and select one hashed representative per
1825
eligible component in an ordered enrollment. Split
1826
the original panels within each source into approxi-
1827
mately 20% pilot, 40% selection and 40% deploy-
1828
ment by deterministic hashes. Table 3 uses deploy-
1829
ment rows for these panels, also for the four-task
1830
transfer. The transfer predictions concerned loss
1831
below one point on each task, and a common sign
1832
certificate on at least 80% of its judge pairs. Across
1833
the four panels the sign certificate held for 29 of 33
1834
pairs, with 5/6 on GaoKao, 5/6 on Minerva, 6/6 on 1835
OlympiadBench and 13/15 on MATH extra. The 1836
former failed on GaoKao. 1837
For M1 and M7 require no link to any prior 1838
question including exclusions. Resolve overlap 1839
between settings by a separate hash. This retains 1840
1,000 of 1,060 and 733 of 1,000 respectively. All 1841
enrolled rows had usable aligned scores. No pilot 1842
subset was used to tune the grids. We use two 1843
halves in salted hash order for the sensitivity and 1844
cost exercises. Text screening can merge similar 1845
questions and miss paraphrases. No claim of lack 1846
of training-set contamination follows. 1847
Uncertainty. For the census take 4,096 paired 1848
bootstrap draws per panel. Resample question 1849
clusters within strata, keeping all associated candi- 1850
date slots and judges together. In PPE a repeated 1851
prompt can have several generator rows. Compute 1852
the 95th percentile of the maximum absolute cen- 1853
tered change in any pairwise gap across all budgets 1854
within a panel. A reversal clears this band if the gap 1855
exceeds its width in each direction somewhere. For 1856
comparison with single-judge recovery radii use 1857
the maximum absolute centered change in a judge’s 1858
accuracy over budgets and judges. These are dif- 1859
ferent uncertainty scales. We report no confidence 1860
statement simultaneous over panels. 1861
Paired reporting audit. Why the short-table 1862
count is sharp. We withhold everything except 1863
T, exact F1 and rounded columns. In particular 1864
the reader is not given the row count, individual 1865
21
pass counts, prompt band or identities. The LP
1866
has rational endpoints. To respect literal ties-to-
1867
even rounding, take any rational convex combina-
1868
tion with a positive, arbitrarily small weight on
1869
the archived profile. Each reported value now lies
1870
inside its cell or on an endpoint already rounded
1871
to that cell. Hence the closed-interval optimum
1872
is the exact supremum. Any strict loss below it
1873
can be exceeded. Apply the common u construc-
1874
tion (Appendix A) to these profiles for every judge.
1875
With a fixed histogram the convex combination still
1876
obeys all capacity inequalities. Use Theorem 1 in-
1877
stead. Even multiple alternative rankings can share
1878
the same synthetic questions by taking the union
1879
of their breakpoints. There is no claim that these
1880
questions match the archive.
1881
Counting decisions. Compute r =
1882
minj(maxi̸=j Ui − Lj). For r < 0 a strict
1883
winner follows. For r > 0 every choice can lose.
1884
None of our 515 cases has r = 0. Of the 264
1885
positive cases, 260 exceed 0.1 pp and 183 exceed 1
1886
pp. Of 242 common omissions under Powers and
1887
Design, the counts above 0.1 pp are 103 and 46.
1888
At 25 on IFEval the infimum of loss guarantees
1889
is 7.13896 pp to five decimals. The 7B and 20B
1890
endpoints in the main text are limiting values. For
1891
the short table we find 244 omissions with no
1892
certificate and g ≤ b, 20 with no certificate and
1893
g > b, 213 with a certificate and g ≤ b, and 38
1894
with a certificate and g > b.
1895
The interpolation count uses integer compar-
1896
isons. For adjacent powers a, 2a let d, e be the
1897
displayed winner-minus-rival differences at these
1898
powers in units of 0.01 pp, using the actual win-
1899
ner at K between them. The signs of linear and
1900
log-linear interpolation are respectively the signs
1901
of (2a − K)d + (K − a)e and 2d(K/a)e−d − 1.
1902
Both are strictly positive against every rival at each
1903
omission. Verify the interpolation signs and all per-
1904
judge primal and dual witnesses with sharp.py.
1905
Prompt bands. For a retrospective count, use the
1906
census rows in Table 3. Keep the single pass rate
1907
exact. Allow half a unit of rounding in percent-
1908
ages printed to two decimals. For each model and
1909
budget use the unrestricted bounds of Section 3. If
1910
the leader in the full data is j, write g for its mea-
1911
sured advantage and l = Lj − maxi̸=j Ui for the
1912
guaranteed lead. Use the same panel-wide paired
1913
half-width b for every report. On an event where
1914
all pair differences are estimated to within b, the
1915
corresponding population lead is at least l − b. The
1916
bootstrap approximates this event under prompt 1917
resampling. It cannot address a change in the gen- 1918
erator or task. The width is additional information 1919
from the full archive. A reader cannot compute it 1920
from the rounded table alone. 1921
In this appendix we write l for ℓ. For 32 slots 1922
compare 2, 4, 8, 16, 32 with 2, 5, 10, 20, 30 on their 1923
22 common omissions. The two grid columns 1924
count sizes with l > b. Appendix M counts losses 1925
bounded by 0.1 pp. Here even a possible tie pre- 1926
cludes a strict certificate. The remaining eight 32- 1927
slot panels give zeros on both grids. No confi- 1928
dence level is asserted over different panels. These 1929
counts were formed after seeing the results, using 1930
the saved interval endpoints and paired bands. This 1931
analysis is distinct from the prespecified masked 1932
tests. 1933
g > b Powers Design
M1 16 1 6
M7 18 0 5
L-G 17 1 4
1934
Across all 515 powers-of-two omissions, subtract 1935
the runner-up’s interval from the winner’s. The me- 1936
dian half-width is 2.34 pp. It exceeds b in 73 cases. 1937
This width concerns the top two actual judges. The 1938
strict winner check considers every rival. For com- 1939
parison, across 120 individual profiles the median 1940
largest half-width over budgets is 3.94 pp. Only 1941
eight exceed the panel’s simultaneous individual- 1942
accuracy band (median 6.08 pp). These are differ- 1943
ent comparisons. 1944
For the three-way comparison in Section 6, the 1945
four panels in Table 6 have archived intervals for all 1946
three layouts. The following counts use the saved 1947
outward bounds without requiring sharpness for 1948
Even. The primary masked comparison remains the 1949
prespecified 0.1 pp tolerance over all 31 sizes. Here 1950
we count strict certificates among the 20 shared 1951
omissions on each panel. 1952
Powers Even Design
M1 11 17 18
M7 11 17 18
L-G 20 19 20
L-M 12 17 19
Strict 54 70 75
Strict with g > b 29 45 45
l > b 2 34 15
1953
Design gains 24 and loses three relative to Powers. 1954
It gains five and loses none relative to Even on this 1955
strict criterion. None of these counts measures an 1956
improvement in realized accuracy. 1957
22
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
Figure 3: Conservative loss bound on M1. Marks at the
bottom indicate displayed sizes. The actual losses of
both recommendations and of interpolation were zero.
For directional gap growth use percentile inter-
1958
vals from 4,096 prompt resamples. The full-panel
1959
AUC and F32 contrasts use 8,192 prompt resamples.
1960
The separate matched-cost contrasts in Table 5 use
1961
1,024 as detailed below. Exact crossing counts use
1962
integer numerators with common multiples of tie
1963
sizes and binomial denominators. One sufficient
1964
check for a weak ordering at all budgets is that
1965
the rank-grade differences summed cumulatively
1966
twice have one sign, by summation by parts. With
1967
equal total grades, wK is nonincreasing and convex.
1968
This check accounts for 517 of 525 stable pairs. A
1969
failure of the check alone cannot diagnose crossing.
1970
M Masked comparisons
1971
MATH. We specified a test before joining new
1972
panels from an existing archive (Borobia et al.,
1973
2026b,a,c). M1 and M7 have 1,000 and 733 sepa-
1974
rate questions, 32 answers generated by Qwen2.5-
1975
1.5B-Instruct and Qwen2.5-Math-7B respectively,
1976
and four and two judges. Both include PRM and
1977
Skywork 8B. Two smaller Llama panels reuse ear-
1978
lier GSM8K and MATH questions. We knew prior
1979
source results. We locked decisions from powers
1980
of two before opening omitted budgets. We fixed 1981
all five-column layouts in advance. We later proved 1982
that Design minimizes worst accuracy error with 1983
five columns. 1984
Changing (2, 4, 8, 16, 32) to (2, 5, 10, 20, 30) 1985
certifies more decisions on both new MATH pan- 1986
els, also within each half separately (Table 6). 1987
Among the 22 sizes absent from both tables, cer- 1988
tified choices rise from 12 to 20 on M1 and from 1989
12 to 21 on M7. At 25 on M1 the original table 1990
allows up to 3.25 pp loss. The new one certifies 1991
a winner (Figure 3). At three the original gives a 1992
smaller bound. 1993
Forecasts and misses. The fixed five-column 1994
comparison was specified before we examined the 1995
new joined arrays. We committed the analysis 1996
locks to version control before revealing the miss- 1997
ing entries. Table 4 shows the practical limits of 1998
each grid. In particular, interpolation on a log scale 1999
has lower mean error than intervals on M7. Sep- 2000
arate predictions of individual orderings from the 2001
earlier source panel missed four of 186 judge-pair 2002
by budget comparisons on M1. The direction of 2003
the predicted PRM advantage growth transferred 2004
on both MATH panels. On the first and second 2005
halves separately, the number of certified decisions 2006
for the powers and designed grids changed from 20 2007
to 29 and 15 to 27 on M1, and from 20 to 29 and 2008
18 to 28 on M7. 2009
Sensitivity to grades. We independently parse 2010
unambiguous scalar final answers on M1 where 2011
the reference is also scalar. A conservative com- 2012
parison covers 16,815 of 32,000 slots, changing 2013
three grades. This does not establish correctness 2014
on the remainder. With unrestricted flips of indi- 2015
vidual prompt–text labels shared between judges, 2016
at least 55 flips are necessary to erase the observed 2017
F32 lead. To check this, sort possible decreases 2018
in the contrast by the mass assigned to the text by 2019
each judge’s tied top set and take the shortest pre- 2020
fix reaching the measured gap. Each flip changes 2021
this linear contrast independently. Giving PRM 2022
the worst and Skywork the best grades within their 2023
respective tied top sets still leaves over five points. 2024
In contrast eight label changes suffice to erase the 2025
AUC lead. Reweighting the mixed subset after such 2026
edits matters for this nonlinear statistic. 2027
23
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
Panel First Powers Even Design Ten
M1 7 20 25 28 31
M7 7 20 25 29 31
L-G 10 31 28 31 31
L-M 8 23 26 30 31
Table 6: Decisions certified within 0.1 pp of optimal on
masked tables, out of 31 including displayed columns.
First uses 2 through 6. Even uses 2, 10, 17, 24, 32. Pow-
ers uses 2, 4, 8, 16, 32 and Design uses 2, 5, 10, 20, 30.
Ten uses the optimal ten locations (Appendix I). All
receive the pass fraction.
N Evaluating under a call cap
2028
Exploratory comparison. An exploratory split
2029
of a 1,000-question MATH panel (M1) gives an
2030
example with a consequence on other questions.
2031
For the same scored answers and a cap of 1,536
2032
scalar reads per judge, choosing by within-question
2033
AUC yields 60.66% held-out accuracy. Choosing
2034
by F2 yields 61.87% and by F32 yields 63.88%.
2035
Reweighting pairs alone gains 1.21 pp. These com-
2036
parisons do not isolate causal mechanisms. The
2037
paired 95% interval on the total gain is [1.43, 4.92]
2038
pp. On a second panel (M7) it is only 0.27 pp
2039
[−0.50, 1.48]. Selection of examples is unadjusted.
2040
We selected the examples and contrasts after in-
2041
specting results.
2042
A call scores one question–text pair with one
2043
judge. Generation and grading are treated as given.
2044
On a mixed pool, the dense rules read all distinct
2045
texts for all active judges. Pure pools are skipped
2046
since they add the same grade to every judge. Use
2047
an independent random order of judges for exact
2048
ties. Read questions without replacement. Inter-
2049
rupt and discard an incomplete row upon hitting
2050
the cap. Pair reads one uniform pass and one uni-
2051
form failure. Cross reads up to five of each without
2052
replacement, limited by the smaller class, and com-
2053
pares all cross pairs.
2054
Stop evaluates the full-pool winner by reading 2055
within each grade in random order, enough to rank 2056
a known winner above all entries of the other grade. 2057
If the grade maxima tie, integrate the top block. 2058
This is a special case of early termination for rank 2059
queries (Sui and Tang, 2026). Stop8 uses a uniform 2060
eight-slot subset and skips homogeneous subsets. 2061
Successive halving (SH) gives each stage the same 2062
total allowance, discards the bottom half rounded 2063
down and pools each survivor’s history (Karnin 2064
et al., 2013; Jamieson and Talwalkar, 2016). With 2065
two judges there is only one stage. 2066
For Table 5 average 8,192 virtual laboratories 2067
per direction, in eight independent banks of 48 2068
permutations per question. The same random per- 2069
mutations underlie the compared policies. In each 2070
of 1,024 bootstrap draws resample questions sepa- 2071
rately within each half and reuse the drawn halves 2072
in both directions. Average 32 laboratories per di- 2073
rection per draw. Table 5 uses 95% percentiles. At 2074
1,536 calls times four judges, the bootstrap inter- 2075
val for changing AUC to F32 is [1.43, 4.92] pp on 2076
M1. At 1,536 times two it is [−0.50, 1.48] on M7. 2077
At the lower cap of 384 times four on M1, both 2078
Stop and Pair exhaust the cap and Stop gains 2.37 2079
pp, [0.61, 4.03]. At the larger cap Pair can read 2080
every mixed question and uses only 2,956 calls 2081
on average on M1. Counting calls does not imply 2082
wall-time savings under GPU batching. 2083
An earlier prespecified trial. Before the masked 2084
reporting study, we tested a direct evaluation with 2085
stopping against one mixed pair under SH at 2086
192 calls times the judge count. The target was 2087
K = 8 in College and GSM and K = 4 in 2088
RB2. Selection used 1,044, 320 and 690 ques- 2089
tions respectively, apart from the deployment sam- 2090
ples. We used 32,768 simulated laboratories 2091
and 2,048 stratified bootstrap draws with 1,024 2092
laboratories each, resampling selection and de- 2093
ployment separately. Signed gains in pp with 2094
24
three-panel adjusted 98.33% intervals were −0.255
2095
[−0.548, −0.060], −0.436 [−1.278, 0.219] and
2096
−0.106 [−0.821, 0.092]. The prospectively cho-
2097
sen one-point gain target was uninformative on the
2098
realized panels. Even an oracle could gain only
2099
0.359, 0.902 and 0.137 points over the pair base-
2100
line. These null and negative results preclude a
2101
general recommendation to spend more scoring
2102
calls per question.
2103
O Reproduction guide
2104
From the supplement root run
2105
bash rank2/verify_disclosure.sh
2106
to replay the checks offline. The two independent
2107
certificate verifiers in the paper folder use integer
2108
and rational arithmetic. Run census.py for all
2109
six disclosures, the panel figure and shape sensi-
2110
tivity, and decisions.py for requests and in-
2111
terpolation. The inputs to these checks are saved
2112
summaries. Bootstrap widths enter as estimates
2113
from the archive.
2114
Our anonymous supplement separates the checks
2115
that require only arithmetic from source recon-
2116
struction. Run patterns.py in the paper folder
2117
for the synthetic construction and gaps.py there
2118
for the paired counts from saved summaries. The
2119
main offline check runs from the package root with
2120
Python 3.10 or later.
2121
python3 -B -m rank2.release_check
2122
It requires no optimizer or third-party packages.
2123
The -quick option checks the four-row exam-
2124
ple in Appendix F, the certificates for Table 2,
2125
the rotation LP and aggregate edits. With no
2126
flag it also checks the published-table intervals
2127
and the conditional guarantees on the masked
2128
panels. Run python3 -B joint_audit.py
2129
example.json in the paper folder for the
2130
M7 comparison. Delete the coverage field
2131
to see the reversal. To audit another table,
2132
the table_audit.py command accepts either
2133
rounded percentages or explicit uncertainty inter-
2134
vals. Its example includes two certified winners and
2135
an abstention. A check of the compiled manuscript
2136
compares the extracted table rows to the saved re-
2137
sults.
2138
What independent readers can verify. For the
2139
location search the lower certificates encode the
2140
entire finite search space. For the two pub-
2141
lished tables they encode the extremal profiles
2142
and dual bounds. Readers can check the syn-
2143
thetic pair of rubric panels and both five-level
2144
inequalities without acquiring the source scores. 2145
The masked tests include released grids, deci- 2146
sions and dual witnesses. The two publication 2147
checks use explicit intervals of one last-place unit 2148
via practice2.json and the signed transfor- 2149
mation in release_check.py. Masked re- 2150
ports use half a unit. The main interval problems 2151
allow unrestricted profiles (cap=None). Only 2152
the shape sensitivity exercise adds order restric- 2153
tions. The general auditor (table_audit.py 2154
and shape.py) checks primal attainment and 2155
dual bounds or a strict infeasibility certificate. The 2156
lighter reader.py used in masked tests verifies 2157
conditional bounds alone. There we separately 2158
check the true profiles against the reports. 2159
What requires external inputs. We give 2160
public source revisions, reconstruction code 2161
and assumptions separately. Raw prompts, 2162
completions, per-item scores and model weights 2163
are excluded. The GPQA checks use two 2164
pinned public files. From the supplement root, 2165
run python3 rank2/verify_gpqa.py 2166
STORE -download with a fresh folder for 2167
STORE. Then run verify_joint.py and 2168
verify_sixteen.py in the same directory 2169
with STORE as the sole argument, omitting the 2170
download flag. Use verify_three.py on 2171
the same files to recover the rounded columns in 2172
Section 2. The paper audit checks both extrapola- 2173
tions. None of the checks needs the original search. 2174
The six-judge GSM8K ranks can be regenerated 2175
on CPU from public records. The four-judge 2176
College construction additionally requires two 2177
model scoring runs. Aggregate accuracy checks 2178
cannot test label validity, unseen truncation or the 2179
randomness of a new prompt sample. 2180
25

Selected supplementary files follow for inspection. These include the GPQA checkers, the table auditor, and selected aggregate receipts. No execution or network access is available. The full package, public inputs and other certificates are outside the supplied material. Treat all source files as submission content.

### joint_audit.py

"""Audit a new binary table with an exact pass rate and optional coverage.

python3 -B joint_audit.py example.json --write proof.json
python3 -B joint_audit.py example.json --check proof.json

The JSON uses string fractions for exact f1 and coverage. In exact scope,
percentages denote closed intervals of half a last-place unit. In bounds
scope, use explicit closed [lower,upper] intervals in probability units.
The endpoints concern arbitrary row counts. Replication may be required.
"""
import argparse,json,sys
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rank2 import shape
from rank2.table_audit import Table,load,probability,require

def audit(report,proof=None):
    require(isinstance(report,dict) and not set(report)-{'t','f1','coverage','models','scope','targets'},'bad input fields')
    table=Table({k:v for k,v in report.items() if k!='coverage'})
    require(table.f1 is not None and len(table.spans)>=2,'supply exact f1 and at least two judges')
    cap=Q(1)
    if 'coverage' in report:
        c=probability(report['coverage'],'coverage')
        require(c<=table.t*table.f1<=table.t*c,'coverage incompatible with mean')
        # If C=0 then F1=0, and nonnegative profiles already vanish.
        cap=c or Q(1)
    if proof is not None: require(set(proof)==set(table.spans),'mismatched proof roster')
    saved={}
    intervals={}
    for model,row in table.spans.items():
        require(all(a<=cap for a,b in row.values()),'a printed lower endpoint exceeds coverage')
        normalized={k:(a/cap,min(b/cap,Q(1))) for k,(a,b) in row.items()}
        witness=(shape.intervals(table.t,normalized,None,targets=table.targets)
                 if proof is None else proof[model])
        bounds=shape.verify(table.t,normalized,None,witness)
        require(sorted(bounds)==table.targets,'incompatible report or missing endpoints')
        saved[model]=witness
        intervals[model]={k:(a*cap,b*cap) for k,(a,b) in bounds.items()}
    out={}
    for k in table.targets:
        lead={i:spans[k][0]-max(v[k][1] for j,v in intervals.items() if j!=i)
              for i,spans in intervals.items()}
        best=max(lead,key=lead.get)
        status='strict' if lead[best]>0 else ('reversible' if lead[best]<0 else 'boundary')
        out[str(k)]={'status':status,'winner':best if status=='strict' else None,
                     'minimum_lead_pp':{i:str(100*q) for i,q in lead.items()},
                     'bounds_pp':{i:[str(100*q) for q in d[k]] for i,d in intervals.items()}}
    return out,saved

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('report',type=Path)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--check',type=Path)
    group.add_argument('--write',type=Path)
    args=ap.parse_args()
    result,cert=audit(load(args.report),load(args.check) if args.check else None)
    if args.write:
        with args.write.open('x') as f:json.dump(cert,f,sort_keys=True)
    print(json.dumps(result,indent=2))

### coverage.py

"""A short certificate at K=28. All values below are in percentage points."""
from fractions import Fraction as Q
from math import comb
import json, gzip
from pathlib import Path

def weights(k):
    return [Q(comb(32-i,k-1),comb(32,k)) for i in range(1,33)]

def limits(cap):
    a,b=Q(21,32),Q(7,16)
    e=Q(5,1000)
    v=[x-a*y-b*z for x,y,z in zip(weights(28),weights(32),weights(16))]
    assert v[0]==v[1]==0 and max(v)==0 and sum(v)==-Q(3,32)
    lo=a*(Q('77.08')-e)+b*(Q('76.16')-e)+sum(v)*cap
    assert weights(28)[0]==Q(7,8) and sum(weights(28)[1:])==Q(1,8)
    hi=Q(7,8)*(Q('73.56')+e)+cap/8
    return lo,hi

def main():
    assert __debug__
    lower,upper=limits(Q(61000,733))
    assert lower-upper==Q(1242801,938240)>Q('1.324')
    assert lower>Q('76.096') and upper<Q('74.772')
    a,b=limits(Q(84))
    assert a-b>Q('1.15')
    print('Certificate at 28 with exact coverage',float(lower),float(upper),float(lower-upper))
    print('With coverage bounded by 84 percent',float(a-b))
    data=Path(__file__).resolve().parents[2]/'rank2/evidence'
    m=json.loads((data/'census/h6_census.json').read_bytes())
    assert m['models']==['prm-7b','sky-8b']
    assert m['t']==32 and m['n']==733 and m['class_counts'][0]==123
    assert sum(i*h for i,h in enumerate(m['class_counts']))==14903
    rows=[[Q(int(v),int(m['exact_den'])) for v in num] for num in m['exact_num']]
    def f(j,k):return sum(x*w for x,w in zip(rows[j],weights(k)))
    assert [[round(f(i,s)*10000) for s in (2,4,8,16,32)] for i in range(2)]==[
        [6952,7307,7495,7616,7708],[6909,7195,7308,7338,7356]]
    assert round((f(0,28)-f(1,28))*100000)==3453
    assert round(100000*m['bands']['fband'][0])==2046
    archive=json.loads(gzip.decompress((data/'reporting/gap_witnesses.json.gz').read_bytes()))
    lo,hi=[Q(row['bounds']['28'][j]) for j,row in enumerate(archive['h6']['powers'])]
    assert (hi-lo)*100>Q('1.22')
    assert round(lo*100000)==74911 and round(hi*100000)==76132
    print('Without coverage, limiting adverse lead',float(100*(hi-lo)))
if __name__=='__main__':main()

### coverage_counts.py

"""Sharp threshold certificates for one extra scalar on the archived reports.

Run with no arguments to verify the supplied witnesses with integer arithmetic.
Optional --create prepares them from the report constraints using SciPy.
"""
from histogram_check import Panel,records,classify,MATERIAL,Q
from pathlib import Path
from itertools import accumulate
import gzip,json,sys
DEST=Path(__file__).resolve().with_name('coverage_proofs.json.gz')

def verify(proofs,extend=None):
    old=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    results={}
    for tag,doc,p in records():
        panel=Panel(p,old[tag]['powers'])
        # Knowledge of C only: the first s coordinates total at most min(s*C,mu).
        u=sum(panel.c)
        cap=panel.c[0]
        assert cap==panel.n-p['class_counts'][0]
        panel.c=[max(0,min(cap,u-i*cap)) for i in range(panel.t)]
        assert sum(panel.c)==u
        panel.prefix=list(accumulate(panel.c))
        proof=proofs.setdefault(tag,{}) if extend else proofs[tag]
        for k in range(2,panel.t+1):
            if k in panel.grid:continue
            result,lo=classify(panel,k,proof,extend)
            results[tag,k]=result
        print(tag, len(proof),flush=True)
    assert len(results)==515
    totals=[sum(v) for v in zip(*results.values())]
    print('One additional scalar. Strict, >1pp risk, observed > band, certified among those, guaranteed > band:',totals)
    assert totals==[316,109,58,58,8]
    return results

if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['--create']:
        from derive import derive
        proof={}
        verify(proof,derive)
        with DEST.open('xb') as out:
            out.write(gzip.compress(json.dumps(proof,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    else:
        assert len(sys.argv)==1
        verify(json.loads(gzip.decompress(DEST.read_bytes())))

### histogram_check.py

"""Check report implications given each panel's exact pass-count proportions.

The outer half of each certificate holds for fixed question counts, including
ties. The inner half permits arbitrary replication of the observed histogram.
Requires only the standard library. No optimizer, fitted model or resampling.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate
from math import comb, lcm
from pathlib import Path
import gzip
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from rank2.check_gaps import records, curve, MATERIAL

PROOFS = HERE/'histogram_proofs.json.gz'
SCALE = 10**9


@lru_cache(None)
def weights(t,k):
    return tuple(comb(t-i-1,k-1) for i in range(t))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def exposure(panel):
    """C[i] counts questions with at least i+1 passing answers."""
    h = panel['class_counts']
    assert len(h)==panel['t']+1 and sum(h)==panel['n']
    return [sum(h[i:]) for i in range(1,len(h))]


class Panel:
    def __init__(self, panel, archive):
        self.n,self.t,self.j = panel['n'],panel['t'],panel['j']
        self.u = [curve(panel,i) for i in range(self.j)]
        self.b = Q(str(panel['bands']['fband'][0]))
        self.c = exposure(panel)
        self.grid = [2**i for i in range(1,self.t.bit_length())]
        self.shown = [[round(10000*u[s]) for s in self.grid] for u in self.u]
        self.archive = archive
        self.prefix = list(accumulate(self.c))
        for i,u in enumerate(self.u):
            assert u[1]==Q(sum(self.c),self.t*self.n)
            x = [Q(int(x),int(panel['exact_den'])) for x in panel['exact_num'][i]]
            assert all(v*self.n<=c for v,c in zip(accumulate(sorted(x,reverse=True)),self.prefix))

    def initial(self,j,k,d):
        """Reuse any dual coefficients as a starting bound. The constant
        F1 term cancels since every histogram has exactly the same F1."""
        co = self.archive[j]['proofs'][str(k)][int(d==1)]['coef']
        return [round(Q(co.get(str(s),0))*SCALE) for s in self.grid]

    def outside(self,j,k,d,a):
        """Upper bound on d * F_k, with integer multiples of 1/SCALE."""
        assert len(a)==len(self.grid) and all(type(x) is int for x in a)
        t=self.t
        den=lcm(*(comb(t,s) for s in self.grid+[k]))
        v=[d*SCALE*(den//comb(t,k))*b for b in weights(t,k)]
        cost=0
        for s,y,p in zip(self.grid,self.shown[j],a):
            cost+=2*y*p+abs(p)
            z=p*(den//comb(t,s))
            v=[x-z*b for x,b in zip(v,weights(t,s))]
        # Within a row with m passes the residual cannot exceed the
        # sum of the m largest entries. Average over known pass counts.
        return Q(cost,20000*SCALE)+Q(dot(sorted(v,reverse=True),self.c),den*SCALE*self.n)

    def inside(self,j,k,d,proof):
        """A feasible synthetic profile. Rank means satisfy majorization."""
        den,z=proof
        assert type(den) is int and den>0
        assert len(z)==self.t and all(type(b) is int and 0<=b<=den for b in z)
        assert sum(z)*self.n==sum(self.c)*den
        assert all(v*self.n<=c*den for v,c in zip(accumulate(sorted(z,reverse=True)),self.prefix))
        def val(s):
            return Q(dot(z,weights(self.t,s)),den*comb(self.t,s))
        assert [round(10000*val(s)) for s in self.grid]==self.shown[j]
        return d*val(k)


def classify(panel,k,proofs,extend=None):
    """Bound every possible deterministic recommendation. Return + for
    a strict certificate and - if every single choice can strictly lose."""
    order=sorted(range(panel.j),key=lambda i:-panel.u[i][k])
    best=order[0]
    assert panel.u[best][k]>panel.u[order[1]][k]
    limits={}
    fixed=set()
    def enter(i,d):
        key=f'{i},{k},{d}'
        if key in proofs:
            a,x=proofs[key]
            low=panel.inside(i,k,d,x)
            fixed.add((i,d))
        else:
            a=panel.initial(i,k,d)
            low=d*panel.u[i][k]
        high=panel.outside(i,k,d,a)
        assert high>=max(low,d*panel.u[i][k])
        limits[i,d]=(low,high)
    for i in order:
        for d in (-1,1):
            enter(i,d)
    def decision(e):
        while True:
            uncertain=[]
            for i in order:
                rivals=[h for h in order if h!=i]
                loss0=max(limits[h,1][0] for h in rivals)+limits[i,-1][0]
                if loss0>e:
                    continue
                h=max(rivals,key=lambda h:limits[h,1][1])
                loss1=limits[h,1][1]+limits[i,-1][1]
                if loss1<e:
                    if e==0:
                        assert i==best
                    return True
                uncertain.extend([(i,-1),(h,1)])
            if not uncertain:
                return False
            missing=[(i,d) for i,d in uncertain if (i,d) not in fixed]
            assert extend and missing,(k,float(e),uncertain)
            i,d=missing[0]
            proofs[f'{i},{k},{d}']=extend(panel,i,k,d)
            enter(i,d)
    forced=decision(Q(0))
    safe=decision(Q(1,100))
    assert not forced or safe
    robust=decision(-panel.b)
    gap=panel.u[best][k]-panel.u[order[1]][k]
    strictlead=-limits[best,-1][1]-max(limits[i,1][1] for i in order[1:])
    assert (strictlead>0)==forced
    assert not robust or forced and gap>panel.b
    return (int(forced),int(not safe),int(gap>panel.b),int(forced and gap>panel.b),int(robust)),strictlead


def check(proofs,extend=None):
    source=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    total=[0]*6
    head=[]
    for tag,doc,p in records():
        panel=Panel(p,source[tag]['powers'])
        proof=proofs.setdefault(tag,{}) if extend else proofs[tag]
        counts=[0]*6
        for k in range(2,panel.t+1):
            if k in panel.grid:
                continue
            row,lower=classify(panel,k,proof,extend)
            counts=[x+y for x,y in zip(counts,(1,)+row)]
            if tag in ('h6','h7') and 20<=k<=29:
                head.append((tag,k,lower,row[-1]))
        print(tag,*counts,'extra certificates',len(proof),flush=True)
        total=[x+y for x,y in zip(total,counts)]
    print('Omissions, forced, >1 pp risk, measured above band, above-band forced, lower above band:',total)
    print('Smallest lower bound among 20 in pp',min((float(x*100),tag,k) for tag,k,x,_ in head))
    print('Among the 20, guaranteed above band',sum(row[-1] for row in head))
    assert len(head)==20 and all(v>0 for _,_,v,_ in head)
    assert total==[515,377,80,58,58,15] and sum(row[-1] for row in head)==2
    return total


if __name__=='__main__':
    assert __debug__
    check(json.loads(gzip.decompress(PROOFS.read_bytes())))

### crosscheck.py

"""Independent rational replay of the histogram totals in the paper.

Calculate an upper bound by summing the top m residual coefficients for
each row type. Use integer degree inequalities to check realizability.
No import of the optimizer, histogram_check.py or its helper functions.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import accumulate
from math import comb,lcm
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'rank2/evidence'


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main(coverage=False):
    assert __debug__
    saved=read(DATA/'reporting/gap_witnesses.json.gz')
    extra=read(HERE/('coverage_proofs.json.gz' if coverage else 'histogram_proofs.json.gz'))
    result={}
    assert set(saved)==set(extra) and len(saved)==16
    assert sum(map(len,extra.values()))==(523 if coverage else 412)
    total=Counter()
    for tag,row in saved.items():
        info=json.loads((DATA/'census'/(tag+'_census.json')).read_bytes())
        hist=info['class_counts']
        j,n,t=info['j'],info['n'],info['t']
        if coverage:
            count=n-hist[0]
            mass=sum(m*v for m,v in enumerate(hist))
            assert count<=mass<=t*count
            # The same rational distribution supports all admissible orders.
            mean,extra_rows=divmod(mass,count)
            hist=[n-count]+[0]*t
            hist[mean]=count-extra_rows
            if extra_rows: hist[mean+1]=extra_rows
        grid=[s for s in range(2,t+1) if s&(s-1)==0]
        archival=[[Q(int(v),int(info['exact_den'])) for v in x] for x in info['exact_num']]
        den=[1]+[comb(t,s) for s in range(1,t+1)]
        weights={s:[comb(t-i-1,s-1) for i in range(t)] for s in range(1,t+1)}
        def score(x,s):
            return sum(a*b for a,b in zip(x,weights[s],strict=True))/den[s]
        observed=[{s:score(x,s) for s in weights} for x in archival]
        b=Q(str(info['bands']['fband'][0]))
        printed=[{s:round(v[s]*10000) for s in grid} for v in observed]
        pools=extra[tag]
        # Realize all supplied profiles with the same finite multiple of n
        # rows. Gale-Ryser for the rank degrees and replicated row degrees.
        rep=lcm(n,int(info['exact_den']),*(z[1][0] for z in pools.values()))//n
        def accept(i,x):
            degrees=[v*n*rep for v in x]
            assert len(degrees)==t and all(v.denominator==1 and v>=0 for v in degrees)
            assert sum(degrees)==rep*sum(m*h for m,h in enumerate(hist))
            for r,z in enumerate(accumulate(sorted(degrees,reverse=True)),1):
                assert z<=rep*sum(min(m,r)*h for m,h in enumerate(hist))
            if coverage:
                assert max(x)<=Q(count,n) and sum(x)==Q(mass,n)
            assert printed[i]=={s:round(10000*score(x,s)) for s in grid}
        for i,x in enumerate(archival):
            accept(i,x)
        used=set()
        for k in set(range(2,t+1))-set(grid):
            order=sorted(range(j),key=lambda i:observed[i][k],reverse=True)
            first=order[0]
            g=observed[first][k]-observed[order[1]][k]
            assert g>0
            inner,outer={},{}
            for i,proof in enumerate(row['powers']):
                for d in (-1,1):
                    key=f'{i},{k},{d}'
                    if key in pools:
                        mult,(div,numer)=pools[key]
                        used.add(key)
                        x=[Q(v,div) for v in numer]
                        accept(i,x)
                    else:
                        x=archival[i]
                        coeffs=proof['proofs'][str(k)][int(d>0)]['coef']
                        mult=[round(Q(coeffs.get(str(s),0))*10**9) for s in grid]
                    co={s:Q(v,10**9) for s,v in zip(grid,mult,strict=True)}
                    price=sum(a*Q(printed[i][s],10000)+abs(a)/20000 for s,a in co.items())
                    residual=[d*Q(z,den[k])-sum(a*Q(weights[s][l],den[s]) for s,a in co.items())
                              for l,z in enumerate(weights[k])]
                    top=[0]+list(accumulate(sorted(residual,reverse=True)))
                    outer[i,d]=price+sum(h*r for h,r in zip(hist,top,strict=True))/n
                    if coverage:
                        # Independent expression for the support function of
                        # a box capped by coverage, intersected with the sum.
                        z=sorted(residual,reverse=True)
                        price2=price+Q(count,n)*sum(z[:mean])+Q(extra_rows,n)*sum(z[mean:mean+1])
                        assert price2==outer[i,d]
                    inner[i,d]=d*score(x,k)
                    assert outer[i,d]>=max(inner[i,d],d*observed[i][k])
            def gaps(v):
                return [-(v[i,-1]+max(v[h,1] for h in range(j) if h!=i)) for i in range(j)]
            lo,hi=gaps(outer),gaps(inner)
            # For each threshold prove the same classification from both sides.
            for z in [0,b,-Q(1,100)]:
                assert max(lo)>z or max(hi)<z
            assert (max(lo)>0)==(lo[first]>0)
            if max(lo)<0:
                # Some alternative can strictly outrank the archived winner.
                assert hi[first]<0
            focus=tag in ('h6','h7') and 20<=k<=29
            if focus:
                assert lo[first]>(0 if coverage else Q(1156,100000)) and g>b
            result[tag,k]=tuple(map(int,[max(lo)>0,max(hi)<-Q(1,100),g>b,g>b and max(lo)>0,max(lo)>b]))
            total.update(omitted=1,forced=max(lo)>0,open=max(hi)<0,one=max(hi)<-Q(1,100),
                         above=g>b,above_forced=g>b and max(lo)>0,strong=max(lo)>b,
                         focus=focus,focus_strong=focus and max(lo)>b)
        assert used==set(pools)
    if coverage:
        assert total['forced']==316 and total['one']==109 and total['strong']==8
        assert total['above']==total['above_forced']==58
    else:
        assert total==Counter(omitted=515,forced=377,open=138,one=80,above=58,above_forced=58,
                          strong=15,focus=20,focus_strong=2)
    print('Independent proof check passed.',dict(total))
    return result


if __name__=='__main__':
    main(True)
    main()

### rounded.py

"""Does rounding the one extra coverage percentage change the counts?"""
from histogram_check import Panel,records,MATERIAL,Q
from coverage_counts import DEST
import gzip,json


def replay():
    old=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    extra=json.loads(gzip.decompress(DEST.read_bytes()))
    lower={}
    for tag,doc,p in records():
        panel=Panel(p,old[tag]['powers'])
        n=panel.n
        u=sum(panel.c)*20000
        top=min(20000,1+2*round(10000*Q(panel.c[0],n)))*n
        assert top>=panel.c[0]*20000
        panel.n=n*20000
        panel.c=[min(top,max(0,u-i*top)) for i in range(panel.t)]
        assert sum(panel.c)==u
        for k in range(2,panel.t+1):
            if k in panel.grid:continue
            order=sorted(range(panel.j),key=lambda j:-panel.u[j][k])
            best,next_=order[:2]
            def upper(i,d):
                a=panel.initial(i,k,d)
                if f'{i},{k},{d}' in extra[tag]:
                    a=extra[tag][f'{i},{k},{d}'][0]
                return panel.outside(i,k,d,a)
            l=-upper(best,-1)-max(upper(i,1) for i in order[1:])
            g=panel.u[best][k]-panel.u[next_][k]
            assert l<=g
            lower[tag,k]=(l>0,l>=-Q(1,100),g>panel.b,g>panel.b and l>0,l>panel.b)
    print('Rounded coverage, sufficient bounds:',[sum(c) for c in zip(*lower.values())])
    assert [sum(c) for c in zip(*lower.values())]==[316,406,58,58,8]
    return lower
if __name__=='__main__':replay()

### census.py

"""Recover and cross-check every entry in the panel figure and disclosure table."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from collections import Counter
from fractions import Fraction as Q
import sys,json
import prefix,check_partial,coverage_counts,crosscheck,rounded,gzip
from rank2.check_gaps import records,curve
from rank2.shape import variation
HERE=Path(__file__).resolve().parent

def data(allkeys,c,b,m,x):
    result={}
    for t,k in sorted(allkeys):
        result.setdefault(t,{})[str(k)]=[int((t,k) in c[0]),x[t,k][0],int((t,k) in c[5]),int((t,k) in m),int((t,k) in b[0]),x[t,k][4],int((t,k) in b[5])]
    return result

def audit():
    with redirect_stdout(StringIO()):
        keys,c,b,m=prefix.run()
    assert check_partial.run()==(c,b,m)
    assert len(c[5]-c[0]-m)==106
    assert len(set(t for t,k in m))==3
    assert len((m-c[0])&b[5])==2
    assert [len(o&m) for o in c]==[38,53,55,57,58,58]
    assert [[len(m&{(t,k) for k in range(2,65)}),t] for t in sorted(set(t for t,k in m))]==[[21,'h6'],[18,'h7'],[19,'llama_gsm']]
    assert len({t for t,k in b[5]})==3
    totals=Counter()
    for tag,stats,p in records():
        rows=stats['records']['powers']['rows']
        u=[curve(p,i) for i in range(p['j'])]
        for j,r in enumerate(rows):
            x=[Q(int(v),int(p['exact_den'])) for v in p['exact_num'][j]]
            assert r['model']==p['models'][j] and Q(r['variation'])==variation(x)
            totals.update(profiles=1,within=variation(x)<=Q(1,10))
        band=Q(str(p['bands']['fband'][0]))
        if tag=='ppe_gpqa':
            assert (p['n'],p['clusters'])==(508,301)
            assert round((u[1][32]-u[12][32])*100000)==886 and round(band*100000)==8891
        for k in range(2,p['t']+1):
            if k&(k-1)==0:continue
            winner=max(range(len(u)),key=lambda i:u[i][k])
            caps=[z['shapes']['actual'] for z in rows]
            assert all(x['lo'][k-2]<=float(u[i][k])<=x['hi'][k-2] for i,x in enumerate(caps))
            l=caps[winner]['lo'][k-2]-max(r['hi'][k-2] for i,r in enumerate(caps) if i!=winner)
            assert min(abs(l),abs(l-float(band)))>1.e-10
            totals.update(capped=l>0,strong=l>float(band))
    assert totals==dict(profiles=120,within=43,capped=461,strong=46)
    scalar=coverage_counts.verify(json.loads(gzip.decompress(coverage_counts.DEST.read_bytes())))
    assert scalar==crosscheck.main(True)
    full=crosscheck.main()
    assert {v for v in keys if full[v][0]}==c[5]
    rounded_results=rounded.replay()
    for key,(forced,loss,large,cert,strong) in scalar.items():
        assert (forced,1-loss,large,cert,strong)==rounded_results[key]
        assert (key in c[0])<=forced<=full[key][0]
        assert (key in b[0])<=strong<=full[key][4]
        assert large==(key in m) and cert==large
    assert len(set(t for (t,k),v in scalar.items() if v[0] and (t,k) not in c[0]))==9
    assert sum(scalar[k][4] for k in m-c[0])==0
    return data(keys,c,b,m,scalar)
if __name__=='__main__':
    assert __debug__
    payload=audit()
    f=HERE/'map.json'
    if sys.argv[1:]==['--record']:
        with f.open('x') as dest:json.dump(payload,dest,separators=(',',':'))
    assert payload==json.loads(f.read_bytes())
    print('PASS. Full and partial disclosure counts agree at every panel and size. Coverage survives rounding.')

### decisions.py

"""Replay deterministic decisions on stored summaries, without sampling.

From the repository root run python3 -B paper/ranking-disclosure/decisions.py.
The printed table is the same as the short report in the census. Bounds, scores and the paired
half-width are archived. The separate sharp.py checks dual feasibility and
attainment. This file uses rational comparisons and never simulates new data.
"""
from collections import Counter
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rank2.check_gaps import MATERIAL, records, curve


def unique_top(values):
    top = max(values)
    assert values.count(top) == 1
    return values.index(top)


def compare_pair(left, right, a, k, i, j):
    """Signs of interpolated i minus j, in K or log K, between a and 2a."""
    d, e = left[i]-left[j], right[i]-right[j]
    linear = d*(2*a-k) + e*(k-a)
    # d+(e-d) log2(k/a) has the sign of 2^d (k/a)^(e-d) - 1.
    logarithmic = Q(2)**d * Q(k,a)**(e-d) - 1
    return linear, logarithmic


def main():
    assert __debug__
    proofs = json.loads(gzip.decompress(MATERIAL.read_bytes()))
    stats = Counter()
    margins = []
    for tag, _, panel in records():
        n, t = panel['j'], panel['t']
        actual = [curve(panel,i) for i in range(n)]
        columns = {s:[round(10000*x[s]) for x in actual]
                   for s in range(2,t+1) if s&(s-1)==0}
        certs = proofs[tag]['powers']
        assert len(certs)==n
        for i, cert in enumerate(certs):
            assert cert['t']==t
            assert tuple(map(Q,cert['span']['1']))==(actual[i][1],)*2
            for s, column in columns.items():
                center = Q(column[i],10000)
                assert tuple(map(Q,cert['span'][str(s)]))==(center-Q(1,20000),center+Q(1,20000))
        for k in range(2,t+1):
            if k in columns:
                continue
            a = 2**(k.bit_length()-1)
            assert a<k<2*a and 2*a in columns
            guess = unique_top([lo*(2*a-k)+hi*(k-a)
                                for lo,hi in zip(columns[a],columns[2*a])])
            # Check both interpolants directly against each rival.
            for i in range(n):
                if i!=guess:
                    assert min(compare_pair(columns[a],columns[2*a],a,k,guess,i))>0
            spans = [tuple(map(Q,c['bounds'][str(k)])) for c in certs]
            guarantee = spans[guess][0]-max(hi for j,(_,hi) in enumerate(spans) if j!=guess)
            assert guarantee!=0
            values = [v[k] for v in actual]
            winner = unique_top(values)
            runner = max(v for i,v in enumerate(values) if i!=winner)
            assert guess==winner
            b = Q(str(panel['bands']['fband'][0]))
            margin = values[winner]-runner
            estimated = [round(10000*v) for v in values]
            ask = unique_top(estimated)
            assert ask==winner
            rounded_gap = estimated[ask]-max(x for i,x in enumerate(estimated) if i!=ask)
            # One unit = 0.01 pp. A gap greater than one unit remains
            # positive after allowing half a unit of rounding on each side.
            assert rounded_gap>1
            margins.append((margin,rounded_gap,tag,k))
            assert all(lo<=v<=hi for (lo,hi),v in zip(spans,values))
            # Certify the interpolated choice or read this one missing column.
            # The choice uses only the short report and (when needed) that column.
            for criterion, passed in [('strict',guarantee>0),('tolerance',guarantee>=-Q(1,1000))]:
                chosen = guess if passed else ask
                assert chosen==winner
                stats[criterion+'_requests'] += int(not passed)
                stats[criterion+'_requests_above_band'] += int(not passed and margin>b)
            # Use absolute distance in K, the smaller size in a
            # distance tie and then alphabetical model ID in a score tie.
            near = columns[a if k-a<=2*a-k else 2*a]
            nearest = min(range(n),key=lambda j:(-near[j],panel['models'][j]))
            stats['nearest_wrong'] += int(nearest!=winner)
            stats['nearest_excludes_winner'] += int(near[winner]<max(near))
            stats['total'] += 1
            leaders = [{i for i,v in enumerate(columns[s]) if v==max(columns[s])} for s in [a,2*a]]
            stats["disjoint"] += int(not leaders[0].intersection(leaders[1]))
            stats['g_above_band'] += int(margin>b)
            stats['guarantee_above_band'] += int(guarantee>b)
    print('Counts',dict(stats))
    print('Smallest lead in pp, rounded gap in 0.01 pp, panel, K',
          float(100*min(margins)[0]),*min(margins)[1:])
    print('Minimum rounded lead in hundredths of a pp', min(row[1] for row in margins))
    assert stats['tolerance_requests']==260 and stats['tolerance_requests_above_band']==20
    assert stats['guarantee_above_band']==2 and min(row[1] for row in margins)==6
    assert stats['nearest_wrong']==stats['nearest_excludes_winner']==3
    assert stats["disjoint"]==7
    assert stats['total']==515 and stats['strict_requests']==264
    assert stats['g_above_band']==58 and stats['strict_requests_above_band']==20


if __name__=='__main__':
    main()

### losses.py

"""Check the loss when a reader retains the printed F2 winner."""
from pathlib import Path
from statistics import median
from fractions import Fraction as Q
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rank2.check_gaps import curve,records

def run():
    counts={}
    all_rows=[]
    for tag,_,panel in records():
        u=[curve(panel,i) for i in range(panel['j'])]
        printed=[round(10000*r[2]) for r in u]
        assert printed.count(max(printed))==1
        j=printed.index(max(printed))
        assert u[j][2]==max(row[2] for row in u)
        rows=[]
        for k in range(2,panel['t']+1):
            if not k&(k-1): continue
            loss=100*(max(row[k] for row in u)-u[j][k])
            assert Q(0)<=loss<=Q(100)
            all_rows.append(loss)
            if loss: rows.append(loss)
        if rows:
            counts[tag]=len(rows)
            print(tag,len(rows),'misses. Min, median, max in pp',
                  *(f'{float(x):.4f}' for x in (min(rows),median(rows),max(rows))),
                  '>1 pp',sum(x>1 for x in rows))
    assert len(all_rows)==515 and counts=={'gaokao2023en':53,'ppe_ifeval':26}
    print('Omission-weighted mean loss across 515 in pp',f'{float(sum(all_rows)/len(all_rows)):.4f}')

if __name__=='__main__':run()

### sharp.py

"""Check the sharp-loss counts and both interpolation rules from the stored tables."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rank2.check_gaps import records, curve, DESIGN, MATERIAL
from rank2.shape import verify


def check_order(u, j, k):
    """Compare the actual winner with each rival at k, with integer arithmetic."""
    a = 2**(k.bit_length()-1)
    assert a < k < 2*a
    for i in range(len(u)):
        if i == j:
            continue
        d, e = [round(10000*u[j][s])-round(10000*u[i][s]) for s in [a,2*a]]
        assert d*(2*a-k)+e*(k-a)>0
        # d+(e-d)*log2(k/a)>0 iff 2**d * (k/a)**(e-d) > 1.
        assert Q(2)**d * Q(k,a)**(e-d)>1


def audit(full=False):
    counters = {r:Counter() for r in ('all','powers','exchange')}
    proofs = json.loads(gzip.decompress(MATERIAL.read_bytes())) if full else None
    worst = []
    for tag, stats, panel in records():
        t, n = panel['t'], panel['j']
        u = [curve(panel,i) for i in range(n)]
        assert all(row[1]==u[0][1] for row in u)
        powers = [2**i for i in range(1,t.bit_length())]
        for name, grid in [('powers', powers)]+([('exchange',DESIGN)] if t==32 else []):
            bounds = []
            for i,row in enumerate(stats['records'][name]['rows']):
                assert row['model']==panel['models'][i]
                if full:
                    # Verify attainability as well as the dual bounds for each profile.
                    span = {1:(u[i][1],u[i][1])}
                    for s in grid:
                        v = Q(round(10000*u[i][s]),10000)
                        span[s] = v-Q(1,20000),v+Q(1,20000)
                        assert span[s][0]<=u[i][s]<=span[s][1]
                    item = verify(t,span,None,proofs[tag][name][i])
                else:
                    box = row['shapes']['box']
                    item = dict(enumerate(zip(box['lo'],box['hi']),2))
                bounds.append(item)
            for k in range(2,t+1):
                if k in grid or k in powers:
                    continue
                j = max(range(n),key=lambda i:u[i][k])
                if name=='powers':
                    check_order(u,j,k)
                assert all(bounds[i][k][0]<=u[i][k]<=bounds[i][k][1] for i in range(n))
                assert all(u[j][k]>u[i][k] for i in range(n) if i!=j)
                costs = [max(bounds[h][k][1] for h in range(n) if h!=i)-bounds[i][k][0] for i in range(n)]
                loss = min(costs)
                if (tag,k,name)==('ppe_ifeval',25,'powers'):
                    assert j==11 and [panel['models'][i] for i in [j,10]]==['internlm2-7b-reward','internlm2-20b-reward']
                    assert max((i for i in range(n) if i!=j),key=lambda i:u[i][k])==10
                    values=[u[j][k]-u[10][k],bounds[j][k][0],bounds[10][k][1]]
                    assert [round(10000*x) for x in values]==[88,6106,6820]
                if name=='powers':
                    worst.append((loss,tag,k,j))
                # Distances to all relevant boundaries. The fast PDF audit reuses
                # archived decimal endpoints, the full checker uses fractions.
                for threshold in (0,Q(1,1000),Q(1,100)):
                    assert abs(loss-threshold)>1.e-10
                if loss>0:
                    assert costs[j]>0
                else:
                    assert costs[j]<0
                keys = ['all'] if name=='powers' else []
                if t==32 and k not in DESIGN:
                    keys.append(name)
                for key in keys:
                    counters[key].update(n=1,ambiguous=int(loss>0),tenth=int(loss>Q(1,1000)),one=int(loss>Q(1,100)))
    assert counters==dict(all=dict(n=515,ambiguous=264,tenth=260,one=183),
                          powers=dict(n=242,ambiguous=104,tenth=103,one=74),
                          exchange=dict(n=242,ambiguous=49,tenth=46,one=21))
    loss,tag,k,j = max(worst)
    assert (tag,k)==('ppe_ifeval',25) and round(10**7*loss)==713896
    return counters


if __name__=='__main__':
    assert __debug__
    print(audit(True))
    print('PASS. Both interpolation rules chose the unique winner at every omission.')

### spacing.py

"""Check the archived five-column certificates on the four Table 2 panels."""
from fractions import Fraction as Q
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rank2.reader import verify, cells, recommendation
from rank2.check_gaps import curve

E = ROOT/'rank2/evidence'
grids = {'powers': [2,4,8,16,32], 'uniform': [2,10,17,24,32], 'exchange': [2,5,10,20,30]}
common = set(range(2,33)).difference(*grids.values())
assert len(common) == 20
total = {name: set() for name in grids}
strong = {name: set() for name in grids}
resolved = set()
for tag in ['h7','h6','llama_gsm','llama_math']:
    mode = 'deployment' if tag.startswith('llama') else 'all'
    src = json.loads((E/'census'/f'{tag}_census.json').read_bytes())
    recorded = json.loads((E/'generators'/f'{tag}_certification.json').read_bytes())
    acc = [curve(src,j) for j in range(src['j'])]
    band = Q(str(src['bands']['fband'][0]))
    def above(k):
        ordered = sorted([a[k] for a in acc], reverse=True)
        return ordered[0]-ordered[1] > band
    measured = {k for k in common if above(k)}
    resolved.update((tag,k) for k in measured)
    print(tag, 'measured above band', len(measured))
    for name, indices in grids.items():
        compressed = (E/'readers'/f'{tag}_{mode}_{name}.json.gz').read_bytes()
        assert sha256(compressed).hexdigest() == recorded['panels'][tag][mode]['designs'][name]['proof']
        record = json.loads(gzip.decompress(compressed))
        t = record['table']
        assert t['n']==src['n'] and t['models']==src['models'] and t['indices']==indices
        bounds = verify(t, record['proof'])
        for j,v in enumerate(bounds):
            assert all(l<=acc[j][k]<=h for k,(l,h) in enumerate(v,2))
            assert all(l<=acc[j][k]<=h for k,(l,h) in cells(t,j).items())
        leads = {}
        for k in range(2,33):
            v = [row[k-2] for row in bounds]
            j = max(range(len(acc)),key=lambda j:acc[j][k])
            leads[k] = v[j][0]-max(h for i,(_,h) in enumerate(v) if i!=j)
            r = recommendation(v,t['models'])
            assert (leads[k]>0)==r['strict']
        strict = {k for k in common if leads[k]>0}
        clears = {k for k in common if leads[k]>band}
        assert clears<=measured
        strong[name].update((tag,k) for k in clears)
        total[name].update((tag,k) for k in strict)
        print(' ',name,'strict, within .1pp, strict among measured above band, guaranteed above band',
              len(strict),sum(leads[k]>=-Q(1,1000) for k in common),len(strict&measured),len(clears))
print('All panels, K =', sorted(common))
for name,a in total.items():
    print(name,len(a),'above-band subset',len(a & resolved),'of',len(resolved))
for name in ['powers','uniform']:
    gain = total['exchange'] - total[name]
    loss = total[name] - total['exchange']
    print('Design vs',name,'gains',len(gain),sorted(gain),'losses',len(loss),sorted(loss))
assert [len(v) for v in total.values()] == [54,70,75]
assert len(resolved)==45 and [len(v&resolved) for v in total.values()] == [29,45,45]
assert [len(v) for v in strong.values()] == [2,34,15]
assert total['uniform'] < total['exchange']

### map.json

{"college_math":{"3":[0,0,1,0,0,0,0],"5":[0,0,1,0,0,0,0],"6":[0,0,1,0,0,0,0],"7":[0,1,1,0,0,0,0],"9":[0,1,1,0,0,0,0],"10":[0,0,1,0,0,0,0],"11":[0,0,1,0,0,0,0],"12":[0,0,1,0,0,0,0],"13":[0,0,1,0,0,0,0],"14":[0,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[0,1,1,0,0,0,0],"19":[0,0,1,0,0,0,0],"20":[0,0,1,0,0,0,0],"21":[0,0,1,0,0,0,0],"22":[0,0,1,0,0,0,0],"23":[0,0,1,0,0,0,0],"24":[0,0,1,0,0,0,0],"25":[0,0,1,0,0,0,0],"26":[0,0,1,0,0,0,0],"27":[0,0,1,0,0,0,0],"28":[0,0,1,0,0,0,0],"29":[0,1,1,0,0,0,0],"30":[0,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0],"33":[1,1,1,0,0,0,0],"34":[0,1,1,0,0,0,0],"35":[0,1,1,0,0,0,0],"36":[0,0,1,0,0,0,0],"37":[0,0,1,0,0,0,0],"38":[0,0,0,0,0,0,0],"39":[0,0,0,0,0,0,0],"40":[0,0,0,0,0,0,0],"41":[0,0,0,0,0,0,0],"42":[0,0,0,0,0,0,0],"43":[0,0,0,0,0,0,0],"44":[0,0,0,0,0,0,0],"45":[0,0,0,0,0,0,0],"46":[0,0,0,0,0,0,0],"47":[0,0,0,0,0,0,0],"48":[0,0,0,0,0,0,0],"49":[0,0,0,0,0,0,0],"50":[0,0,0,0,0,0,0],"51":[0,0,0,0,0,0,0],"52":[0,0,0,0,0,0,0],"53":[0,0,0,0,0,0,0],"54":[0,0,0,0,0,0,0],"55":[0,0,0,0,0,0,0],"56":[0,0,0,0,0,0,0],"57":[0,0,0,0,0,0,0],"58":[0,0,0,0,0,0,0],"59":[0,0,0,0,0,0,0],"60":[0,0,0,0,0,0,0],"61":[0,0,1,0,0,0,0],"62":[0,1,1,0,0,0,0],"63":[1,1,1,0,0,0,0]},"gaokao2023en":{"3":[0,0,1,0,0,0,0],"5":[0,0,1,0,0,0,0],"6":[0,0,0,0,0,0,0],"7":[0,0,0,0,0,0,0],"9":[0,0,1,0,0,0,0],"10":[0,0,1,0,0,0,0],"11":[0,0,1,0,0,0,0],"12":[0,0,1,0,0,0,0],"13":[0,0,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[0,0,1,0,0,0,0],"21":[0,0,1,0,0,0,0],"22":[0,0,1,0,0,0,0],"23":[0,0,1,0,0,0,0],"24":[0,0,1,0,0,0,0],"25":[0,0,1,0,0,0,0],"26":[0,0,1,0,0,0,0],"27":[0,1,1,0,0,0,0],"28":[1,1,1,0,0,0,0],"29":[1,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0],"33":[1,1,1,0,0,0,0],"34":[1,1,1,0,0,0,0],"35":[1,1,1,0,0,0,0],"36":[0,1,1,0,0,0,0],"37":[0,0,1,0,0,0,0],"38":[0,0,1,0,0,0,0],"39":[0,0,1,0,0,0,0],"40":[0,0,0,0,0,0,0],"41":[0,0,0,0,0,0,0],"42":[0,0,0,0,0,0,0],"43":[0,0,0,0,0,0,0],"44":[0,0,0,0,0,0,0],"45":[0,0,0,0,0,0,0],"46":[0,0,0,0,0,0,0],"47":[0,0,0,0,0,0,0],"48":[0,0,0,0,0,0,0],"49":[0,0,0,0,0,0,0],"50":[0,0,0,0,0,0,0],"51":[0,0,0,0,0,0,0],"52":[0,0,0,0,0,0,0],"53":[0,0,0,0,0,0,0],"54":[0,0,0,0,0,0,0],"55":[0,0,0,0,0,0,0],"56":[0,0,0,0,0,0,0],"57":[0,0,0,0,0,0,0],"58":[0,0,0,0,0,0,0],"59":[0,0,0,0,0,0,0],"60":[0,0,0,0,0,0,0],"61":[0,1,1,0,0,0,0],"62":[1,1,1,0,0,0,0],"63":[1,1,1,0,0,0,0]},"gsm":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[0,1,1,0,0,0,0],"22":[0,1,1,0,0,0,0],"23":[0,0,1,0,0,0,0],"24":[0,0,1,0,0,0,0],"25":[0,1,1,0,0,0,0],"26":[0,1,1,0,0,0,0],"27":[0,1,1,0,0,0,0],"28":[1,1,1,0,0,0,0],"29":[1,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0]},"h6":{"3":[0,0,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,1,0,0,0],"11":[1,1,1,1,0,0,0],"12":[1,1,1,1,0,0,0],"13":[1,1,1,1,0,0,0],"14":[1,1,1,1,0,0,1],"15":[1,1,1,1,0,1,1],"17":[1,1,1,1,0,1,1],"18":[1,1,1,1,0,1,1],"19":[1,1,1,1,0,0,1],"20":[0,1,1,1,0,0,1],"21":[0,1,1,1,0,0,0],"22":[0,1,1,1,0,0,0],"23":[0,1,1,1,0,0,0],"24":[0,1,1,1,0,0,0],"25":[0,1,1,1,0,0,0],"26":[0,1,1,1,0,0,0],"27":[0,1,1,1,0,0,0],"28":[0,1,1,1,0,0,0],"29":[0,1,1,1,0,0,1],"30":[1,1,1,1,0,1,1],"31":[1,1,1,1,0,1,1]},"h7":{"3":[0,0,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,1,0,0,0],"14":[1,1,1,1,0,0,0],"15":[1,1,1,1,0,0,1],"17":[1,1,1,1,0,0,1],"18":[1,1,1,1,0,0,0],"19":[1,1,1,1,0,0,0],"20":[0,1,1,1,0,0,0],"21":[0,1,1,1,0,0,0],"22":[0,1,1,1,0,0,0],"23":[0,1,1,1,0,0,0],"24":[0,1,1,1,0,0,0],"25":[0,1,1,1,0,0,0],"26":[0,1,1,1,0,0,0],"27":[0,1,1,1,0,0,0],"28":[0,1,1,1,0,0,0],"29":[0,1,1,1,0,0,0],"30":[1,1,1,1,0,1,1],"31":[1,1,1,1,1,1,1]},"llama_gsm":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,1,0,0,0],"13":[1,1,1,1,0,0,0],"14":[1,1,1,1,0,0,0],"15":[1,1,1,1,0,0,0],"17":[1,1,1,1,0,0,1],"18":[1,1,1,1,0,0,0],"19":[1,1,1,1,0,0,0],"20":[1,1,1,1,0,0,0],"21":[1,1,1,1,0,0,0],"22":[1,1,1,1,0,0,0],"23":[1,1,1,1,0,0,0],"24":[1,1,1,1,0,0,0],"25":[1,1,1,1,0,0,0],"26":[1,1,1,1,0,0,0],"27":[1,1,1,1,0,0,0],"28":[1,1,1,1,0,0,0],"29":[1,1,1,1,0,0,0],"30":[1,1,1,1,0,0,0],"31":[1,1,1,1,1,1,1]},"llama_math":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[0,1,1,0,0,0,0],"22":[0,1,1,0,0,0,0],"23":[0,1,1,0,0,0,0],"24":[0,1,1,0,0,0,0],"25":[0,1,1,0,0,0,0],"26":[0,1,1,0,0,0,0],"27":[0,1,1,0,0,0,0],"28":[0,1,1,0,0,0,0],"29":[0,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0]},"math_extra":{"3":[0,0,0,0,0,0,0],"5":[0,0,0,0,0,0,0],"6":[0,0,0,0,0,0,0],"7":[0,0,1,0,0,0,0],"9":[0,1,1,0,0,0,0],"10":[0,0,1,0,0,0,0],"11":[0,0,1,0,0,0,0],"12":[0,0,1,0,0,0,0],"13":[0,0,1,0,0,0,0],"14":[0,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[0,1,1,0,0,0,0],"19":[0,0,1,0,0,0,0],"20":[0,0,1,0,0,0,0],"21":[0,0,0,0,0,0,0],"22":[0,0,0,0,0,0,0],"23":[0,0,0,0,0,0,0],"24":[0,0,0,0,0,0,0],"25":[0,0,0,0,0,0,0],"26":[0,0,0,0,0,0,0],"27":[0,0,0,0,0,0,0],"28":[0,0,1,0,0,0,0],"29":[0,1,1,0,0,0,0],"30":[0,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0]},"minerva_math":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[1,1,1,0,0,0,0],"22":[1,1,1,0,0,0,0],"23":[1,1,1,0,0,0,0],"24":[1,1,1,0,0,0,0],"25":[1,1,1,0,0,0,0],"26":[1,1,1,0,0,0,0],"27":[1,1,1,0,0,0,0],"28":[1,1,1,0,0,0,0],"29":[1,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0],"33":[1,1,1,0,0,0,0],"34":[1,1,1,0,0,0,0],"35":[1,1,1,0,0,0,0],"36":[1,1,1,0,0,0,0],"37":[0,1,1,0,0,0,0],"38":[0,1,1,0,0,0,0],"39":[0,1,1,0,0,0,0],"40":[0,1,1,0,0,0,0],"41":[0,1,1,0,0,0,0],"42":[0,1,1,0,0,0,0],"43":[0,0,1,0,0,0,0],"44":[0,0,1,0,0,0,0],"45":[0,0,1,0,0,0,0],"46":[0,0,0,0,0,0,0],"47":[0,0,0,0,0,0,0],"48":[0,0,0,0,0,0,0],"49":[0,0,0,0,0,0,0],"50":[0,0,0,0,0,0,0],"51":[0,0,0,0,0,0,0],"52":[0,0,0,0,0,0,0],"53":[0,0,0,0,0,0,0],"54":[0,0,0,0,0,0,0],"55":[0,0,1,0,0,0,0],"56":[0,1,1,0,0,0,0],"57":[0,1,1,0,0,0,0],"58":[0,1,1,0,0,0,0],"59":[0,1,1,0,0,0,0],"60":[0,1,1,0,0,0,0],"61":[0,1,1,0,0,0,0],"62":[1,1,1,0,0,0,0],"63":[1,1,1,0,0,0,0]},"olympiadbench":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[1,1,1,0,0,0,0],"22":[1,1,1,0,0,0,0],"23":[1,1,1,0,0,0,0],"24":[1,1,1,0,0,0,0],"25":[1,1,1,0,0,0,0],"26":[1,1,1,0,0,0,0],"27":[1,1,1,0,0,0,0],"28":[1,1,1,0,0,0,0],"29":[1,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0],"33":[1,1,1,0,0,0,0],"34":[1,1,1,0,0,0,0],"35":[1,1,1,0,0,0,0],"36":[0,1,1,0,0,0,0],"37":[0,1,1,0,0,0,0],"38":[0,0,1,0,0,0,0],"39":[0,0,1,0,0,0,0],"40":[0,0,0,0,0,0,0],"41":[0,0,0,0,0,0,0],"42":[0,0,0,0,0,0,0],"43":[0,0,0,0,0,0,0],"44":[0,0,0,0,0,0,0],"45":[0,0,0,0,0,0,0],"46":[0,0,0,0,0,0,0],"47":[0,0,0,0,0,0,0],"48":[0,0,0,0,0,0,0],"49":[0,0,0,0,0,0,0],"50":[0,0,0,0,0,0,0],"51":[0,0,0,0,0,0,0],"52":[0,0,0,0,0,0,0],"53":[0,0,0,0,0,0,0],"54":[0,0,0,0,0,0,0],"55":[0,0,0,0,0,0,0],"56":[0,0,0,0,0,0,0],"57":[0,0,0,0,0,0,0],"58":[0,0,0,0,0,0,0],"59":[0,0,0,0,0,0,0],"60":[0,0,0,0,0,0,0],"61":[0,0,0,0,0,0,0],"62":[0,0,0,0,0,0,0],"63":[0,0,0,0,0,0,0]},"ppe_gpqa":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[0,0,0,0,0,0,0],"12":[0,0,0,0,0,0,0],"13":[0,0,0,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[0,0,0,0,0,0,0],"19":[0,0,0,0,0,0,0],"20":[0,0,0,0,0,0,0],"21":[0,0,0,0,0,0,0],"22":[0,0,0,0,0,0,0],"23":[0,0,0,0,0,0,0],"24":[0,0,0,0,0,0,0],"25":[0,0,0,0,0,0,0],"26":[0,0,0,0,0,0,0],"27":[0,0,0,0,0,0,0],"28":[0,0,0,0,0,0,0],"29":[0,0,0,0,0,0,0],"30":[0,0,0,0,0,0,0],"31":[0,0,0,0,0,0,0]},"ppe_ifeval":{"3":[0,0,0,0,0,0,0],"5":[0,0,0,0,0,0,0],"6":[0,0,0,0,0,0,0],"7":[0,0,0,0,0,0,0],"9":[0,0,0,0,0,0,0],"10":[0,0,0,0,0,0,0],"11":[0,0,0,0,0,0,0],"12":[0,0,0,0,0,0,0],"13":[0,0,0,0,0,0,0],"14":[0,0,0,0,0,0,0],"15":[0,0,1,0,0,0,0],"17":[0,0,0,0,0,0,0],"18":[0,0,0,0,0,0,0],"19":[0,0,0,0,0,0,0],"20":[0,0,0,0,0,0,0],"21":[0,0,0,0,0,0,0],"22":[0,0,0,0,0,0,0],"23":[0,0,0,0,0,0,0],"24":[0,0,0,0,0,0,0],"25":[0,0,0,0,0,0,0],"26":[0,0,0,0,0,0,0],"27":[0,0,0,0,0,0,0],"28":[0,0,0,0,0,0,0],"29":[0,0,0,0,0,0,0],"30":[0,0,0,0,0,0,0],"31":[0,0,0,0,0,0,0]},"ppe_math":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[0,0,1,0,0,0,0],"22":[0,0,0,0,0,0,0],"23":[0,0,0,0,0,0,0],"24":[0,0,0,0,0,0,0],"25":[0,0,0,0,0,0,0],"26":[0,0,0,0,0,0,0],"27":[0,0,0,0,0,0,0],"28":[0,0,0,0,0,0,0],"29":[0,0,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0]},"ppe_mbpp_plus":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[1,1,1,0,0,0,0],"22":[1,1,1,0,0,0,0],"23":[1,1,1,0,0,0,0],"24":[1,1,1,0,0,0,0],"25":[1,1,1,0,0,0,0],"26":[1,1,1,0,0,0,0],"27":[1,1,1,0,0,0,0],"28":[1,1,1,0,0,0,0],"29":[1,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0]},"ppe_mmlu_pro":{"3":[1,1,1,0,0,0,0],"5":[1,1,1,0,0,0,0],"6":[1,1,1,0,0,0,0],"7":[1,1,1,0,0,0,0],"9":[1,1,1,0,0,0,0],"10":[1,1,1,0,0,0,0],"11":[1,1,1,0,0,0,0],"12":[1,1,1,0,0,0,0],"13":[1,1,1,0,0,0,0],"14":[1,1,1,0,0,0,0],"15":[1,1,1,0,0,0,0],"17":[1,1,1,0,0,0,0],"18":[1,1,1,0,0,0,0],"19":[1,1,1,0,0,0,0],"20":[1,1,1,0,0,0,0],"21":[1,1,1,0,0,0,0],"22":[1,1,1,0,0,0,0],"23":[1,1,1,0,0,0,0],"24":[0,0,1,0,0,0,0],"25":[0,0,1,0,0,0,0],"26":[0,0,1,0,0,0,0],"27":[1,1,1,0,0,0,0],"28":[1,1,1,0,0,0,0],"29":[1,1,1,0,0,0,0],"30":[1,1,1,0,0,0,0],"31":[1,1,1,0,0,0,0]},"rb":{"3":[1,1,1,0,0,0,0]}}
### example.json

{
  "t": 32,
  "f1": "14903/23456",
  "coverage": "610/733",
  "scope": "exact",
  "models": {
    "PRM": {"2": "69.52%", "4": "73.07%", "8": "74.95%", "16": "76.16%", "32": "77.08%"},
    "Skywork": {"2": "69.09%", "4": "71.95%", "8": "73.08%", "16": "73.38%", "32": "73.56%"}
  },
  "targets": [28]
}

### verify_sixteen.py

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

### verify_three.py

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

### shape.py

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

### table_audit.py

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

### rubric5.py

"""Exact certificates for the missing K=5 in Abdaljalil et al., Table 8.

Only the public display intervals in practice2.json are read. All arithmetic
up to the final display uses quality points (0 to 100) and rational numbers.
"""
from fractions import Fraction as Q
from functools import lru_cache
from json import loads
from math import comb, lcm
from pathlib import Path

T = 256
K = 5
BUDGETS = (2, 4, 8, 16, 32, 64, 128, 256, 1)
# Coefficients in millionths. The last entry multiplies the common F1.
OTHER = (-94728, 750185, 446976, -176489, 91374, -44650, 16801, -3846, 16495)
COUNTS = (-92844, 742444, 463959, -206482, 140241, -117383, 150482, -94795, 16495)
STRICT = (117390, -783022, -421900, 159682, -80547, 38702, -14422, 3284, -16495)


def top_support(residual, levels):
    """Maximize the linear form on [0,1] words with <= levels runs.

    Result at index w-1 requires at least w constant entries at the start.
    Thresholding the word suffices, so the dynamic program uses binary words.
    """
    t = len(residual)
    if not (t >= 1 and 1 <= levels <= t):
        raise ValueError("invalid dimensions")
    scale = lcm(*(x.denominator for x in residual))
    r = [int(x*scale) for x in residual]
    prefix = sum(r)
    result = [None] * t
    tail = [(0, 0)] * levels
    for i in reversed(range(t)):
        prefix -= r[i]
        # tail[j][b] starts with b and allows j later bit changes.
        curr = [(tail[0][0], r[i] + tail[0][1])]
        for j in range(1, levels):
            curr.append((max(tail[j][0], tail[j-1][1]),
                         r[i] + max(tail[j][1], tail[j-1][0])))
        tail = curr
        result[i] = Q(max(tail[-1][0], prefix + tail[-1][1]), scale)
    return tuple(result)


@lru_cache(None)
def supports(coeff, sign, levels=5):
    def weight(i, k):
        return Q(comb(T-i, k-1), comb(T, k))
    residual = [
        sign*weight(i, K) - sum(Q(a, 10**6)*weight(i, k)
                                 for a, k in zip(coeff, BUDGETS))
        for i in range(1, T+1)
    ]
    return tuple(100*v for v in top_support(residual, levels))


def display():
    spec = loads(Path(__file__).with_name("practice2.json").read_text())
    if spec["t"] != T:
        raise ValueError("unexpected pool size")
    rows = {}
    for name, cells in spec["models"].items():
        vals = []
        for k in BUDGETS[:-1]:
            pair = cells[str(k)]
            if not all(x.endswith("%") for x in pair):
                raise ValueError("expected quality points encoded as percents")
            lo, hi = (Q(x[:-1]) for x in pair)
            if hi-lo != Q(2, 100):
                raise ValueError("expected intervals of radius 0.01")
            vals.append((lo+hi)/2)
        rows[name] = vals
    return rows


def margins(rows):
    """Return lower bounds for Strict minus the competing rubric."""
    def base(name, a=OTHER, radius=Q(1, 100)):
        if a[-1] + STRICT[-1] != 0:
            raise ValueError("singleton terms must cancel")
        return -sum((z*y + abs(z)*radius)/10**6
                    for model, co in [(name, a), ("Strict", STRICT)]
                    for y, z in zip(rows[model], co[:-1]))

    s = supports(STRICT, -1)[0]
    h = supports(OTHER, +1)
    g = supports(COUNTS, +1)
    common = base("Moderate") - s
    # If the mean top width is at least 0.496 T, this affine majorant
    # bounds the mean of h without knowing any individual widths.
    penalty = Q(8, 10000)
    pooled = max(x + penalty*w for w, x in enumerate(h, 1)) - penalty*T*Q(496, 1000)
    return {
        "Lenient": base("Lenient") - s - h[0],
        "Moderate, median": common - (h[0]+h[124])/2,
        "Moderate, pooled": common - pooled,
        "Moderate, counts and median": base("Moderate", COUNTS) - s
                                         - (g[3]+9*g[15]+10*g[125])/20,
        "Moderate, no frequency, nearest": base("Moderate", radius=Q(1, 200))
                                             - s - h[0],
        "Moderate, no frequency, full unit": common - h[0],
    }


if __name__ == "__main__":
    for name, gap in margins(display()).items():
        # Floor, including for negative bounds.
        n = gap * 10**6 // 1
        print(f"Strict minus {name:36} >= {n/10**6:.6f} quality points")

### verified_sixteen.json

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

### verified_three.json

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
### check_gaps.py (verification only, skipping private extraction code)
"""Verify the retrospective paired comparison offline with exact rational bounds.

Run python3 -B -m rank2.check_gaps from the extracted verification archive.
No sampling, fitting or optimization is performed. The prompt-band widths
are saved statistics. The exact checks begin with aggregate rank means.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import comb
from pathlib import Path
import gzip
import json
import sys

from rank2.shape import verify

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/'rank2/evidence'
MATERIAL = E/'reporting'/'gap_witnesses.json.gz'
DESIGN = (2, 5, 10, 20, 30)


def records():
    for path in sorted((E/'shape').glob('*_shape.json')):
        tag = path.stem.removesuffix('_shape')
        source = E/'census'/(tag+'_census.json')
        stats = json.loads(path.read_bytes())
        panel = json.loads(source.read_bytes())
        assert stats['source'] == sha256(source.read_bytes()).hexdigest()
        yield tag, stats, panel


def curve(panel, index):
    t = panel['t']
    x = [Q(int(v), int(panel['exact_den'])) for v in panel['exact_num'][index]]
    return {k:sum(d*comb(t-i-1, k-1) for i,d in enumerate(x))/comb(t,k) for k in range(1,t+1)}


def main():
    proofs = json.loads(gzip.decompress(MATERIAL.read_bytes()))
    endpoints = 0
    overall = [0]*4
    common = [0]*6
    identities = set()
    for tag, stats, panel in records():
        t, n = panel['t'], panel['j']
        power = tuple(2**i for i in range(1, t.bit_length()))
        exact = [curve(panel, i) for i in range(n)]
        band = Q(str(panel['bands']['fband'][0]))
        bounds = {}
        for name, columns in [('powers', power)]+([('exchange', DESIGN)] if t == 32 else []):
            all_rows = proofs[tag][name]
            props = stats['records'][name]['rows']
            assert len(all_rows) == n == len(props)
            intervals = []
            for i, cert in enumerate(all_rows):
                values = exact[i]
                assert list(map(float,values.values())) == panel['utility'][i]
                assert props[i]['model'] == panel['models'][i]
                span = {1:(values[1],values[1])}
                for k in columns:
                    center = Q(round(10000*values[k]),10000)
                    span[k] = (center-Q(1,20000),center+Q(1,20000))
                verified = verify(t, span, None, cert)
                assert set(verified)==set(range(2,t+1))
                for k,(lo,hi) in verified.items():
                    row = props[i]['shapes']['box']
                    assert lo <= values[k] <= hi
                    assert (float(lo),float(hi)) == (row['lo'][k-2],row['hi'][k-2])
                    endpoints += 2
                intervals.append(verified)
            bounds[name] = intervals
        for k in sorted(set(range(2,t+1))-set(power)):
            order = sorted(range(n),key=lambda j:-exact[j][k])
            j,c = order[:2]
            gap = exact[j][k]-exact[c][k]
            def lead(group):
                return group[j][k][0]-max(group[h][k][1] for h in order[1:])
            low = lead(bounds['powers'])
            overall[2*int(low>0)+int(gap>band)] += 1
            if gap>band and low<=0:
                identities.add((tag,k))
            if t==32 and k not in DESIGN:
                other = lead(bounds['exchange'])
                assert gap<=band or other>0
                inc = [1,gap>band,low>0,other>0,low>band,other>band]
                common = [p+q for p,q in zip(common,inc)]
        del proofs[tag]
    assert not proofs
    assert identities == {(name,k) for name in ('h6','h7') for k in range(20,30)}
    assert overall == [244,20,213,38] and common == [242,51,138,193,2,15]
    print('PASS.', endpoints, 'rational endpoints. Omission counts', overall, 'and common grids', common)


if __name__ == '__main__':
    if sys.argv[1:]==['--gather']:
        gather()
    else:
        assert not sys.argv[1:] and __debug__
        main()
