Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

When Does a Best-of-K Leaderboard Determine the Winner?
Anonymous ACL submission
Abstract
001
Can a reader predict a leaderboard winner,
002
prove it from the published numbers, or ex-
003
pect it to persist on new prompts? We separate
004
these questions for best-of-K selection. On
005
IFEval, exchanging untested scores within the
006
original rows preserves every printed column
007
of a short table and every top answer, yet re-
008
verses eight intermediate winners. For binary
009
grades we prove that different judges can attain
010
their individual extremes on the same answers
011
when row replication is allowed. This gives
012
sharp tests for a winner. On 16 archived pan-
013
els, interpolation picked all 515 omitted win-
014
ners. Rounded columns and the exact pass rate
015
proved 251. Adding the fraction of questions
016
with any passing answer proved 316, and the
017
full pass-count distribution proved 377. Only
018
15 guaranteed leads cleared a simultaneous
019
prompt uncertainty band. Certification changed
020
no interpolated choice.
021
1 Introduction
022
Which reward model best selects an answer from
023
32 candidates? On GPQA the answer is Athene. It
024
beats Nemotron by 0.684 percentage points (pp).
025
Suppose a reader sees the same questions, answers
026
and grades, every score used in the pairwise test and
027
the rounded selection accuracies of all 13 judges
028
at every size from one through sixteen. Could the
029
reader establish that Athene wins at 32?
030
Figure 1 shows why the answer is no. Yet the
031
rounded columns at 30 and 31 alone suffice. We
032
will verify this with a subtraction and a bound on
033
its error.
034
The full scores are public. Indeed, the original
035
pairwise leader wins at 32 on all five tasks in Pref-
036
erence Proxy Evaluations (PPE) (Frick et al., 2025;
037
LMArena, 2024). Our question arises when only a
038
report is available. A reader may want to compare
039
judges at a different budget. For example, Nguyen
040
et al. (2025) use the RewardBench leader among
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
four judges to rerank 30 responses. That appli- 042
cation also changes tasks. We ask what a report 043
establishes even before such a transfer. 044
A reward model ranks answers. The leaderboard 045
ranks reward models, which we call judges. We 046
say a report certifies a judge at a given size if that 047
judge wins strictly in every evaluation consistent 048
with the disclosed information. This separates three 049
questions. 050
Prediction Which judge does interpolation pick on
the evaluated answers?
Identification Could another judge win while every
reported number stays the same?
Sampling How large is the lead compared with
variation from resampling prompts?
051
To see why identification matters, suppose a lab 052
publishes results for a judge on an existing pool 053
of graded answers. A reader can count how many 054
answers pass on each question but lacks the judge’s 055
scores. We show how to use even the fraction of 056
questions with no passing answer to settle compar- 057
isons at missing sizes. 058
There is also a limit to what any such count can 059
establish. On IFEval we hold the actual answers 060
fixed, including the answer each judge ranks first. 061
1
A different ordering below first place changes who
062
wins at every size from 23 through 30 while pre-
063
serving the displayed results. We give both the
064
proof a reader can use and a way to verify when
065
the information is insufficient.
066
2 Sixteen columns or two?
067
Selection from a fixed pool. Each row contains
068
T answers to one question. A judge scores each
069
answer independently of which others are offered.
070
Draw K slots uniformly without replacement, take
071
the highest score and break top ties uniformly.
072
Write FK for the expected grade, averaged over
073
equally weighted rows. For binary pass labels this
074
is selection accuracy. A panel consists of the same
075
rows and grades for every judge.
076
Let xi be the mean grade at rank i, best first.
077
Within each row replace the grades in each tied
078
block by their average before averaging across
079
rows. Rank i wins when all K − 1 other slots
080
rank lower. Thus (Hosseini et al., 2024; Gui et al.,
081
2026; Wang et al., 2026)
082
FK = wKx, wKi =
(︁T−i
K−1
)︁
(︁T
K
)︁ . (1)
083
A uniform random ordering within ties gives the
084
same expectation. In particular F1 is the overall
085
pass rate and FT = x1. Equation 1 also works for
086
grades in [0, 1].
087
2.1 A certificate a reader can check
088
Consider the following percentages from the 512
089
GPQA rows in PPE. The final column extrapolates
090
one step using 2F31 − F30.
091
Judge 30 31 Estimate at 32
Athene 48.27 48.21 48.15
Nemotron 47.32 47.39 47.46
Other eleven ≤ 45.91
092
Why trust the estimated 0.69 pp lead? When one
093
or two slots are omitted, only the top three ranks
094
can win. Substituting their weights gives
095
2F31 − F30 = F32 +
x2 − x3
496
.
096
Each judge’s error is at most 100/496 pp plus
097
3(0.005) pp for rounding. Subtract the allowance
098
twice. Athene must lead by at least 0.256 pp.
099
Adding column 29 raises this to 0.579 pp (Ap-
100
pendix B). The calculation establishes a fact about
101
the evaluated answers. A claim about future
102
prompts needs separate evidence.
103
2.2 Why the early columns fail 104
Could a different calculation certify a winner from 105
columns one through sixteen? We rule out any 106
such calculation at the stated precision, even with 107
unusually detailed information about the original 108
evaluation. 109
Each GPQA row contains 32 responses from 110
one generator to one prompt. PPE tests five pass– 111
failure pairs per row (LMArena, 2026). It selects 112
the answer on the right at a tie. Keeping both scores 113
of every tested pair fixed preserves each of these 114
decisions. A completion assigns scores to the re- 115
maining slots. We additionally keep each judge’s 116
distribution of scores on passes and on failures, sep- 117
arately for each pass count. This preserves pooled 118
calibration within each group. 119
Exchanging two scores. Suppose a judge’s 120
unique highest score on one row and unique lowest 121
on another are both on untested passes. Require 122
the rows to have the same pass count m. Exchange 123
the scores if each moves to the opposite extreme on 124
its new row. The first row may now have a failure 125
on top while the second already had a pass on top. 126
Selection accuracy at 32 drops by one success. 127
Even an exhaustive extra comparison can miss 128
this change. In each row form P mixed pairs, using 129
each pass equally often and each failure equally of- 130
ten. For every such balanced assignment the judge 131
loses P/m wins on one row and gains P/m on the 132
other. Its pooled total stays fixed. The same con- 133
struction applies to failures. This cancellation con- 134
cerns totals. Individual pair outcomes can change. 135
Two witnesses. Using disjoint exchanges for 136
each of the two leaders, we obtain the following 137
numbers of successes at 32, counting tied choices 138
fractionally. The remaining judges score at most 139
235. 140
Scores Athene Nemotron Swaps
Archived 246.5 243 0
Completion A 250.5 239 18
Completion B 241.5 253 57
141
Both reproduce all 208 archived entries rounded 142
to two decimals in percent. Athene wins in A and 143
Nemotron in B, each by 11.5/512. These hypo- 144
thetical movements between extremes can cross 145
generators. They show what a report allows. We 146
have no evidence that retraining would produce 147
them. Three decimal places distinguish this partic- 148
ular pair already at K = 3, leaving open whether 149
that precision suffices in general (Appendix C). 150
2
More generally, with strict scores and fixed non-
151
trivial grade counts on at least two rows, even all
152
indexed balanced pairing totals pooled across rows
153
universally identify only F1, F2 among the FK.
154
They recover each row’s grades around a circle
155
while potentially hiding where the top lies (Ap-
156
pendix D). This is a different report from the five
157
PPE pairs or a table of selection accuracies.
158
3 What a short table determines
159
We now consider a reader who sees no individual
160
scores. The table gives the pool width T, the exact
161
fraction of passing slots F1 and, for each judge, a
162
set of reported accuracies at sizes s ∈ S. A printed
163
value ys imposes
164
|wsx − ys| ≤ es. (2)
165
For percentages rounded to two decimals, es =
166
1/20000 in accuracy units. Sampled estimates need
167
intervals covering their sampling error as well. Our
168
sharp results concern expectations on binary an-
169
swers with arbitrary scalar orders. We allow any
170
finite number of rows.
171
3.1 Can rival judges share the answers?
172
For a target K, minimize and maximize wKx sep-
173
arately for each judge j. Denote the endpoints by
174
Lj, Uj. If Lj exceeds every rival’s upper endpoint,
175
the proof is complete. The harder question arises
176
when the intervals overlap. Could the two judges
177
attain those extremes on the same answers?
178
Let M count passing slots on a uniformly drawn
179
row. A reader may also know the fractions hm =
180
Pr(M = m) from public grades. A row with three
181
passes can contribute at most three passes to any
182
five ranks, regardless of which judge orders it. This
183
gives the only extra constraints we need.
184
Theorem 1 (common answers). Fix a rational
185
distribution h on 0, . . . , T. For each judge, let x ∈
186
[0, 1]T be a rational profile of mean grades by rank,
187
and x↓ its decreasing rearrangement. All profiles
188
are realizable together on common binary answers
189
with proportions h if and only if each satisfies
190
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
191
with equality at T. Realization can require replicat-
192
ing the proportions. The sort finds the largest sum
193
over r ranks. We impose no monotonicity in score
194
order.
195
Proof. The row bound proves necessity, includ- 196
ing for averages over tied orders. For sufficiency 197
we use the Gale–Ryser binary matrix criterion of 198
Ryser (1957). Choose a common multiple N of all 199
denominators. Create Nhm rows with m passing 200
slots. 201
For one judge, send Nxi units from each rank i 202
to the rows, with capacity one per rank–row edge. 203
Each row requires its prescribed number of passes. 204
For any set of r ranks, a row with m passes can 205
absorb at most min(m, r) units. These are exactly 206
the cut conditions. Once the ranks on the source 207
side are fixed, putting a row on the cheaper side 208
costs the smaller of m and r. By (3) every cut 209
has sufficient capacity. An integral maximum flow 210
therefore fills every demand. 211
The flow specifies which ranks must pass on 212
each row. Assign that row’s passing slots to those 213
ranks and the remaining slots to the others. Repeat 214
for each judge using the same passing slots. Strict 215
scores suffice. □ 216
If only the pass rate is known. Set µ = TF1. 217
Among all distributions of M with mean µ, put all 218
mass on the adjacent integers bracketing µ. This 219
maximizes every right-hand side of (3) simultane- 220
ously. Indeed, min(m, r) is concave and linear 221
between adjacent integers. Its mean now equals 222
min(µ, r). Thus the only restrictions beyond the 223
printed columns are 224
0 ≤ xi ≤ 1,
∑︂
i
xi = µ. 225
Every judge can use this same distribution. The 226
argument also works if the first few fractions 227
h0, h1, . . . are given. Retain those masses and ap- 228
ply the construction to the unknown tail with its 229
remaining mean (Appendix A). 230
One additional number. Let C = Pr(M > 0), 231
the fraction of rows on which an oracle could select 232
a passing answer from all T slots. We call this 233
coverage. At a fixed pass rate, learning C changes 234
just one line of the reader’s problem. 235
Corollary 1 (coverage). Given µ and C, a col- 236
lection of rational profiles is jointly feasible exactly 237
when each satisfies 238
0 ≤ xi ≤ C,
∑︂
i
xi = µ. (4) 239
Here 0 ≤ C ≤ 1 and C ≤ µ ≤ TC are ratio- 240
nal. To see sufficiency for C > 0, leave mass 241
3
1 − C at zero and concentrate the remaining mass
242
around µ/C as above. Every right-hand side be-
243
comes min(rC, µ). The box and sum imply all
244
these bounds. For C = 0 all profiles vanish.
245
Learning coverage therefore replaces the ceiling
246
of one on each coordinate by C. For example, two
247
pools can each contain half passing slots. If every
248
row has half passes, a perfect judge is possible. If
249
half the rows have only passes and the others have
250
none, every judge scores exactly one half at every
251
size. Coverage alone distinguishes these settings.
252
3.2 Sharp guarantees for a given report
253
Intersect (2) with the relevant constraints above.
254
These are linear programs since each sorted sum
255
represents an inequality for every subset of that size.
256
Equivalently, optimize over fractional allocations
257
of passes by row type (Appendix A).
258
Corollary 2 (decision loss). For rational, com-
259
patible interval reports, the exact worst loss from
260
choosing j is
261
ρj = max{0, max
i̸=j
Ui − Lj}. (5)
262
Indeed, choose a rational minimizing profile for j,
263
a maximizing one for the strongest rival and any
264
feasible profile for each other judge. Theorem 1
265
realizes them jointly. The witnesses may differ
266
across proposed choices and target sizes. With
267
literal rounding the loss is a supremum, since some
268
rounding cells exclude an endpoint (Appendix L).
269
If the closed intervals just touch, the rounding rule
270
can exclude the tie. Our reader flags this boundary.
271
No census decision lands there.
272
A positive guarantee remains valid at the origi-
273
nal row count. A possible loss may require a larger
274
panel. The fixed-answer construction in Section 2
275
makes the stronger claim of ambiguity on the origi-
276
nal rows under its particular disclosures.
277
3.3 Checking a certificate
278
The GPQA calculation combined two columns so
279
that the remaining error depended on just two ranks.
280
For a general upper or lower bound choose a sign
281
d ∈ {−1, 1} and coefficients as. Let v = dwK −
282
∑︁
s∈S asws. Then
283
dFK ≤
∑︂
s∈S
(asys + es|as|)
284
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
285
The first term pays for rounding. The second puts 286
the m passing answers on the largest m residual 287
coefficients in each row. Use the adjacent-integer 288
distribution when only the mean is known. A reader 289
can check this inequality with arithmetic alone. 290
Finding the coefficients may require optimization. 291
To prove a reversal possible, supply feasible pro- 292
files instead. The anonymous supplement includes 293
both kinds of evidence. 294
4 How much do pass counts reveal? 295
4.1 One number can settle a comparison 296
Consider a process reward model (PRM) and Sky- 297
work 8B on M7, a MATH panel with 733 questions 298
and 32 responses per question from Qwen2.5-Math- 299
7B (Borobia et al., 2026b,a). We ask who wins at 300
28. The overall pass rate is 14903/23456. Here 301
are the percentages a reader sees. 302
Judge 2 4 8 16 32
PRM 69.52 73.07 74.95 76.16 77.08
Skywork 69.09 71.95 73.08 73.38 73.56
303
PRM leads in every column. Yet under the 304
table-only model of Section 3, the limiting val- 305
ues at 28 are as low as 74.911% for PRM and as 306
high as 76.132% for Skywork on common answers 307
(rounded). Skywork can win by over 1.22 pp. 308
Add one fact about the generator. On 123 ques- 309
tions no answer passes. Thus every rank mean is 310
at most the full-pool coverage C = 610/733. No 311
judge scores are needed to compute it. For either 312
judge, 313
F28 ≥ 21
32F32 + 7
16F16 − 3
32C, 314
F28 ≤ 7
8F32 + 1
8C. 315
For the first inequality, subtract the two weighted 316
columns from w28. The first two coefficients van- 317
ish. All others are nonpositive and sum to −3/32. 318
For the second, rank one wins with probability 319
28/32 and the remaining ranks contribute at most 320
C/8. 321
Use the lower bound for PRM and the upper 322
one for Skywork, allowing 0.005 pp rounding in 323
each printed cell. PRM scores at least 76.096%, 324
Skywork at most 74.772%. Three printed values 325
and one shared coverage statistic prove a lead of 326
at least 1.324 pp. Even knowing only that coverage 327
is at most 84% proves a lead above 1.15 pp. 328
The measured lead is 3.453 pp. The panel’s 329
paired prompt uncertainty allowance is 2.046 pp. 330
4
The measured lead clears it. The guarantee just
331
derived does not. We chose this example after
332
inspecting the results. Appendix A gives a direct
333
check.
334
4.2 A retrospective audit of 16 panels
335
We reconstruct tables from PPE, AceMath, Re-
336
wardBench 2 and an archive of verifier scores
337
(LMArena, 2024; NVIDIA, 2025; Allen Institute
338
for AI, 2025b; Borobia et al., 2026a). Each panel
339
fixes a set of judges and evaluated rows. Widths
340
range from 4 to 64, with 2 to 17 judges and 38
341
to 1,043 rows per panel (Appendix L). The pan-
342
els form a convenience sample and share model
343
families.
344
Print F1 exactly and the powers of two through
345
T, rounded to two decimals in percent. Withhold
346
everything else, including the row count. Unlike
347
Figure 1, this report includes the last column. We
348
count one decision per panel and omitted size. The
349
eleven panels of width 32 contribute 26 decisions
350
each, four of width 64 contribute 57 each and one
351
of width four contributes one.
352
How difficult is prediction? Linear interpola-
353
tion in K or log K between the nearest bracketing
354
columns selects the unique archived winner at all
355
515 omissions. Choosing the nearest printed size
356
in absolute distance misses just three (prefer the
357
smaller size, then break ties alphabetically). Only
358
seven omissions have disjoint sets of leaders at their
359
two neighbors.
360
Retaining the printed F2 leader misses 79 win-
361
ners, all on GaoKao (53) and IFEval (26). The
362
median losses among misses are 1.39 and 3.17 pp
363
respectively. F2 samples a uniform pair of slots.
364
A benchmark comparing passes only against fail-
365
ures weights questions differently. Indeed on PPE’s
366
original IFEval rows the benchmark leader wins at
367
32 while the F2 leader loses by 4.49 pp.
368
How often is the winner determined? The short
369
report certifies 251 choices. With unrestricted row
370
counts a different judge can win in the other 264.
371
At 183 of them every deterministic choice can lose
372
over one percentage point. These are worst cases
373
at individual budgets.
374
4.3 Can the winner change on the actual
375
rows?
376
Consider IFEval at 25. InternLM2-7B beats
377
InternLM2-20B by 0.877 pp. Both interpolators
378
pick 7B. The short report allows it to lose by over
379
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
7.13 pp. That calculation lets the rows change. 380
What if a reader knows all the graded answers? 381
Keep the 510 original rows and every tested pair 382
score. For each of these two judges exchange two 383
untested scores within each of 185 distinct rows. 384
Leave all ties and every top answer untouched. The 385
other eleven judges stay fixed. 386
7B minus 20B (pp) 16 25 28 32
Archived 1.11 0.88 0.71 0.49
After exchanges 1.10 −0.31 −0.36 0.49
387
At 16, subtracting before rounding gives different 388
gaps even though each accuracy rounds the same 389
way. All 65 printed accuracies match. The same 390
exchanges reverse the overall winner throughout 391
23–30. At 32 only the top answer matters. At 392
25 the second rank still wins about one time in 393
six. Our exchanges put 31 more passes there for 394
20B and 31 fewer for 7B, compensating at lower 395
ranks (Appendix N). This is an existence proof. 396
We make no claim that training would induce these 397
exchanges. 398
4.4 How much does coverage alone buy? 399
How much does coverage alone buy? One pro- 400
portion shared across judges resolves 65 additional 401
winners on nine panels. It is pass@T on the 402
same fixed pools. Coverage estimated on differ- 403
ent draws cannot be substituted. Adding the full 404
histogram settles a further 61 winners. The counts 405
are unchanged if the single coverage percentage 406
is rounded to two decimals (Appendix A). We use 407
exact proportions for the full histogram. 408
Table 1 gives sharp counts at each threshold. 409
Where the winner can change, we give compatible 410
profiles on which the archived winner loses. For ev- 411
ery positive finding we supply coefficients proving 412
the bound. In an initial check, reusing coefficients 413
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
from the other reports certified just 297 winners
414
with coverage. Directly solving the problem with
415
(4) added 19. Failure to find a proof is insufficient
416
evidence of ambiguity.
417
These are retrospective results. We examined
418
multiple summaries, including partial histograms.
419
The full histogram adds 126 certificates across 12
420
panels. The 377 positive guarantees hold at the
421
original row counts. With the original grades fixed,
422
between 8 and 138 winners can change. The 80
423
large-loss cases give an upper bound for that set-
424
ting.
425
4.5 What is large relative to prompt
426
uncertainty?
427
Let g be the archived winner’s measured lead over
428
its closest rival at K. Let ℓ = Lj − maxi̸=j Ui be
429
the smallest lead the report guarantees that winner.
430
From 4,096 paired bootstrap draws we estimate a
431
95% half-width b simultaneous over judge pairs
432
and sizes within each panel, resampling prompt
433
clusters. The table alone cannot provide b. On the
434
event that all population gaps are within b of their
435
measured values, the population lead is at least ℓ−b.
436
The band is approximate and gives no protection
437
against task or generator shift.
438
Table 1 distinguishes proving a winner from
439
proving a lead larger than that allowance. All 58
440
measured leads above b come from just three pan-
441
els. All 20 left open by the short table occur at ten
442
adjacent sizes on each of two MATH panels shar-
443
ing judges. Coverage settles all 20. None of the
444
20 guaranteed leads then exceeds b. Even with the
445
full histogram, only two do. Of the 126 additional 446
certificates, 106 concern measured leads inside the 447
band. 448
GPQA illustrates the scale. The census excludes 449
four rows with scoring errors. On its 508 com- 450
plete rows (301 prompt clusters), Athene leads 451
Nemotron at 32 by 0.886 pp against b = 8.891 452
pp. This band belongs to the complete rows, a 453
different sample from the 512-row construction. 454
What if only one comparison matters? For the 455
observed top two judges at each size, take the 95th 456
percentile of their absolute centered gap change 457
in the same draws. At 25 on IFEval this gives 458
0.877 ± 3.309 pp. At 28 on M7 it gives 3.453 ± 459
1.905 pp. The latter interval excludes zero even 460
though the sharp guarantee of 1.659 pp falls short 461
of this smaller allowance. 462
Across 12 panels, 277 measured leads exceed 463
these pointwise widths. Coverage settles 220 of 464
their signs, the full histogram 247. Thus the finding 465
that coverage settles every above-band comparison 466
depends on which uncertainty one asks about. We 467
selected the leading pairs from the data. The point- 468
wise intervals are descriptive and do not protect 469
against that selection (Appendix N). 470
Would more information change a choice? Re- 471
quest the target column whenever the short table 472
fails to certify the interpolated choice. This makes 473
264 requests and changes zero choices. The small- 474
est printed winner gap is 0.06 pp. Deploying the 475
same judge either way precludes any selection gain 476
on new prompts. 477
6
5 Reading published tables
478
What could an independent reader add to an ex-
479
isting publication? We found two preprints with
480
usable finite-pool expectations in a targeted search.
481
We assume one unit of the last printed place as
482
the tolerance in each direction. This assumption is
483
explicit because display precision alone gives no
484
error guarantee. Neither paper reports the binary
485
histogram used above. We use the rank constraints
486
that their measurements support.
487
5.1 Which rubric wins at five?
488
Abdaljalil et al. (2026, Table 8) evaluate Lenient,
489
Moderate and Strict rubrics for the same judge on
490
20 prompts with 256 answers each. The outcome
491
is mean selected quality on a 0–100 scale. Their
492
Observed columns use random replays. At four
493
these favor Moderate over Strict, 29.60 to 28.08.
494
Their Predicted columns integrate over subsets and
495
score ties, giving Strict the lead, 29.16 to 29.04.
496
Only the latter columns constrain the expectations
497
in (1) to the assumed precision.
498
For each rubric, use all eight Predicted entries
499
with tolerance 0.01 quality points. The common
500
singleton mean is unknown. These graded out-
501
comes allow the box constraints on rank means.
502
We make no claim of sharpness from the binary
503
realization theorem here.
504
Six or more. Strict wins at every size from six
505
to 256. For example, at six, Strict scores at least
506
29.8149 and Moderate at most 29.7977. This re-
507
solves 245 of the 247 missing decisions.
508
Five. At the stated tolerance, the intervals alone
509
leave five open. If rounding to nearest were assured,
510
a tolerance of 0.005 would already settle it. The
511
published median frequency of the highest score
512
implies that on at least half the prompts, Moderate
513
ties at least 125 answers at the top. Together with
514
the five possible scores, this limits how much qual-
515
ity can change across ranks. It puts Strict ahead
516
of Moderate by at least 0.0258 quality points and
517
also rules out Lenient (Appendix J). The additional
518
disclosure brings the count to 246 of 247.
519
Three. Moderate wins at two, Strict at four. We
520
construct two panels with the published dimen-
521
sions, common grades, identical tie sizes and the
522
reported top-score frequency statistics. Both repro-
523
duce all 24 printed expectations. Moderate scores
524
28.578 at three in both. Strict can score 28.525 or
525
28.592. The difference is small, but the printed con- 526
straints genuinely permit either winner. A reader 527
interested in three should request that column. 528
5.2 Does a wording effect persist? 529
Wang et al. (2026, Table 7) report 15 comparisons 530
of selection accuracy under two prompt wordings 531
on the same 64 responses at K = 4, 16, 64. Mean 532
grades by rank can differ by at most one and their 533
differences sum to zero. With 0.01 pp tolerance 534
the report proves only 22 of 900 missing signs. For 535
Sky-Qwen3 on Algorithm, the reported loss at 16 536
is 4.22 pp. Losses at 15 and 17 must exceed 0.96 537
and 1.16 pp, respectively. At 32 the bounds span 538
both signs. The other 878 signs remain unresolved. 539
An interval spanning zero need not imply that a 540
reversal is feasible under the full protocol. 541
6 What should a benchmark release? 542
When the target is known, print it. For reuse 543
across budgets, release the full curve or each 544
judge’s mean grade by rank, the tie policy and 545
paired uncertainty. Ranking the pool once suffices. 546
Equation 1 maps the rank means to the curve and, 547
after reversing columns, has a triangular weight 548
matrix with nonzero diagonal. Each representation 549
determines the other. Rounding each rank mean to 550
within ϵ costs at most ϵ at every size because the 551
weights are probabilities. 552
When only a few columns are available. If the 553
grades are public, readers can compute coverage 554
for themselves. Otherwise report the pass counts on 555
the same rows. If space is limited even a bound on 556
coverage can help, as in Section 4.1. The location 557
of the printed columns also matters. For even T, the 558
worst loss of the best deterministic choice is twice 559
the minimax error for reconstructing one curve at 560
the target size, over all short tables (Theorem 3). 561
The grid minimizing that error need not prove the 562
most leads above b. 563
On four reasoning panels, consider 80 sizes omit- 564
ted by three five-column layouts. Powers of two, 565
even spacing and the minimax grid prove 54, 70 566
and 75 winners. Requiring ℓ > b changes this to 2, 567
34 and 15 (Appendix M). 568
Checking a new binary table. The supplement 569
includes a reader for this setting. Give it the printed 570
intervals, exact pass rate, target sizes and optionally 571
the coverage. For C > 0 it divides all intervals and 572
rank means by C, solves the original problem with 573
7
ceiling one and rescales the endpoints. It returns the
574
smallest lead for each judge, together with profiles
575
attaining the endpoints and coefficients a second
576
reader can verify without an optimizer.
577
For M7 the five columns give a sharp lower
578
bound of 1.659 pp, rounded down.
579
Can we assume a better ordering? Only 16 of
580
120 measured profiles have nonincreasing mean
581
grade in score order. Even for those 16, disclos-
582
ing monotonicity, the histogram and exact F1, F2
583
leaves a median full-budget half-range of 9.25 pp.
584
As a sensitivity check, give each judge’s total up-
585
ward variation in mean grade as an upper bound, in
586
addition to the short table. This certifies 461 win-
587
ners. Computing these limits requires the original
588
profiles. A common cap of 0.10 holds for only 43
589
of 120 (Appendix K).
590
When a certificate fails. On a prespecified
591
WMT22 translation test (Freitag et al., 2022), re-
592
designed columns lower the worst loss bound from
593
64.36 to 11.02 pp. Yet both layouts certify only the
594
nine printed decisions out of 39. Neither certifies a
595
single omitted decision within 0.1 pp. The transfer
596
failed. Under a separate report giving only F1, F2,
597
all full-pool intervals are [0, 1]. Our prespecified
598
minimax rule then breaks ties alphabetically and
599
loses 7.79 pp on Chinese to English. Keeping the
600
leader at two loses nothing. Under such a report we
601
recommend requesting the target column or with-
602
holding the claim.
603
7 Related work
604
From agreement to selection. Pairwise tests can
605
predict reranking performance (Zhou et al., 2025;
606
Malik et al., 2026), with documented limitations
607
(Wen et al., 2025). Dorner et al. (2026) link se-
608
lection on fresh draws to a full ROC curve and
609
exhibit opposite limits compatible with close early
610
observations. Viola (2026) bounds regret at fixed
611
evaluator agreement. Wang et al. (2026) connect
612
F2 to AUC and explain the difficulty at larger sizes.
613
We ask which winners are logically determined at a
614
specified finite size by a particular rounded report,
615
even when simple predictions work.
616
What is unknown? The same subset counting
617
underlies the pass@K estimator of Chen et al.
618
(2021). For generator pass@K, counts of suc-
619
cessful rollouts constrain a latent distribution of
620
success probabilities (Dewasurendra, 2026; Singh
621
and Singh, 2026). We ask a partial identification
622
question (Manski, 2003). Here the histogram itself 623
can be observed. The missing information is how 624
each judge orders the available answers. We use the 625
established finite-pool formula (1), binary matrix 626
realization (Ryser, 1957), majorization (Marshall 627
et al., 2011) and optimal recovery (Ettehad and 628
Foucart, 2021). Their combination makes it pos- 629
sible to certify a comparison or exhibit competing 630
outcomes on shared answers. 631
8 Conclusion 632
Prediction, proof and sampling give different an- 633
swers. Interpolation predicted every archived win- 634
ner. Some could change even on the original an- 635
swers while preserving all printed cells. A single 636
coverage statistic ruled out 65 reversals. Neither 637
the success of prediction nor the proof of an order- 638
ing establishes an advantage on future questions. 639
Limitations 640
We assume fixed scalar scores, common answer 641
slots, uniform subsets without replacement and 642
consistent tie resolution. Fresh generation, joint 643
scoring and majority voting are different tasks. The 644
sharp table-only results permit arbitrary orderings 645
and potentially many more rows than the original. 646
They describe logical possibilities. Their frequency 647
under realistic training is unknown. We require 648
exact mean pass rates and use exact proportions 649
for the full histogram. Rounded histograms would 650
require additional error allowances. 651
The 16 panels share models, prompts and 652
graders. The retrospective counts estimate no popu- 653
lation prevalence. Grading errors, scoring failures, 654
truncation, duplicates and training overlap may af- 655
fect small margins. Prompt bootstrap bands are 656
approximate, particularly on small samples, and 657
are simultaneous only within each panel. Our two 658
published audits are conditional on the stated proto- 659
cols and tolerances. We have no evidence that those 660
authors made a mistaken choice. Existing scores 661
may make releasing the entire curve inexpensive. 662
We demonstrate no improvement in deployed deci- 663
sions. 664
References 665
Samir Abdaljalil, Erchin Serpedin, and Hasan Kur- 666
ban. 2026. Best-of-N selection with discrete 667
judges: Exact analysis and rubric design. Preprint, 668
arXiv:2612.10757. Preprint, version 1. Appendix J.6, 669
Tables 7 and 8. 670
8
Allen Institute for AI. 2025a. reward-bench-2-results.
671
Hugging Face dataset, revision b19c703.
672
Allen Institute for AI. 2025b. RewardBench 2 Evalua-
673
tion Dataset. Hugging Face dataset, revision 7ff0885.
674
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten
675
Bosma, Henryk Michalewski, David Dohan, Ellen
676
Jiang, Carrie Cai, Michael Terry, Quoc Le, and
677
Charles Sutton. 2021. Program Synthesis with Large
678
Language Models. arXiv:2108.07732.
679
Hector Borobia, Elies Seguí-Mas, and Guillermina
680
Tormo-Carbó. 2026a. Quantized reward-model veri-
681
fiers in Best-of-N: candidate pools and verifier scores.
682
Hugging Face dataset, revision eaa2378.
683
Hector Borobia, Elies Seguí-Mas, and Guillermina
684
Tormo-Carbó. 2026b. Quantized reward-model ver-
685
ifiers in Best-of-N mathematical answer selection:
686
accuracy, memory and value retention. Manuscript
687
submitted to Neurocomputing.
688
Hector Borobia, Elies Seguí-Mas, and Guillermina
689
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code,
690
analysis plans and analysis scripts. GitHub reposi-
691
tory, tag v1.0-submission.
692
Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan,
693
Henrique Ponde de Oliveira Pinto, Jared Kaplan,
694
Harri Edwards, Yuri Burda, Nicholas Joseph, Greg
695
Brockman, Alex Ray, Raul Puri, Gretchen Krueger,
696
Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela
697
Mishkin, Brooke Chan, Scott Gray, and 39 others.
698
2021. Evaluating Large Language Models Trained
699
on Code. Preprint, arXiv:2107.03374. Preprint, ver-
700
sion 2.
701
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian,
702
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias
703
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro
704
Nakano, Christopher Hesse, and John Schulman.
705
2021. Training Verifiers to Solve Math Word Prob-
706
lems. arXiv:2110.14168.
707
Pahan Dewasurendra. 2026. Extrapolation Is an As-
708
sumption: Sharp Limits for Pass@k Forecasting.
709
Preprint, July 24.
710
Florian E. Dorner, Yatong Chen, André F. Cruz, and
711
Fanny Yang. 2026. ROC-n-reroll: How verifier im-
712
perfection affects test-time scaling. In International
713
Conference on Learning Representations.
714
Mahmood Ettehad and Simon Foucart. 2021. Instances
715
of Computational Optimal Recovery: Dealing with
716
Observation Errors. SIAM/ASA Journal on Uncer-
717
tainty Quantification, 9(4):1438–1456.
718
Markus Freitag, Ricardo Rei, Nitika Mathur, Chi-kiu Lo,
719
Craig Stewart, Eleftherios Avramidis, Tom Kocmi,
720
George Foster, Alon Lavie, and André F. T. Martins.
721
2022. Results of WMT22 metrics shared task: Stop
722
using BLEU – neural metrics are better and more
723
robust. In Proceedings of the Seventh Conference
724
on Machine Translation (WMT), pages 46–68, Abu
725
Dhabi, United Arab Emirates (Hybrid). Association 726
for Computational Linguistics. 727
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, 728
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua 729
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How 730
to Evaluate Reward Models for RLHF. In Interna- 731
tional Conference on Learning Representations. 732
Ira Gessel and Gérard Viennot. 1985. Binomial deter- 733
minants, paths, and hook length formulae. Advances 734
in Mathematics, 58(3):300–321. 735
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and 736
Maolin Wang. 2026. Whether or Where? Tail Cal- 737
ibration Signals Finite-Budget Reward Hacking in 738
Best-of-N Selection. arXiv:2610.34375. 739
Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, 740
Zhen Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie 741
Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan 742
Liu, and Maosong Sun. 2024. OlympiadBench: A 743
Challenging Benchmark for Promoting AGI with 744
Olympiad-Level Bilingual Multimodal Scientific 745
Problems. In Proceedings of the 62nd Annual Meet- 746
ing of the Association for Computational Linguistics 747
(Volume 1: Long Papers), pages 3828–3850. 748
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul 749
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja- 750
cob Steinhardt. 2021. Measuring Mathematical Prob- 751
lem Solving With the MATH Dataset. In Proceedings 752
of the Neural Information Processing Systems Track 753
on Datasets and Benchmarks, volume 1. 754
Arian Hosseini, Xingdi Yuan, Nikolay Malkin, Aaron 755
Courville, Alessandro Sordoni, and Rishabh Agar- 756
wal. 2024. V-STaR: Training verifiers for self- 757
taught reasoners. In First Conference on Language 758
Modeling. Also available as arXiv:2402.06457, 759
doi:10.48550/arXiv.2402.06457. 760
Aitor Lewkowycz, Anders Andreassen, David Dohan, 761
Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, 762
Ambrose Slone, Cem Anil, Imanol Schlag, Theo 763
Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy 764
Gur-Ari, and Vedant Misra. 2022. Solving Quantita- 765
tive Reasoning Problems with Language Models. In 766
Advances in Neural Information Processing Systems, 767
volume 35. 768
Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai 769
Fan. 2024. MARIO: MAth Reasoning with code 770
Interpreter Output – A Reproducible Pipeline. In 771
Findings of the Association for Computational Lin- 772
guistics: ACL 2024, pages 905–924. 773
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji- 774
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang 775
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork- 776
Reward-V2: Scaling Preference Data Curation via 777
Human-AI Synergy. In International Conference on 778
Learning Representations. 779
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and 780
Lingming Zhang. 2023. Is Your Code Generated 781
9
by ChatGPT Really Correct? Rigorous Evaluation
782
of Large Language Models for Code Generation. In
783
Advances in Neural Information Processing Systems,
784
volume 36.
785
LMArena. 2024. ppe-result-data. Hugging Face dataset,
786
revision e12638f.
787
LMArena. 2026. PPE: Scoring implementation.
788
GitHub repository, revision d10a92f.
789
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob
790
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and
791
Nathan Lambert. 2026. RewardBench 2: Advancing
792
Reward Model Evaluation. In International Confer-
793
ence on Learning Representations.
794
Charles F. Manski. 2003. Partial Identification of Prob-
795
ability Distributions. Springer, New York.
796
Albert W. Marshall, Ingram Olkin, and Barry C. Arnold.
797
2011. Inequalities: Theory of Majorization and Its
798
Applications, second edition. Springer.
799
Duy M. H. Nguyen, Archiki Prasad, Elias Stengel-Eskin,
800
and Mohit Bansal. 2025. LASeR: Learning to adap-
801
tively select reward models with multi-arm bandits.
802
In Advances in Neural Information Processing Sys-
803
tems, volume 38.
804
NVIDIA. 2025. AceMath-RewardBench. Hugging
805
Face dataset, revision 4dcc58e.
806
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack-
807
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju-
808
lian Michael, and Samuel R. Bowman. 2024. GPQA:
809
A Graduate-Level Google-Proof Q&A Benchmark.
810
In First Conference on Language Modeling.
811
Herbert John Ryser. 1957. Combinatorial properties
812
of matrices of zeros and ones. Canadian Journal of
813
Mathematics, 9:371–377.
814
Pranav Singh and Prashant Singh. 2026. What
815
Fixed-Rollout pass@k Evaluations Can Identify.
816
arXiv:2609.09245.
817
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.2-
818
1B. Hugging Face model card, revision b755d39.
819
Skywork AI. 2025b. Skywork-Reward-V2-Qwen3-
820
1.7B. Hugging Face model card, revision e51ea3e.
821
Michele Viola. 2026. Ninety-Six Percent Correct: What
822
an Evaluator’s Agreement with Reality Guarantees
823
About Decision Regret. arXiv:2611.41627.
824
Xiaoyang Wang, Tianrui Wang, and Christo-
825
pher C. Yang. 2026. The Harm Audits Can’t
826
See: How Reward-Model Bias Reaches Users.
827
arXiv:2612.02240.
828
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni,
829
Abhranil Chandra, Shiguang Guo, Weiming Ren,
830
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max
831
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang
832
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More
833
Robust and Challenging Multi-Task Language Un- 834
derstanding Benchmark. In Advances in Neural In- 835
formation Processing Systems, volume 37. 836
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu, 837
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and 838
Le Sun. 2025. Rethinking Reward Model Evaluation: 839
Are We Barking up the Wrong Tree? In International 840
Conference on Learning Representations. 841
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng 842
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong, 843
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui, 844
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com- 845
prehensively Benchmarking Reward Models in LLM 846
Alignment. In International Conference on Learning 847
Representations. 848
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha 849
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and 850
Le Hou. 2023. Instruction-Following Evaluation for 851
Large Language Models. arXiv:2311.07911. 852
A Proofs with partial pass information 853
A small linear program. Let zmi be the mass 854
of rows with m passes on which rank i passes, 855
resolving ties uniformly. For each judge use 856
0 ≤ zmi ≤ hm,
∑︂
i
zmi = mhm, xi =
∑︂
m
zmi. 857
With the reported columns, this gives at most 858
T(T + 1) allocation variables per judge. Each 859
set of r ranks satisfies (3) by the constraints on 860
z. Conversely, the flow in Theorem 1 gives the re- 861
quired variables by counting the assigned passes at 862
each rank, divided by the number of rows. Rational 863
optima suffice for our rational inputs. The dual up- 864
per bound (6) can be minimized over a to recover 865
the endpoint by linear programming duality. For 866
fixed multipliers on reported columns the remain- 867
ing maximization separates over m. Its optimum 868
fills the m largest residual coordinates. Combining 869
the positive and negative multipliers for a column 870
leaves the absolute error charge in (6). 871
Partial information. Suppose h0, . . . , hr−1 and 872
µ = TF1 are given. The undisclosed tail has mass 873
A = 1 −
∑︁
m<r hm. When A > 0 its mean is 874
q =
(︄
µ −
∑︂
m<r
mhm
)︄
/A. 875
Keep the reported bins. Split A between ⌊q⌋ and 876
⌈q⌉ to preserve the mean, using a single atom if 877
q is an integer. For each rank subset size s, the 878
average of min(M, s) on this tail equals min(q, s), 879
10
its largest possible value by concavity. This single
880
histogram thus contains all possible profiles in the
881
sense of (3), and is itself allowed. If A = 0 the
882
histogram is known. The same construction for
883
r = 0 proves the box case in Section 3.
884
What can be verified exactly? At each omitted
885
size we check both upper and lower bounds. To
886
establish a lead, combine rational coefficients with
887
the indicated disclosure. To refute it, provide pro-
888
files satisfying the capacity inequalities, exact pass
889
rate and every printed cell under nearest rounding
890
with ties to even. The flow proof allows clearing
891
denominators together across judges. At a fixed
892
finite row count the required degrees need not be in-
893
tegers. We do not count the remaining ambiguities
894
as proved attainable at that count.
895
The supplied checks classify both sides of the
896
thresholds zero, one percentage point of worst loss,
897
and the archived b. We do this separately for no
898
coverage information, exact coverage and the full
899
histogram. The checks require opposing witnesses
900
at each threshold, without exact attainment of lim-
901
iting endpoints.
902
Rounding coverage. For C printed as a percent-
903
age to two decimals, let C+ be the upper endpoint
904
of its rounding interval, capped at one. All com-
905
patible profiles satisfy xi ≤ C+. To maximize
906
the residual with sum µ, fill entries in decreasing
907
order of their coefficients up to C+, putting the re-
908
maining mass in the next entry. This gives an outer
909
bound even if C+ itself is infeasible. It proves all
910
316 positive signs, all eight leads above b and 406
911
choices within one pp. Counterexamples for the
912
exact C remain valid with this less informative re-
913
port. Thus none of the three counts changes under
914
rounding. The overall slot pass rate remains exact.
915
Why distinguish failed searches from ambigu-
916
ity? We initially reused only coefficients from
917
the table-only and full-histogram problems at inter-
918
mediate disclosures. The resulting sufficient counts
919
were
920
Extra bins Strict Of 58 ℓ > b
0 297 53 7
0, 1 310 55 8
0, 1, 2 316 57 8
0, 1, 2, 3 324 58 8
921
Here 0 means revealing h0 = 1 − C. The mid-
922
dle column counts successes among the measured
923
leads above the band. Only M1 at 24 separated the
924
last two rows. These counts describe one certificate
925
search and are lower bounds on what each disclo- 926
sure establishes. In particular, one could incorrectly 927
infer that all four bins were needed. Solving the 928
coverage problem directly, we find 19 more strict 929
certificates than in the first row, including all five 930
missing cases above the band. A reader can discard 931
additional information. Consequently at least 316, 932
316, 316 and 324 strict winners, respectively, fol- 933
low in these settings and all four resolve the same 934
58 signs. We examined these summaries, both 935
endpoints and bounds on truncated pass counts ret- 936
rospectively. 937
Checking M7. For the lower bound in Sec- 938
tion 4.1, the coefficient ratio w28,i/w16,i is non- 939
increasing over the support of w16 and equals 7/16 940
at rank two. This follows by canceling consecutive 941
binomials. At rank one, w28,1 − (7/16)w16,1 = 942
21/32. In percentage units the verified lower and 943
upper bounds are 944
21
32(77.075) + 7
16(76.155) − 3
32
61000
733 , 945
7
8(73.565) + 1
8
61000
733 . 946
The difference is 1242801/938240 pp. For the 947
looser bound replace 61000/733 by 84. The two es- 948
timates are independent of the number of replicated 949
rows. Run coverage.py to check these expres- 950
sions, all rank coefficients, the archived means and 951
the table-only counterexample endpoints. 952
An alternative sharpness proof for the table 953
alone. For each judge, write Si =
∑︁
a≤i xa and 954
S0 = 0. Take one uniform u ∈ [0, 1) shared across 955
judges and put yi = ⌊Si + u⌋ − ⌊Si−1 + u⌋. This 956
binary list has means xi. The total is ⌊µ + u⌋ for 957
every judge. Give each judge the same passing 958
slots to order as specified. Rational breakpoints 959
permit equally weighted rows. This construction 960
also suffices for any finite collection of alternative 961
orderings under that report. 962
B A third column on GPQA 963
Here are the three columns used by the conditional 964
check in the supplement. 965
Judge 29 30 31
Athene 48.32 48.27 48.21
Nemotron 47.24 47.32 47.39
966
Include the column at 29. We can cancel rank two, 967
F29 − 3F30 + 3F31 = F32 +
x4 − x3
4960
. 968
11
The estimates become 48.14 and 47.45, with all
969
others at most 45.92. The gap stays the same but
970
the error falls to 100/4960 + 7 · 0.005 pp. The
971
guaranteed lead rises to 0.579 pp. Both calculations
972
use the same answers for which the first sixteen
973
columns left the choice open.
974
How many late columns? For 1 ≤ m < T the
975
following finite difference gives an estimate,
976
Hm =
m
∑︂
s=1
(−1)s+1
(︃
m
s
)︃
FT−s.
977
The exact error is
978
FT − Hm = (−1)m xm+1 − xm
(︁T
m
)︁ .
979
Indeed, when excluding s answers, rank i + 1 or
980
worse wins precisely if all first i ranks are excluded.
981
This has probability
(︁s
i
)︁
/
(︁T
i
)︁
. Thus
982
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
983
Taking the mth forward difference at zero leaves
984
only the i = m term. With reporting error at most e,
985
add (2m − 1)e to the absolute error bound. At T =
986
32 and e = 0.005 pp, two, three and four columns
987
cost at most 0.217, 0.056, 0.078 pp respectively,
988
rounding up. Using a fourth column in this formula
989
amplifies rounding. A reader can always ignore it.
990
C Reproducing the GPQA completions
991
Original test. We pin the PPE result archive and
992
board (LMArena, 2024, 2026). Align question and
993
generator keys, verify identical grade vectors and
994
displayed pairs across models and check agreement
995
of all files with answer text. Exclude the verbosity
996
control. As in the source scorer replace each error
997
by the minimum valid value in its model file. This
998
affects four cells. For every allowable assignment
999
count passing wins using the right-hand tie rule.
1000
The original assignments reproduce the board.
1001
Score exchanges. Freeze the 4,330 distinct
1002
slots used by original comparisons, all repeated
1003
whitespace-normalized prompt and answer pairs
1004
and all rows with any score error, 4,445 slots in the
1005
union. For each model enumerate pairs of eligible
1006
unique extrema. Require equal pass counts and
1007
equal grades of the exchanged slots. A swap must
1008
place the high score strictly above the other row’s
1009
maximum and the low one below the first row’s
1010
minimum. It must change one row’s expected top 1011
grade by a full unit and the other’s by zero. We 1012
verify both possible display sides on every edge. 1013
All tie blocks and unedited scores remain fixed. 1014
The sixteen-column test. Use the same eligible 1015
exchanges, with both signs allowed. A mixed- 1016
integer program selects disjoint row pairs for a 1017
target change while keeping every rounded mean 1018
fixed. The candidate exchanges induce linear 1019
changes in the mean grade at each rank. We store 1020
only ordinals of those effects among sorted groups 1021
of eligible swaps, with a second index inside a 1022
group. Verification uses no optimization. Recon- 1023
struct each exchange, check disjointness, check the 1024
pair invariants separately by sign and recompute 1025
(1) exactly on every resulting column. Round each 1026
percentage to nearest with ties to even. The differ- 1027
ences in Figure 1 are computed before rounding. 1028
Completion A uses ten and eight exchanges, B uses 1029
21 and 36. The proof requires feasibility alone. No 1030
minimality or probability claim is attached to these 1031
particular counts. 1032
The unrounded leads at three are 1.701227 and 1033
1.703964 pp to six decimals. If each model agreed 1034
to three decimal places across assignments, their 1035
leads could differ by at most 0.002 pp. Distin- 1036
guishing these two constructions does not prove 1037
identification at higher precision. 1038
D What can exhaustive pairing identify? 1039
What is being ranked? A judge assigns each 1040
answer a score. Pair accuracy is the fraction of 1041
comparisons on which the judge prefers the passing 1042
answer to the failing one. Best-of-K accuracy, FK, 1043
is the probability that the judge’s highest-scoring 1044
answer passes when given K uniformly sampled 1045
slots without replacement. We average uniformly 1046
over tied maxima and then over rows. These are 1047
two leaderboards of judges. Each judge ranks an- 1048
swers within a row. 1049
D.1 A four-answer example 1050
Suppose the report gives the number of wins from 1051
each matching, with no details of who beat whom. 1052
Let a, b pass and c, d fail. Consider two possible 1053
orders for a judge, best first. The entries give the 1054
passing answers’ wins against each failure. 1055
a c d b c d d b a c c d
a 1 1 a 1 0
b 0 0 b 1 0
1056
12
Either perfect matching takes a diagonal or an an-
1057
tidiagonal. Each sums to one in both matrices.
1058
The winner among four changes from a to d. The
1059
second order rotates the first two slots to the end,
1060
costing one win for moving a and gaining one for
1061
moving c. Seeing individual comparisons would
1062
distinguish the orders.
1063
D.2 Which summaries survive pooling?
1064
The report. Fix at least two rows, each with P
1065
passes, N failures, T = P + N and P, N > 0.
1066
Assume strict scores. Each row contributes L pairs,
1067
using every pass L/P times and every failure L/N
1068
times for a common multiple L. Allow all assign-
1069
ments of these copies, independently across rows.
1070
A reader knows slot identities, grades, and one
1071
pooled total for each such test. The reader sees
1072
neither individual wins nor row subtotals.
1073
Theorem 2 (identification). Write y for a row’s
1074
binary grades in score order, C(y) for its number
1075
of passing wins on the complete P by N grid, and
1076
[y] for the grades on a circle, forgetting the starting
1077
point. The average of a function f(y) is determined
1078
for every report if and only if
1079
f(y) = aC(y) + b([y])
1080
for a constant a and an arbitrary function b. This
1081
holds even if we also disclose the multiset of all
1082
passing scores and that of all failing scores pooled
1083
across rows. For weighted sums of grades, exactly
1084
the weights affine in rank work. Among the FK,
1085
this leaves only F1 and F2.
1086
Why a circle? Draw the failures around a circle
1087
in score order and insert each pass in its gap. A
1088
swap of two opponents on one row changes the
1089
pooled total by a difference of four comparisons.
1090
Such differences reveal the distance between any
1091
two passes in units of intervening failures, mod-
1092
ulo N. This recovers all the gaps up to rotation.
1093
Averaging the reports also gives the sum of C.
1094
What remains hidden is where to cut each circle
1095
to read the scores from highest to lowest. Move a
1096
leading pass to the bottom. Every test loses L/P
1097
wins. Undo such a move on a different row and the
1098
reports stay fixed. The two moves can exchange
1099
the highest and lowest numbers between passes,
1100
preserving both score multisets. The two rows can
1101
have arbitrary grade orders, so any identifiable f
1102
must change by a constant under the first move,
1103
regardless of the other slots. The same holds for
1104
failures. Subtracting a multiple of C removes both 1105
changes, leaving only a function of the circle. Ap- 1106
pendix D.5 proves both directions and the claim 1107
about weights. 1108
What transfers. For varying grade counts, group 1109
totals by count. The theorem applies within mixed 1110
groups of at least two rows. Each row contributes 1111
(
(︁P
2
)︁
+ C)/
(︁T
2
)︁
to F2. This remains true with half 1112
credit for ties. The circular argument requires strict 1113
ranks (Appendix F). Averaging within-row AUC, 1114
C/(PN), equally over mixed rows weights them 1115
differently from F2. The reported PPE pairs use 1116
yet another weighting. 1117
D.3 Can we fix this by reporting each row? 1118
A lab might keep every matching total separately 1119
for each question, so errors cannot cancel across 1120
questions. This can still hide almost the entire 1121
result. 1122
Proposition (which questions are solved). Take 1123
n equally weighted questions with m passes and 1124
m failures each. Assume strict scores. Fix any 1125
integer 0 < a < m. There is one report giving a 1126
wins on every perfect matching of every question, 1127
plus both pooled score multisets, compatible with 1128
every nonempty subset of questions being solved 1129
at K = 2m. This is sharp. The largest score must 1130
win somewhere, and its grade is disclosed. 1131
Here is the mechanism. Write the grades from 1132
highest score down as two blocks, 1133
C = 1a
0a
, D = 0m−a
1m−a
. 1134
In CD the first a passes beat every failure. In 1135
DC every pass beats the last a failures. Either 1136
way every matching gives a wins. Only CD has a 1137
passing answer on top. Cycling the scores of the C 1138
blocks between questions switches the top grades 1139
while preserving both multisets (Appendix D.4). 1140
For example, take 16 questions and 32 slots. 1141
Judge A scores 15/16 and B scores 14/16 on ev- 1142
ery matching of every row. Yet either judge can 1143
solve 16 questions while the other solves one. In 1144
this synthetic example these fixed reports allow ei- 1145
ther judge to lead at every budget from three to 32. 1146
The individual pair outcomes would distinguish the 1147
rankings. 1148
D.4 Every nonempty set of solved questions 1149
Use a separate copy Ci, Di of the blocks from Ap- 1150
pendix D on each row. Give the slots distinct inte- 1151
13
ger scores decreasing across the entire sequence
1152
C1D1C2D2 · · · CnDn.
1153
Initially every row solves. To leave s solved, let
1154
r = n−s+1. For each i < r give row i the scores
1155
from Ci+1 in place of Ci, preserving grade and
1156
position within the block. Give row r the scores of
1157
C1. Leave every other block in place. For i < r,
1158
Di now outranks Ci+1, so exactly those r − 1 rows
1159
fail. Reindexing the rows of scores onto fixed slots
1160
of the same grades realizes any subset of size s. All
1161
matching totals remain a in each row.
1162
Conversely, even if the largest score occurs in
1163
multiple rows, one of its disclosed grades must oc-
1164
cur on top somewhere by strict within-row scoring.
1165
Thus at most 2n − 1 sets are possible. The largest
1166
possible range of full-pool accuracy given the two
1167
multisets is 1−1/n. Our report attains both bounds.
1168
With the same construction for each judge, their
1169
choices of solved sets are independent on the same
1170
answers.
1171
The two judges. For a row CD with T = 2m,
1172
let
1173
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
1174
Success requires sampling a leading pass or only
1175
trailing passes. Complementation gives 1 −
1176
Um−a(K) on DC. Average the two formulas with
1177
weights s/n, 1 − s/n. Setting n = m = 16 and
1178
a = 15, 14 respectively gives the following differ-
1179
ences in pp.
1180
Solved by A, B K = 2 3 8 32
16, 1 +3.23 +11.21 +41.40 +93.75
1, 16 +3.23 −1.79 −23.09 −93.75
1181
The supplemental patterns.py verifies all 32
1182
budgets directly by counting subsets, and verifies
1183
constancy across all matchings via identical rows
1184
or identical columns of each binary comparison
1185
matrix. This construction preserves only the stated
1186
reports. It does not preserve scores on specified
1187
pairs as in GPQA.
1188
D.5 Proof of Theorem 2
1189
Recovering a circular grade order. Keep the
1190
number of rows and their labeled slots fixed. Each
1191
pass beats a suffix of the failures in strict score
1192
order. Consequently the number of failures preced-
1193
ing each pass determines the linear grade sequence,
1194
even though the order of the passes among them-
1195
selves may be unknown. Modulo N these counts
1196
instead specify gaps between cyclically consecu- 1197
tive failures, up to a common choice of origin. 1198
Averaging over uniformly paired copies reveals 1199
the sum of C across rows up to the known factor 1200
L/(PN). We first show how to read the circle on 1201
a single row. 1202
Let Aij be the win of pass i against failure j, 1203
and let qi be the sum across that pass’s grid row. 1204
Compare two tests that exchange the opponents of 1205
passes i, h between failures j, ℓ. They agree every- 1206
where else. Such tests exist because after reserving 1207
the two edges one can freely pair all remaining 1208
copies. Summing the observed differences over ℓ 1209
gives 1210
∑︂
ℓ
(Aij − Aiℓ − Ahj + Ahℓ) 1211
= N(Aij − Ahj) − (qi − qh). 1212
Reduction modulo N eliminates the unknown first 1213
term. Now N − qi counts failures above i. Place 1214
the N failures around a circle. Set a reference pass 1215
in an arbitrary gap. The recovered differences say 1216
how many failure positions away to put every other 1217
pass. Only the grades matter, so the order of passes 1218
within a gap is immaterial. For example, with three 1219
failures the counts zero and three both place a pass 1220
between the last and first failures. The report re- 1221
covers this gap but does not reveal on which side 1222
of the cut the pass lies. If either grade occurs once 1223
there is only one circle. This proves sufficiency. 1224
Why the increment is constant. Write R for a 1225
left rotation by one. Select any grade words u, v 1226
with the given counts and with first slot passing. 1227
Assign distinct scores to the labeled slots of two 1228
rows to realize (u, Rv). Compare this with (Ru, v), 1229
moving the first slot of row one to the end and the 1230
last slot of row two to the front. All other rows 1231
agree. For the additional score disclosure choose 1232
the first moved score above all others and the sec- 1233
ond below all others. Exchange those two numbers. 1234
Both belong to passes, so the two pooled multi- 1235
sets agree. Every indexed test loses L/P wins 1236
on row one and gains exactly L/P on row two, 1237
since only comparisons involving the moved slots 1238
change. The two reports are identical. Identifica- 1239
tion of the mean of f implies 1240
f(Ru) − f(u) = f(Rv) − f(v). 1241
This common increment is d1. The same construc- 1242
tion with both leading slots failing yields d0, ex- 1243
changing the roles of the two grades. A full rotation 1244
14
gives Pd1 +Nd0 = 0. The corresponding changes
1245
in C are −N and P, so f − (d0/P)C is constant
1246
around each circle.
1247
Linear weights. Rotate a leading slot of a grade
1248
that occurs at least twice. The remaining slots
1249
contain both grades. Swapping a pass and a fail-
1250
ure anywhere in this tail must leave the rotation
1251
increment unchanged. Their coefficients in that
1252
increment are successive differences of the original
1253
weights. Hence all such differences are equal. The
1254
converse follows from C =
∑︁
i(T − i)yi −
(︁P
2
)︁
.
1255
The two-slot case is immediate. In (1) only the first
1256
two weight vectors are affine. □
1257
E Translation controls
1258
Use the WMT22 MQM segment scores (Freitag
1259
et al., 2022). A translation passes exactly when its
1260
segment MQM score is zero. Eligibility requires all
1261
metrics and grades for every retained machine out-
1262
put. Exclude references and the English–German
1263
outlier excluded by the archive. Keep duplicate
1264
slots and constant-grade segments. All six metrics
1265
score translations without a reference. The ros-
1266
ter is COMETKiwi, COMET-QE, MATESE-QE,
1267
MS-COMET-QE-22, REUSE and UniTE-src.
1268
Group documents and equal normalized sources
1269
across directions before a deterministic hash split.
1270
Exclude components linked by source to later
1271
WMT years previously studied. The final split has
1272
201 history and 195 assessment components. We
1273
knew results from other years. Freeze the historical
1274
choices and three-column designs before creating
1275
the short tables on the assessment panel. Give each
1276
procedure its own rounded columns and the exact
1277
pass rate. Lock recommendations before revealing
1278
omitted values. Check actual outcomes against the
1279
intervals. A second implementation reconstructed
1280
all 252 curve cells and all fifteen table audits.
1281
Historical decisions use 164,484 metric reads
1282
across mixed segments. A homogeneous segment
1283
has known grade under any selection. Average seg-
1284
ments equally per direction and directions equally
1285
for the primary contrast. Bootstrap the linked as-
1286
sessment components jointly with 20,000 draws,
1287
centering the pairwise differences at the sample
1288
values and taking the 95th percentile of the max-
1289
imum absolute deviation across metrics, budgets
1290
and directions. On assessment, UniTE-src leads in
1291
English–German and COMETKiwi in the other di-
1292
rections. All three leaders persist from two through
1293
the full pool.
1294
The grids at widths 13, 15 and 14 are (2, 6, 12), 1295
(2, 7, 14) and (2, 6, 13). Choose these by com- 1296
paring recovery bounds on all triples containing 1297
two. The alternative evenly spaced grid includ- 1298
ing endpoints gives worst loss bound 15.62 pp, and 1299
(2, 4, T) gives 22.86 pp. The reporting test required 1300
both a lower maximum bound and an increase in 1301
certified choices, with no direction losing more 1302
than one. The historical choice test required a gain 1303
of at least one point with positive lower interval 1304
endpoint. Both failed. 1305
F Examples and the observation model 1306
How large can the ambiguity get? Read the two 1307
hexadecimal integers 1308
8D707E905E5B845E 1309
87607EA05ED7814F 1310
as 64-bit strings, most significant bit first. For each 1311
string y, write r for its left rotation by eight slots. 1312
Make two questions. Judge A’s grade orders are 1313
y, 1 − r and judge B’s are r, 1 − y. Every word 1314
has 32 passes. On the first question move the first 1315
eight labeled slots to the bottom, and on the second 1316
move the last eight to the top. Each moved block 1317
contains four passes. The change on every perfect 1318
matching is zero on each question. Each top grade 1319
for A is one and each for B is zero. 1320
For an integer check let ai be the sum of A’s four 1321
bits at position i and 1322
dk =
64
∑︂
i=1
(ai − 2)
(︃
64 − i
k − 1
)︃
. 1323
Check 5000|dk| <
(︁64
k
)︁
for k = 1, . . . , 16. A’s 1324
accuracy is 1/2 + dk/(4
(︁64
k
)︁
), and B’s is its com- 1325
plement. The maximum departure from half on this 1326
prefix is 0.004988 pp or less. Only the displayed 1327
means are equal at all these budgets. 1328
Many good ranks do not remove the ambiguity. 1329
Take T = 4d and three questions. For each of the 1330
following words replace a bit by d distinct slots of 1331
that grade. The first two words are 1100, 1010. The 1332
third can be either 1001 or 0110. The difference is 1333
a balanced rotation preserving all matching totals. 1334
Mean grades in the four blocks are (1, 1
3, 1
3, 1
3) or 1335
(2
3, 2
3, 2
3, 0). Both are nonincreasing and have AUC 1336
3/4. The full-budget gap is 1/3. 1337
Mixed-grade ties. With two passes scored 5 and 1338
1 and three failures scored 4, 3 and 2, half of the 1339
comparisons are wins for any equal-exposure file. 1340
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
Tying all five scores gives the same half-credit re-
1341
port. The expected top grade changes from 1 to 2/5.
1342
Tied credits can therefore break the circular-word
1343
lemma. For the constructions we need only the for-
1344
ward fact that a rotation at a tie boundary shifts each
1345
file by the same amount. Moving one complete tied
1346
block is equivalent to moving its members with a
1347
strict internal priority and restoring their ties. Their
1348
internal pair outcomes are unchanged and cancel.
1349
G Choosing which columns to print
1350
Fix a set of columns, exact F1 and a rounding al-
1351
lowance of 0.005 pp per entry. Let BK be the
1352
smallest possible worst absolute error estimating
1353
one judge’s FK over all reports and binary pan-
1354
els of arbitrary size. This differs from ρj, which
1355
concerns a given table.
1356
Theorem 3 (decision loss). For even T and at
1357
least two judges, the smallest worst-case loss of a
1358
deterministic choice at K is 2BK. This holds even
1359
with half the slots passing on every row.
1360
Choosing the largest estimate costs at most 2BK.
1361
For the lower bound give every judge the same re-
1362
port and place opposite extremes on two of them
1363
(Appendix H). Even revealing every indexed pair
1364
total alongside powers of two through 64 can leave
1365
worst-case loss above 7.7 pp at K = 50 on syn-
1366
thetic pools (Appendix H).
1367
Theorem 4 (column count). For fixed locations
1368
the fewest rounded columns beyond F1 giving
1369
maxK BK ≤ 0.05 pp is ten at T = 32 and eleven
1370
at T = 64. The latter has a unique minimizer of
1371
maxK BK,
1372
2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63.
1373
This grid omits 64 but guarantees decision loss at
1374
most 0.062 pp at any budget (Table 2). The last
1375
observation nearly isolates rank one. The others
1376
help remove the effect of rank two.
1377
How we verify the optimum. For exact reports, 1378
moving an observation toward a missing budget 1379
without crossing another observation cannot hurt 1380
recovery there. The analogous claim is false with 1381
rounding. Our proof uses the exact result to lower- 1382
bound whole ranges of choices and adds a pertur- 1383
bation valid throughout each range. Appendix I 1384
proves the ordering lemma and describes the finite 1385
certificates. Arithmetic verification relies on that 1386
lemma. 1387
H Recovering a curve and selecting a 1388
judge 1389
Full statement of Theorem 3. Let S be the m 1390
reported locations in addition to the exact F1. Let 1391
each report have absolute error at most e, with 1392
e = 1/20000 for the printed percentages. Take 1393
the supremum over arbitrary mixtures of rows. Let 1394
D = S ∪ {1} and v(c) = wk −
∑︁
s∈D csws. The 1395
minimax error for the whole curve is maxk Bk, 1396
where 1397
Bk = min
c
{︄
1
2∥v(c)∥1 + e
∑︂
s∈S
|cs|
}︄
(7) 1398
= max
z
wkz subject to 1399
∥z∥∞ ≤ 1
2, w1z = 0, |wsz| ≤ e (s ∈ S). 1400
For J ≥ 2 judges with independent permissible 1401
scores on common balanced pools of even width, 1402
the minimax loss relative to choosing the best judge 1403
at k is 2Bk for a deterministic reader and 2(1 − 1404
1/J)Bk in expectation for a randomized one. 1405
Proof. The scalar duality is a specialization of 1406
optimal recovery with noisy information (Ette- 1407
had and Foucart, 2021). Estimate Fk by 1/2 + 1408
∑︁
s∈D cs( ˆ︁
Fs − 1/2). Applying the residual to 1409
x − 1/2 and bounding the report errors gives (7). 1410
Linear program (LP) duality yields the maximum. 1411
The profiles 1
21 ± z have indistinguishable reports 1412
centered at 1/2. For literal rounding, shrink z 1413
slightly toward zero to avoid boundaries. Hence 1414
the error is a supremum under either convention. 1415
Any rational profile is realizable by a finite mix- 1416
ture of binary lists. For these two profiles and even 1417
T, each question can have exactly T/2 passes. Ver- 1418
tices of the box with this sum are binary since two 1419
fractional coordinates can be perturbed in opposite 1420
directions and one is impossible. Clear denomina- 1421
tors and rank the same labeled slots strictly. The 1422
lower example can require many questions. 1423
16
Choosing the largest estimate loses at most 2Bk.
1424
Place the high profile on the judge selected least
1425
often, the low profile on all others. This gives
1426
both lower bounds. A matching randomization
1427
assigns probability proportional to the excess of
1428
each estimate over a threshold chosen so that the
1429
excesses sum to 2Bk as shown below. □
1430
The all-half transcript also proves that determin-
1431
istic adaptive requests cannot reduce worst-case
1432
curve error. Follow that transcript, then apply the
1433
lower bound to the resulting grid. This excludes
1434
a publisher who sees the values first and uses the
1435
locations themselves to encode extra information.
1436
If all pair files are also available. The error can
1437
improve, but in the worst case by at most a factor
1438
two beyond free exact F1, F2 for any fixed grid on
1439
balanced binary pools. The sharp formula replaces
1440
the residual norm by a maximum over rotations
1441
(Appendix H). For example, even with every in-
1442
dexed file and rounded powers of two up to 64,
1443
worst-case error at K = 50 exceeds 3.85 pp. The
1444
following table-only results require no pair reports.
1445
Randomization in Theorem 3. Write B = Bk
1446
and let cj estimate judge j within B. If B = 0
1447
choose a maximizer. Otherwise choose τ so that
1448
∑︁
j(cj − τ)+ = 2B, and take pj = (cj −
1449
τ)+/(2B). Against any true best judge i the ex-
1450
pected loss is at most
1451
ci −
∑︁
j pjcj + 2B(1 − pi)
1452
≤ τ −
∑︁
j pjcj + 2B
1453
= 2B(1 −
∑︁
j p2
j ) ≤ 2B(1 − 1/J).
1454
The error on i enters with weight 1 − pi. This
1455
explains the improvement over simply taking the
1456
largest center. On a particular table the random-
1457
ized robust rule minimizes over the simplex the
1458
maximum over i of (1 − pi)Ui −
∑︁
j̸=i pjLj. The
1459
common construction of Section 3 proves sharp-
1460
ness when only the table, T and common F1 are
1461
known. Additional constraints on the rows may
1462
tighten it.
1463
Compatibility with every indexed file. Use a
1464
common even T, P = N = T/2, strict rankings
1465
and a fixed display grid. Include 1, 2 as free exact
1466
reports. The first follows from class counts, the
1467
second from the complete indexed table. Give the
1468
remaining locations tolerance es and set e1 = e2 =
1469
0. Let Rc be rotation by c and define
1470
D = conv{(I − Rc)y},
1471
over all 0 ≤ c < T and balanced binary words. For 1472
difference vector d the exact minimax error is 1473
Bfile
k = 1
2 max
d∈D
wkd subject to 1474
|wsd| ≤ 2es (s ∈ D). (8) 1475
Indeed two admissible arrays have difference in D 1476
by Theorem 2’s proof. Maximize this difference 1477
and divide by two for the midpoint bound. 1478
For attainability, realize any rational mixture us- 1479
ing the two orders y, Rcy on the same slots. Add a 1480
twin with orders 1 − Rcy, 1 − y, a reverse rotation. 1481
This centers the profiles at 1
21 ± d/2. Changes 1482
on any row are constant across assignments. The 1483
constraint w2d = 0 makes these changes cancel 1484
in the aggregate since every question has the same 1485
counts. Both arrays now admit the same all-half nu- 1486
merical table. Rational shrinkage deals with literal 1487
rounding. This also supplies a common two-valued 1488
transcript for the decision lower bound. 1489
To evaluate the LP, put mixture mass λc on ro- 1490
tation c. Write d =
∑︁
c(I − Rc)ac, 0 ≤ aci ≤ λc, 1491
∑︁
i aci = Pλc,
∑︁
c λc = 1. Sufficiency follows 1492
by the fixed-sum vertex argument. In the dual of 1493
(8) replace the norm in (7) by the support function 1494
hD(v), the largest sum of P entries of v − R⊤
c v 1495
maximized over c. The resulting predictor uses 1496
the midpoint of the range of the residual on each 1497
observed circle, averaged over questions, plus the 1498
linear combination of reports. The maximum range 1499
over circles equals hD(v). 1500
For the same exact F1, F2 and other tolerances, 1501
1
2Bk ≤ Bfile
k ≤ Bk. Indeed any table-only witness 1502
z gives a mixture of balanced words with mean 1503
1/2 + z. Use these words and their uniform ro- 1504
tations, whose mean is 1/2. This gives d = z in 1505
(8). At T = 64, k = 50, with powers of two and 1506
free exact F1, F2, the primal and dual certificates 1507
put 100Bfile
k strictly between 3.85904 and 3.85905. 1508
The comparison is for worst-case transcripts. For 1509
two judges give both the same matching reports 1510
and printed columns. Each can independently take 1511
either of the two compatible score orders on the 1512
same labeled answers. Give the lower profile to 1513
the judge chosen by the deterministic rule and the 1514
higher one to its rival. Their gap approaches 2Bfile
k , 1515
exceeding 7.7 pp in this example. This argument 1516
applies to equal reported values across judges. An 1517
actual report can be more informative. 1518
17
I Verifying the optimal designs
1519
How to prove optimal placement. There are
1520
over 127 billion ten-column choices at 64. We can
1521
reject entire ranges at once. In reverse rank order
1522
W has nonnegative minors (Gessel and Viennot,
1523
1985). This gives an ordering result for exact obser-
1524
vations. Moving a reported budget toward a target
1525
without crossing any other report can only decrease
1526
or preserve the target’s worst error. We prove this
1527
below using signs of interpolation coefficients.
1528
The result can fail with rounding. Instead con-
1529
sider a range of ordered grids with a common
1530
omitted k in a gap. Move each observation as
1531
close as possible to k within the range. An exact-
1532
observation lower bound b at this closest grid works
1533
throughout the range. To restore rounding, pick a
1534
perturbation h with zero mean, ∥h∥∞ ≤ 1/2 and
1535
|wsh| ≤ e for every possible report in the range.
1536
Then
1537
Bk ≥ (1 − 2∥h∥∞)b + |wkh|.
1538
Indeed, scale the noiseless witness for each grid
1539
and add ±h with matching sign. The result satisfies
1540
all constraints of Theorem 3.
1541
Splitting unresolved ranges recursively gives a
1542
proof with 497 leaves for ten columns and 1,582
1543
for eleven. Rational predictors bound the error
1544
above at every k. All leaves match or exceed this
1545
bound somewhere, with equality confined to the
1546
proposed grid. Two separate programs check the
1547
finite certificates using exact arithmetic conditional
1548
on the following analytic argument.
1549
We give the proof underlying the small certifi-
1550
cates for Theorem 4. In this section columns run
1551
in reverse rank order j = 0, . . . , T − 1. After
1552
positive row scaling, W becomes the upper Pas-
1553
cal matrix Pij =
(︁j
i
)︁
with zero-based row index
1554
i. It is totally nonnegative (Gessel and Viennot,
1555
1985). Indeed P = exp U for the upper shift with
1556
Ui,i+1 = i+1. Every minor of I+U/n is nonnega-
1557
tive since only the ordered matching can contribute.
1558
Apply Cauchy–Binet to (I + U/n)n and pass to
1559
the limit.
1560
A common signed extremizer. Fix reported
1561
rows D, including 1. For any row v, minimize
1562
the norm of v −
∑︁
s∈D csws in ℓ1. There is a min-
1563
imizing choice interpolating v on |D| columns J
1564
with positive determinant. The set of minimizers
1565
is a nonempty compact polytope by full rank. At
1566
an extreme point, if fewer than |D| independent
1567
residual coordinates vanish, perturb the coefficients 1568
along a nonzero direction preserving those zeros. 1569
The objective is locally affine along this line. Both 1570
small displacements would remain optimal, a con- 1571
tradiction. 1572
Write RJ (v) for the residual interpolating on 1573
such a basis, a linear function of v. Put σ(u) = 1574
(−1)|{s∈D:s>u}|. With u and j appended last, 1575
RJ (wu)j =
det W(D,u),(J,j)
det WD,J
. 1576
Thus all σ(u)RJ (wu) have the same weak sign in 1577
each coordinate, determined by sorting j into J. 1578
Choose a minimizing basis J for the sum v = 1579
∑︁
u/
∈D σ(u)wu. Denote the noiseless radius at u 1580
by bu. Duality gives 1581
max
∥z∥∞≤1/2, WDz=0
vz = 1
2∥RJ (v)∥1 1582
= 1
2
∑︂
u/
∈D
∥RJ (wu)∥1 1583
≥
∑︂
u/
∈D
bu. 1584
The reverse inequality follows by maximizing sep- 1585
arately. Hence one witness attains every signed 1586
maximum, allowing zero minors. 1587
Moving a report. Replace s in D by s′ strictly 1588
between s and target k without crossing another 1589
reported row. Use the new common witness z′, 1590
negated if necessary to maximize wkz′. Then wsz′ 1591
has weak sign given by the parity of the new num- 1592
ber of reports strictly between s and k. In the old 1593
minimizing interpolant of wk, Cramer’s rule shows 1594
cs has weak sign given by the old parity, by replac- 1595
ing row s with row k and sorting. To see the sign 1596
directly, sorting D after replacing s with k requires 1597
one interchange per intervening observation. The 1598
denominator determinant is positive, and the sorted 1599
numerator is nonnegative. For z′, the signs at s and 1600
k differ by the parity of the locations between them 1601
in the new grid, by the formula for σ above. As s′ 1602
lies strictly inside that interval, the parities differ 1603
by one. This gives cswsz′ ≤ 0, also when either 1604
factor vanishes. Thus 1605
bk ≥ (wk −
∑︁
d∈D cdwd)z′ = b′
k − cswsz′ ≥ b′
k. 1606
Move the innermost locations first on each 1607
side. The conclusion concerns noiseless re- 1608
ports. With rounding, take T = 15, tar- 1609
get 11 and all other budgets observed except 1610
18
6. Moving the observation at 5 to 6 in-
1611
creases the radius from 28624961/260988000000
1612
to 34775239/316725500000 at the paper’s toler-
1613
ance.
1614
Certificate format. A node represents ordered
1615
integer locations ai ≤ si ≤ bi with strictly in-
1616
creasing endpoint tuples. Split one coordinate at an
1617
integer, propagating order constraints toward ear-
1618
lier or later coordinates. In a leaf, bi < k < ai+1,
1619
with sentinels 1, T + 1. The closest locations are
1620
b1, . . . , bi, ai+1, . . . , am. Store a noiseless witness
1621
at those locations and optionally a second direction
1622
covering every possible observation in the leaf. The
1623
inequality above gives an exact lower bound. Only
1624
validity of each witness is needed. For the pro-
1625
posed optimum store a rational coefficient vector at
1626
every budget and check (7) by summing absolute
1627
residuals. Partition coverage, the unique binding
1628
leaf and every numerical comparison use integer
1629
or rational arithmetic. A second implementation
1630
counts increasing tuples by dynamic programming
1631
and reconstructs the null vectors by a different elim-
1632
ination procedure.
1633
The optimal remaining locations in Table 2
1634
are (2, 3, 5, 7, 12, 19, 29, 42, 54, 63) at (T, m) =
1635
(64, 10), (2, 3, 5, 7, 10, 16, 21, 28, 32) at (32, 9)
1636
and (2, 3, 4, 6, 9, 13, 18, 24, 29, 32) at (32, 10).
1637
Deleting columns cannot improve the minimax
1638
guarantee. The exact optima at consecutive counts
1639
therefore prove both thresholds.
1640
J Tightening a real table
1641
A five-level judge. The eight Predicted means
1642
for each rubric in Abdaljalil et al. (2026) use fixed
1643
scores, common candidate qualities and uniform
1644
tie priority. The Observed columns use random
1645
replays. We only use the expected values as interval
1646
constraints. Their quality scale runs from 0 to 100.
1647
In this section use original quality points. Within
1648
a prompt the mean-grade profile for one rubric is
1649
constant on at most five consecutive blocks. Its
1650
average over prompts can have many more blocks.
1651
For target K = 5, bound a compet-
1652
ing rubric minus Strict from above. The
1653
lists below give coefficients in millionths on
1654
2, 4, 8, 16, 32, 64, 128, 256, 1 in order. Use the first
1655
list for Lenient or Moderate, and the second for
1656
Strict.
1657
−94728 750185 446976
−176489 91374 −44650
16801 −3846 16495
117390 −783022 −421900
159682 −80547 38702
−14422 3284 −16495
1658
Let the coefficient vectors after scaling be a, b. Use 1659
residuals r = w5 −
∑︁
akwk and s = −w5 − 1660
∑︁
bkwk. The singleton terms cancel exactly. Each 1661
printed cell contributes its coefficient times the 1662
printed mean plus 0.01 times the absolute coef- 1663
ficient. 1664
For a residual r let H(r, h) be 100 times the 1665
maximum of r · y over binary words with at most 1666
five runs and first run of length at least h. This 1667
bounds the residual for a prompt whose top tie 1668
block has size at least h. Indeed a profile divided 1669
by 100 is an average of binary words obtained by 1670
thresholding at a common uniform level, which 1671
can only merge blocks. Compute H by scanning 1672
bits, keeping the last bit and number of changes, 1673
forbidding a change on the first h positions. 1674
For Lenient versus Strict, adding H(r, 1) + 1675
H(s, 1) to the cell contributions gives an upper 1676
bound below −1.7654. For Moderate, the reported 1677
median top-score frequency is 0.490. Even allow- 1678
ing 0.001 of display error, at least ten prompts have 1679
a top block of size 125 or larger. Replace H(r, 1) 1680
by (H(r, 1) + H(r, 125))/2. This gives an upper 1681
bound below −0.0258. Thus the protocol and ta- 1682
ble settle the five-candidate decision. Assuming 1683
nearest rounding, using ±0.005 on all eight means 1684
instead would suffice even without the median. 1685
Why three is genuinely different. The supple- 1686
ment gives two explicit synthetic panels using the 1687
same 20 sets of 256 integer qualities. They sat- 1688
isfy all 24 printed expectations within 0.004 points, 1689
the score-five frequency statistics of Table 7 to 1690
displayed precision, and the five reported point 1691
gains. We use the table’s single Strict prompt 1692
without a score of five. We do not impose replay 1693
outcomes or bootstrap intervals. The two panels 1694
have the same score block sizes, the same Lenient 1695
and Moderate assignments and F1 = 6861/256. 1696
At three draws, Lenient scores 27.42316, Moder- 1697
ate 28.57794, and Strict scores either 28.52526 or 1698
28.59156 (rounded). Thus the unresolved winner 1699
can change even with a known singleton mean and 1700
common grades. 1701
For replication, the construction records block 1702
sizes and quality sums, which suffice because the 1703
19
selection probability of ranks a + 1 through b is
1704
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
1705
Each prompt’s common multiset uses 52 grades
1706
of 100, 171 zeros, one 61 and sixteen pairs sum-
1707
ming to 100 apiece. For each rubric assignment,
1708
represent every block other than its largest by the
1709
quotient in hundreds, one pair member equal to the
1710
remainder and enough zeros. There are at most four
1711
such blocks per assignment and four assignments
1712
total, so distinct pairs suffice. Check supply of
1713
hundreds and zeros separately for each assignment.
1714
Assign all remaining items to its largest block. This
1715
verifies simultaneous realization on common slots.
1716
A difference table. For Wang et al. (2026) let d
1717
be the grade profile under the SAE reading minus
1718
that under the AAVE reading. Positive differences
1719
are losses from switching to the latter. Common
1720
grades imply
∑︁
i di = 0. Optimize with x = (d +
1721
1)/2, F1 = 1/2 and reports (1 + ys)/2 where ys
1722
is a printed difference expressed as a probability.
1723
Transform the tolerance of 0.01 pp by the same
1724
factor of two. This method certifies 22 positive
1725
and zero negative omitted signs. It allows more
1726
profiles than those arising from the actual prompts,
1727
so a failure to certify does not establish a possible
1728
reversal under their full protocol.
1729
K What monotonicity buys
1730
Suppose x1 ≥ · · · ≥ xT and the distribution of
1731
passes P per question is known. Set ci = Pr(P ≥
1732
i) and let Zi, Ci be prefix sums of x, c starting
1733
at zero. The convex hull of possible profiles be-
1734
fore imposing order is the convex hull of permuta-
1735
tions of c. Indeed its support in direction v is v↓c,
1736
achieved by placing each question’s passes at the
1737
largest coordinates of v. By majorization (Marshall
1738
et al., 2011), feasibility with order is concavity of
1739
Z, Zi ≤ Ci, and equality at T. The exact F2 fixes
1740
the area
∑︁
i<T Zi =
(︁T
2
)︁
F2.
1741
For the simultaneous upper envelope keep the
1742
first h coordinates of c and replace the rest by their
1743
average, h = 0, . . . , T − 1. These profiles have
1744
nondecreasing areas covering the two extremes.
1745
Interpolate two successive profiles to hit the desired
1746
area. For the lower envelope instead keep the last
1747
h coordinates and average the leading block. Both
1748
constructions are mixtures of permutations of c.
1749
Let Z+ be the upper construction mixing h−1, h
1750
retained coordinates. For any competitor Z, the
1751
difference Z+−Z is nonnegative through h−1 and
1752
convex from h through T where it vanishes. Once 1753
negative, it cannot become positive again. It has 1754
zero sum, so all its prefix sums are nonnegative. For 1755
the lower solution, Z−Z− is concave on [0, T −h], 1756
starting at zero, and nonpositive afterward. The 1757
same prefix argument applies. Two summations 1758
by parts pair these prefix sums with nonnegative 1759
second differences of wK for every K ≥ 3. This 1760
proves simultaneous optimality. Rational mixtures 1761
can require replication, so the interval may narrow 1762
with the exact number of questions fixed. 1763
This sensitivity analysis conditions only on the 1764
two means and histogram, without the indexed files. 1765
Four of the 120 profiles, all from MBPP+, have no 1766
nonincreasing profile matching both means and the 1767
histogram. Of the 116 compatible inputs, 102 have 1768
their entire measured curve inside the envelopes. 1769
On the 16 with monotone measured profiles the 1770
median full-budget half-range is 9.25 pp and ex- 1771
ceeds the field-wide prompt band in 15 cases. The 1772
construction was checked against separate LPs for 1773
all 7,032 nontrivial endpoints. 1774
Variation sensitivity. For each archived profile 1775
x let V (x) =
∑︁
i<T max(0, xi+1 − xi). Take 1776
each judge’s measured value as an upper limit. 1777
Add that constraint to the short table for this 1778
judge alone, without histogram information. The 1779
archived bounds certify 461 signs and give 46 min- 1780
imum leads above the paired band. This is an opti- 1781
mistic sensitivity analysis. A new reader generally 1782
lacks the limit. The checker recomputes V and 1783
uses saved interval endpoints for this comparison. 1784
L Data and empirical protocol 1785
PPE. For each of five tasks we use 13 scalar 1786
judges and the 32-answer pools in the pinned re- 1787
lease (Frick et al., 2025; LMArena, 2024, 2026). 1788
We include MATH, MMLU-Pro, GPQA, MBPP+ 1789
and IFEval (Hendrycks et al., 2021; Wang et al., 1790
2024; Rein et al., 2024; Austin et al., 2021; Liu 1791
et al., 2023; Zhou et al., 2023). For the census 1792
alone we exclude rows with recorded scoring er- 1793
rors across the input field and retain the archive’s 1794
per-slot scores. The five sampled pairs in a PPE 1795
file can touch at most ten of the 32 slots. Con- 1796
sequently even a complete reconstruction of that 1797
file is a different disclosure from Theorem 2. The 1798
GPQA rematching check uses the original file pro- 1799
tocol including error handling. 1800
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
AceMath. Our four panels are College Math, En-
1801
glish GaoKao 2023, Minerva Math and Olympiad-
1802
Bench (NVIDIA, 2025; Liao et al., 2024;
1803
Lewkowycz et al., 2022; He et al., 2024). Each
1804
problem pools 64 solutions from eight generators.
1805
No verified slot-to-generator mapping is assumed.
1806
We retain the two archived AceMath judges at 7B
1807
and 72B. We score the same answers using Sky-
1808
work Reward V2 Qwen3 1.7B and Llama 3.2 1B
1809
(Liu et al., 2026; Skywork AI, 2025b,a). We use
1810
native chat formatting, bfloat16 inference and the
1811
scalar head at the last nonpadding token. We check
1812
the 8,192-token ceiling and audit batched scoring
1813
against single-example inference. Historical scorer
1814
truncation cannot be excluded.
1815
GSM8K and MATH. The verifier release (Boro-
1816
bia et al., 2026b,a,c) provides aligned bfloat16
1817
scores, four seeds of eight slots per question and
1818
archived grades. We retain the supplied scalar, the
1819
minimum over step rewards for PRM. In the origi-
1820
nal Qwen2.5-1.5B setting we compare PRM, three
1821
sizes of Skywork (1.7B, 4B, 8B), its Llama 8B vari-
1822
ant and Tulu 8B. The panels are GSM8K (Cobbe
1823
et al., 2021) and a deduplicated MATH test and
1824
MATH500 union. M1 adds Skywork Llama and
1825
Tulu to the two judges in M7. M7 changes the gen-
1826
erator, question sample and token cap together. Its
1827
generator shares a model lineage with PRM. The
1828
paired Llama panels use PRM and Skywork 4B on
1829
held-out IDs from the earlier split with a different
1830
prompting protocol. These small panels overlap
1831
earlier questions by design. 1832
RewardBench 2. For RB2 (Malik et al., 2026; 1833
Allen Institute for AI, 2025b,a) we retain ordinary 1834
four-answer items with one designated positive and 1835
common coverage for 17 scalar judges, exclud- 1836
ing the ties subset. Success means retrieving the 1837
reference, a narrower interpretation than mathemat- 1838
ical correctness. Judge families include OffsetBias, 1839
WorldPM, Skywork, InternLM2 and QRM. 1840
Screen and splits. Outside PPE use the first 1841
scalar for any repeated answer text within a ques- 1842
tion. Keep every slot, check that repeated labels 1843
agree and exclude incomplete rows across a field. 1844
To separate questions, normalize strings with Uni- 1845
code NFKC, case folding and collapsed spaces. 1846
Link matching strings and pairs with at least 85% 1847
containment of the smaller set of token four-grams. 1848
Use equality of gram sets below five distinct grams. 1849
Form connected components, remove those linked 1850
to PPE and select one hashed representative per 1851
eligible component in an ordered enrollment. Split 1852
the original panels within each source into approxi- 1853
mately 20% pilot, 40% selection and 40% deploy- 1854
ment by deterministic hashes. Table 3 uses deploy- 1855
ment rows for these panels, also for the four-task 1856
transfer. The transfer predictions concerned loss 1857
below one point on each task, and a common sign 1858
certificate on at least 80% of its judge pairs. Across 1859
the four panels the sign certificate held for 29 of 33 1860
pairs, with 5/6 on GaoKao, 5/6 on Minerva, 6/6 on 1861
OlympiadBench and 13/15 on MATH extra. The 1862
21
former failed on GaoKao.
1863
For M1 and M7 require no link to any prior
1864
question including exclusions. Resolve overlap
1865
between settings by a separate hash. This retains
1866
1,000 of 1,060 and 733 of 1,000 respectively. All
1867
enrolled rows had usable aligned scores. No pilot
1868
subset was used to tune the grids. We use two
1869
halves in salted hash order for the sensitivity and
1870
cost exercises. Text screening can merge similar
1871
questions and miss paraphrases. No claim of lack
1872
of training-set contamination follows.
1873
Uncertainty. For the census take 4,096 paired
1874
bootstrap draws per panel. Resample question
1875
clusters within strata, keeping all associated candi-
1876
date slots and judges together. In PPE a repeated
1877
prompt can have several generator rows. Compute
1878
the 95th percentile of the maximum absolute cen-
1879
tered change in any pairwise gap across all budgets
1880
within a panel. A reversal clears this band if the gap
1881
exceeds its width in each direction somewhere. For
1882
comparison with single-judge recovery radii use
1883
the maximum absolute centered change in a judge’s
1884
accuracy over budgets and judges. These are dif-
1885
ferent uncertainty scales. We report no confidence
1886
statement simultaneous over panels.
1887
Paired reporting audit. Why the short-table
1888
count is sharp. We withhold everything except
1889
T, exact F1 and rounded columns. In particular
1890
the reader is not given the row count, individual
1891
pass counts, prompt band or identities. The LP
1892
has rational endpoints. To respect literal ties-to-
1893
even rounding, take any rational convex combina-
1894
tion with a positive, arbitrarily small weight on
1895
the archived profile. Each reported value now lies
1896
inside its cell or on an endpoint already rounded
1897
to that cell. Hence the closed-interval optimum
1898
is the exact supremum. Any strict loss below it
1899
can be exceeded. Apply the common u construc-
1900
tion (Appendix A) to these profiles for every judge.
1901
With a fixed histogram the convex combination still
1902
obeys all capacity inequalities. Use Theorem 1 in-
1903
stead. Even multiple alternative rankings can share
1904
the same synthetic questions by taking the union
1905
of their breakpoints. There is no claim that these
1906
questions match the archive.
1907
Counting decisions. Compute r =
1908
minj(maxi̸=j Ui − Lj). For r < 0 a strict
1909
winner follows. For r > 0 every choice can
1910
lose. None of our 515 cases has r = 0. Of the
1911
264 positive cases, 260 exceed 0.1 pp and 183
1912
exceed 1 pp. Of 242 common omissions under 1913
Powers and Design, the counts above 0.1 pp are 1914
103 and 46. At 25 on IFEval the infimum of loss 1915
guarantees is 7.13896 pp to five decimals. The 1916
original-row construction in Section 4.3 makes no 1917
claim of attaining this supremum. For the short 1918
table we find 244 omissions with no certificate and 1919
g ≤ b, 20 with no certificate and g > b, 213 with a 1920
certificate and g ≤ b, and 38 with a certificate and 1921
g > b. 1922
The interpolation count uses integer compar- 1923
isons. For adjacent powers a, 2a let d, e be the 1924
displayed winner-minus-rival differences at these 1925
powers in units of 0.01 pp, using the actual win- 1926
ner at K between them. The signs of linear and 1927
log-linear interpolation are respectively the signs 1928
of (2a − K)d + (K − a)e and 2d(K/a)e−d − 1. 1929
Both are strictly positive against every rival at each 1930
omission. Verify the interpolation signs and all per- 1931
judge primal and dual witnesses with sharp.py. 1932
Prompt bands. For a retrospective count, use the 1933
census rows in Table 3. Keep the single pass rate 1934
exact. Allow half a unit of rounding in percent- 1935
ages printed to two decimals. For each model and 1936
budget use the unrestricted bounds of Section 3. If 1937
the leader in the full data is j, write g for its mea- 1938
sured advantage and ℓ = Lj − maxi̸=j Ui for the 1939
guaranteed lead. Use the same panel-wide paired 1940
half-width b for every report. On an event where 1941
all pair differences are estimated to within b, the 1942
corresponding population lead is at least ℓ − b. The 1943
bootstrap approximates this event under prompt 1944
resampling. It cannot address a change in the gen- 1945
erator or task. The width is additional information 1946
from the full archive. A reader cannot compute it 1947
from the rounded table alone. 1948
For 32 slots compare 2, 4, 8, 16, 32 with 1949
2, 5, 10, 20, 30 on their 22 common omissions. The 1950
two grid columns count sizes with ℓ > b. Ap- 1951
pendix M counts losses bounded by 0.1 pp. Here 1952
even a possible tie precludes a strict certificate. The 1953
remaining eight 32-slot panels give zeros on both 1954
grids. No confidence level is asserted over differ- 1955
ent panels. These counts were formed after seeing 1956
the results, using the saved interval endpoints and 1957
paired bands. This analysis is distinct from the 1958
prespecified masked tests. 1959
g > b Powers Design
M1 16 1 6
M7 18 0 5
L-G 17 1 4
1960
22
Across all 515 powers-of-two omissions, subtract
1961
the runner-up’s interval from the winner’s. The me-
1962
dian half-width is 2.34 pp. It exceeds b in 73 cases.
1963
This width concerns the top two actual judges. The
1964
strict winner check considers every rival. For com-
1965
parison, across 120 individual profiles the median
1966
largest half-width over budgets is 3.94 pp. Only
1967
eight exceed the panel’s simultaneous individual-
1968
accuracy band (median 6.08 pp). These are differ-
1969
ent comparisons.
1970
For the three-way comparison in Section 6, the
1971
four panels in Table 5 have archived intervals for all
1972
three layouts. The following counts use the saved
1973
outward bounds without requiring sharpness for
1974
Even. The primary masked comparison remains the
1975
prespecified 0.1 pp tolerance over all 31 sizes. Here
1976
we count strict certificates among the 20 shared
1977
omissions on each panel.
1978
Powers Even Design
M1 11 17 18
M7 11 17 18
L-G 20 19 20
L-M 12 17 19
Strict 54 70 75
Strict with g > b 29 45 45
ℓ > b 2 34 15
1979
Design gains 24 and loses three relative to Powers.
1980
It gains five and loses none relative to Even on this
1981
strict criterion. None of these counts measures an
1982
improvement in realized accuracy.
1983
For directional gap growth use percentile inter-
1984
vals from 4,096 prompt resamples. The full-panel
1985
AUC and F32 contrasts use 8,192 prompt resam-
1986
ples. Exact crossing counts use integer numerators
1987
with common multiples of tie sizes and binomial
1988
denominators. One sufficient check for a weak
1989
ordering at all budgets is that the rank-grade differ-
1990
ences summed cumulatively twice have one sign,
1991
by summation by parts. With equal total grades,
1992
wK is nonincreasing and convex. This check ac-
1993
counts for 517 of 525 stable pairs. A failure of the
1994
check alone cannot diagnose crossing.
1995
M Masked comparisons
1996
MATH. We specified a test before joining new
1997
panels from an existing archive (Borobia et al.,
1998
2026b,a,c). M1 and M7 have 1,000 and 733 sepa-
1999
rate questions, 32 answers generated by Qwen2.5-
2000
1.5B-Instruct and Qwen2.5-Math-7B respectively,
2001
and four and two judges. Both include PRM and
2002
Skywork 8B. Two smaller Llama panels reuse ear-
2003
lier GSM8K and MATH questions. We knew prior
2004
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
Panel First Powers Even Design Ten
M1 7 20 25 28 31
M7 7 20 25 29 31
L-G 10 31 28 31 31
L-M 8 23 26 30 31
Table 5: Decisions certified within 0.1 pp of optimal on
masked tables, out of 31 including displayed columns.
First uses 2 through 6. Even uses 2, 10, 17, 24, 32. Pow-
ers uses 2, 4, 8, 16, 32 and Design uses 2, 5, 10, 20, 30.
Ten uses the optimal ten locations (Appendix I). All
receive the pass fraction.
source results. We locked decisions from powers 2005
of two before opening omitted budgets. We fixed 2006
all five-column layouts in advance. We later proved 2007
that Design minimizes worst accuracy error with 2008
five columns. 2009
Changing (2, 4, 8, 16, 32) to (2, 5, 10, 20, 30) 2010
certifies more decisions on both new MATH pan- 2011
els, also within each half separately (Table 5). 2012
Among the 22 sizes absent from both tables, cer- 2013
tified choices rise from 12 to 20 on M1 and from 2014
12 to 21 on M7. At 25 on M1 the original table 2015
allows up to 3.25 pp loss. The new one certifies 2016
a winner (Figure 3). At three the original gives a 2017
smaller bound. 2018
Forecasts and misses. The fixed five-column 2019
comparison was specified before we examined the 2020
new joined arrays. We committed the analysis 2021
locks to version control before revealing the miss- 2022
ing entries. Table 4 shows the practical limits of 2023
each grid. In particular, interpolation on a log scale 2024
has lower mean error than intervals on M7. Sep- 2025
arate predictions of individual orderings from the 2026
earlier source panel missed four of 186 judge-pair 2027
by budget comparisons on M1. The direction of 2028
the predicted PRM advantage growth transferred 2029
23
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
Figure 3: Conservative loss bound on M1. Marks at the
bottom indicate displayed sizes. The actual losses of
both recommendations and of interpolation were zero.
on both MATH panels. On the first and second
2030
halves separately, the number of certified decisions
2031
for the powers and designed grids changed from 20
2032
to 29 and 15 to 27 on M1, and from 20 to 29 and
2033
18 to 28 on M7.
2034
Sensitivity to grades. We independently parse
2035
unambiguous scalar final answers on M1 where
2036
the reference is also scalar. A conservative com-
2037
parison covers 16,815 of 32,000 slots, changing
2038
three grades. This does not establish correctness
2039
on the remainder. With unrestricted flips of indi-
2040
vidual prompt–text labels shared between judges,
2041
at least 55 flips are necessary to erase the observed
2042
F32 lead. To check this, sort possible decreases
2043
in the contrast by the mass assigned to the text by
2044
each judge’s tied top set and take the shortest pre-
2045
fix reaching the measured gap. Each flip changes
2046
this linear contrast independently. Giving PRM
2047
the worst and Skywork the best grades within their
2048
respective tied top sets still leaves over five points.
2049
In contrast eight label changes suffice to erase the
2050
AUC lead. Reweighting the mixed subset after such
2051
edits matters for this nonlinear statistic.
2052
N A reversal on the original rows
2053
Which assumptions matter?
2054
Known information Additional restrictions
Short table and pass rate Sum of rank means fixed
Also coverage Ceiling C on each rank
Also all pass counts All prefix inequalities (3)
All original grades Fixed number of rows and
passing slots in each
Also tested scores Cannot change either score in
any tested pair
2055
The first three rows have sharp results allowing
2056
replication. For the last two we give direct construc-
2057
tions. The exhaustive pooled totals of Appendix D
2058
provide a different type of information.
2059
A signed change for IFEval. For one judge write 2060
Di for the change in the number of passes at rank i. 2061
At 20B take the following vector in four successive 2062
blocks of eight entries. 2063
0 31 −69 −7 28 33 22 8
−3 −11 −15 −16 −15 −12 −8 −4
−1 2 5 7 8 9 9 8
7 5 3 0 −1 −5 −8 −10
2064
Use −D at 7B. To find this example we removed 2065
rank one, projected the size-25 weights off the span 2066
of the reported weights including size one, scaled 2067
the residual to move three expected successes and 2068
rounded. Three unit corrections restored the total 2069
and first moment and kept the remaining changes 2070
within the display tolerances. 2071
Since D1 =
∑︁
i Di =
∑︁
i iDi = 0, sizes one, 2072
two and 32 are unchanged exactly. At any K the 2073
change in 20B accuracy is wKD/510. At four, 2074
eight and sixteen these changes are about 0.00035, 2075
0.00238 and 0.00476 pp. In each case the 20B 2076
value and oppositely shifted 7B value remain in 2077
their respective rounding cells. At 25 the change 2078
reaches 0.592 pp for each judge in opposite direc- 2079
tions. 2080
Realizing the counts. Use the 510 complete IFE- 2081
val rows. Freeze every slot used in a tested pair, 2082
every tied score, every top score and slots with re- 2083
peated prompt–response text after whitespace nor- 2084
malization. The other judges stay fixed. For each 2085
affected judge use one flow network. Supply −Di 2086
units at each losing rank and demand Di units at 2087
each gaining rank, switching signs for 7B. A losing 2088
rank connects to rows where it holds an unfrozen 2089
pass. A row connects to gaining ranks where they 2090
hold unfrozen failures. Give each row capacity one. 2091
Both networks admit integral flows of 185 units. 2092
Each path gives one exchange of scores within the 2093
same question and generator. 2094
Run fixed.py with the pinned PPE directory 2095
as its only argument. It checks every aggregate 2096
rank mean against the saved census before the 2097
exchanges, replays the paths and verifies all 65 2098
rounded cells, ties, top scores, tested scores and the 2099
eight strict changes of winner. Every row retains its 2100
score multiset. This construction need not preserve 2101
the distribution of scores conditional on the grade, 2102
unlike the GPQA example. The two examples use 2103
different reports. 2104
Pointwise sensitivity. Hold the observed winner 2105
and runner-up fixed within each bootstrap calcu- 2106
lation. At size K, let dK be the 95th percentile 2107
24
of the absolute change in their gap. We replay the
2108
original draws and check the archived simultaneous
2109
half-widths to within 10−12 in accuracy units. We
2110
keep the same 515 cases. The following numbers
2111
are counts.
2112
Threshold Short +C +h
Signs among 58 with g > b 38 58 58
ℓ > b 2 8 15
Signs among 277 with g > dK 187 220 247
ℓ > dK 74 97 128
2113
The final row compares a worst-rival bound with
2114
a width for the observed pair. It is a descriptive
2115
scale comparison. It cannot establish a population
2116
winner against all rivals. As an additional thresh-
2117
old check, multiplying b by 0.9 or 1.1 gives 63 or
2118
47 measured leads above the resulting cutoffs, all
2119
certified by coverage. The closest measured leads
2120
on either side of b lie 0.068 and 0.021 pp from it,
2121
respectively. These checks leave the underlying
2122
certification counts unchanged.
2123
The supplement includes the pointwise widths
2124
and a rational verification of both rows using
2125
sensitivity.py and pointcheck.py. Re-
2126
playing the draws with pointwise.py requires
2127
the original local panels. PPE has a single stratum
2128
per task. In each stratum resample prompt clus-
2129
ters uniformly with replacement, keep every row in
2130
each selected cluster with multiplicity and divide
2131
by the total number of selected rows.
2132
O Reproduction guide
2133
From the supplement root run
2134
bash rank2/verify_disclosure.sh
2135
to replay the checks offline. The two independent
2136
certificate verifiers in the paper folder use integer
2137
and rational arithmetic. Run census.py for all
2138
six disclosures, the panel figure and shape sensi-
2139
tivity, and decisions.py for requests and in-
2140
terpolation. The inputs to these checks are saved
2141
summaries. Bootstrap widths enter as estimates
2142
from the archive.
2143
Use Python 3.10 or later. Run patterns.py
2144
for the synthetic construction. The script also runs
2145
rank2.release_check for grid proofs, ag-
2146
gregate edits, published comparisons and masked
2147
results. No optimizer is needed. In the paper
2148
folder, run python3 -B joint_audit.py
2149
example.json for the M7 comparison. Omit
2150
coverage in a copy to see the reversal. A separate
2151
audit checks the printed tables against the saved
2152
results.
2153
What independent readers can verify. For the 2154
location search the lower certificates encode the 2155
entire finite search space. For the two pub- 2156
lished tables they encode the extremal profiles 2157
and dual bounds. Readers can check the syn- 2158
thetic pair of rubric panels and both five-level 2159
inequalities without acquiring the source scores. 2160
The masked tests include released grids, deci- 2161
sions and dual witnesses. The two publication 2162
checks use explicit intervals of one last-place unit 2163
via practice2.json and the signed transfor- 2164
mation in release_check.py. Masked re- 2165
ports use half a unit. The main interval problems 2166
allow unrestricted profiles (cap=None). Only 2167
the shape sensitivity exercise adds order restric- 2168
tions. The general auditor (table_audit.py 2169
and shape.py) checks primal attainment and 2170
dual bounds or a strict infeasibility certificate. The 2171
lighter reader.py used in masked tests verifies 2172
conditional bounds alone. There we separately 2173
check the true profiles against the reports. 2174
What requires external inputs. We give 2175
public source revisions, reconstruction code 2176
and assumptions separately. Raw prompts, 2177
completions, per-item scores and model weights 2178
are excluded. The GPQA checks use two 2179
pinned public files. From the supplement root, 2180
run python3 rank2/verify_gpqa.py 2181
STORE -download with a fresh folder for 2182
STORE. Then run verify_joint.py and 2183
verify_sixteen.py in the same directory 2184
with STORE as the sole argument, omitting the 2185
download flag. Use verify_three.py on 2186
the same files to recover the rounded columns in 2187
Section 2. The paper audit checks both extrapola- 2188
tions. None of the checks needs the original search. 2189
The six-judge GSM8K ranks can be regenerated 2190
on CPU from public records. The four-judge 2191
College construction additionally requires two 2192
model scoring runs. Aggregate accuracy checks 2193
cannot test label validity, unseen truncation or the 2194
randomness of a new prompt sample. 2195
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

### fixed.py

"""Verify a fixed-row IFEval counterexample directly on the two pinned PPE files.
No score fitting, model access, resampling or external solver. Uses the archive's
published slot identities, including exactly the census exclusion of error rows.
"""
from collections import Counter,deque
from pathlib import Path
from fractions import Fraction as Q
from zipfile import ZipFile
from math import comb,isfinite
import json,sys
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'rank2/verify_gpqa.py').exists())
sys.path.insert(0,str(ROOT))
from rank2.verify_gpqa import pinned
from rank2.verify_joint import freeze
from rank2.verify_sixteen import word
from rank2.check_gaps import records,curve

# One signed difference in numbers of passing answers by rank.
D=(0,31,-69,-7,28,33,22,8,-3,-11,-15,-16,-15,-12,-8,-4,-1,2,5,7,8,9,9,8,7,5,3,0,-1,-5,-8,-10)
GRID=(2,4,8,16,32)

def read(store,p):
    pinned(store)
    board=json.loads((store/'board.json').read_bytes())['ifeval_best_of_k']
    files=sorted(k for k in board if k.endswith('.json') and Path(k).stem!='NaiveVerbosityModel')
    assert [Path(k).stem for k in files]==p['models']
    cols=[];design=None;errors=set();texts=None
    with ZipFile(store/'data.zip') as z:
        for file in files:
            a=json.loads(z.read(file))
            a.sort(key=lambda x:(x['question_id'],x['model_name']))
            b=[(r['question_id'],r['model_name'],r['scores'],r['sampled_conflict_pairs']) for r in a]
            if design is None: design=b
            assert len(set(t[:2] for t in b))==len(b)==512 and b==design
            if 'response_1' in a[0]:
                tx=[(r['prompt'],[r[f'response_{i}'] for i in range(1,33)]) for r in a]
                assert texts is None or texts==tx
                texts=tx
            col=[[r[f'score_{i}'] for i in range(1,33)] for r in a]
            errors.update(i for i,row in enumerate(col) if '$ERROR$' in row)
            cols.append(col)
    panel=[(r[2],r[3],s) for r,s in zip(design,zip(*cols,strict=True),strict=True)]
    locks,info=freeze(panel,texts,errors)
    assert len(errors)==2
    panel=[(*row,locks[i]) for i,row in enumerate(panel) if i not in errors]
    assert len(panel)==p['n']==510
    assert all(isfinite(x) for _,_,s,_ in panel for a in s for x in a)
    assert [sum(sum(y)==i for y,*_ in panel) for i in range(33)]==p['class_counts']
    return panel

def swaps(panel,j,z):
    # Integral transportation on a layered graph. A unit goes from a rank
    # losing a pass through one row to a rank gaining a pass.
    g={}
    def edge(i,k,n=1):
        g.setdefault(i,{})[k]=n
        g.setdefault(k,{})[i]=0
    for i,x in enumerate(z):
        if x<0:edge('a',('neg',i),-x)
        if x>0:edge(('pos',i),'b',x)
    for r,(y,_,scores,locked) in enumerate(panel):
        a=scores[j]; c=Counter(a)
        edge(('in',r),('out',r))
        for i,k in enumerate(sorted(range(32),key=a.__getitem__,reverse=True)):
            if k in locked or c[a[k]]!=1:continue
            if z[i]<0 and y[k]:edge(('neg',i),('in',r))
            if z[i]>0 and not y[k]:edge(('out',r),('pos',i))
    flow=0
    while True:
        prev={'a':None};q=deque(['a'])
        while q and 'b' not in prev:
            u=q.popleft()
            for v,c in g[u].items():
                if c and v not in prev:prev[v]=u;q.append(v)
        if 'b' not in prev:break
        v='b'
        while v!='a':
            u=prev[v];g[u][v]-=1;g[v][u]+=1;v=u
        flow+=1
    assert flow==sum(max(0,x) for x in z),(j,flow)
    out={}
    for r in range(len(panel)):
        if not g['out',r]['in',r]:continue
        neg,=[i for (label,i),c in g['in',r].items() if label=='neg' and c]
        pos,=[i for (label,i),c in g['out',r].items() if label=='pos' and not c]
        out[r]=(neg,pos)
    assert len(out)==flow
    return out

def replay(panel,j,z):
    plan=swaps(panel,j,z) if any(z) else {}
    x=[Q(0)]*32
    for r,(y,pairs,scores,locked) in enumerate(panel):
        orig=scores[j];a=orig.copy()
        if r in plan:
            u,v=plan[r]; assert min(u,v)>0
            order=sorted(range(32),key=a.__getitem__,reverse=True)
            k,h=order[u],order[v]
            assert y[k] and not y[h] and not {k,h}&locked
            assert a.count(a[k])==a.count(a[h])==1
            a[k],a[h]=a[h],a[k]
        assert sorted(a)==sorted(orig)
        assert all(a[i]==orig[i] for i in locked)
        assert all(a[i]==orig[i] for pair in pairs for i in pair)
        assert all(a[i]==orig[i] for i,b in enumerate(orig) if b==max(orig) or orig.count(b)>1)
        for i,v in enumerate(word(y,a)): x[i]+=v
    return x

def run(store):
    assert __debug__ and sum(D)==sum(i*v for i,v in enumerate(D))==0
    p=next(p for tag,_,p in records() if tag=='ppe_ifeval')
    panel=read(store,p)
    a=[];b=[]
    for j in range(13):
        z=tuple(v*(int(j==10)-int(j==11)) for v in D)
        old=replay(panel,j,[0]*32)
        assert old==[Q(int(v)*510,int(p['exact_den'])) for v in p['exact_num'][j]]
        new=replay(panel,j,z) if any(z) else old
        assert [v-u for u,v in zip(old,new)]==list(z)
        orig=curve(p,j)
        alt={k:sum(v*comb(31-i,k-1) for i,v in enumerate(new))/(510*comb(32,k)) for k in range(1,33)}
        assert all(orig[k]==alt[k] for k in (1,2,32))
        assert all(round(10000*orig[k])==round(10000*alt[k]) for k in GRID)
        a.append(orig);b.append(alt)
    def lead(w,k):
        y=sorted(range(len(w)),key=lambda j:-w[j][k])
        return y[0],y[1],100*(w[y[0]][k]-w[y[1]][k])
    changes=[k for k in range(2,33) if lead(a,k)[0]!=lead(b,k)[0]]
    assert changes==list(range(23,31))
    for k in changes:
        i,h,x=lead(a,k);j,l,y=lead(b,k)
        assert (i,j)==(11,10) and min(x,y)>0
        print(k,i,h,round(float(x),6),j,l,round(float(y),6))
    print('PASS. 510 archived rows, 13 judges, 65 rounded cells, exact F1/F2/F32, tested scores, all top and tied scores, 185 disjoint swaps per affected judge, eight winner changes.')

if __name__=='__main__':run(Path(sys.argv[1]))

### pointwise.py

"""Read pointwise widths from a replay of the archived bootstrap draws.

Requires the original local panel caches and NumPy, independent of the exact
offline proofs. The input arguments are the cached panel root, the four
alternate generator caches, and the preprocessed PPE directory.
"""
from pathlib import Path
import json,sys,zipfile
import numpy as np
from histogram_check import records
from rank2.trajectory import exact

def cached(tag,p,panels,generators,ppe):
    if tag.startswith('ppe_'):
        task=tag[4:]
        record=json.loads((ppe/(task+'.json')).read_bytes())
        assert record['index']==p['source']['pin'] and record['models'][:13]==p['models']
        good=np.ones(record['n'],bool)
        with zipfile.ZipFile(ppe/'data.zip') as archive:
            for model,row in record['files'].items():
                if not row['errors']:continue
                items=json.loads(archive.read(f'data/{task}_best_of_k/{model}.json'))
                items.sort(key=lambda r:(r['question_id'],r['model_name']))
                bad=np.array([any(r[f'score_{i}']=='$ERROR$' for i in range(1,33)) for r in items])
                good&=~bad
        with np.load(ppe/(task+'.npz'),allow_pickle=False) as z:
            return z['y'][good],z['scores'][good,:,:13],z['groups'][good],np.zeros(good.sum(),int)
    path=generators/(tag+'.npz') if tag in ('h6','h7','llama_gsm','llama_math') else panels/(tag+'_deployment.npz')
    with np.load(path,allow_pickle=False) as z:
        assert z['models'].tolist()==p['models']
        mask=z['strata']=='deployment' if tag.startswith('llama') else slice(None)
        s=np.take_along_axis(z['s'],z['same'][...,None],axis=1)[mask]
        return z['y'][mask],s,np.arange(len(s)),z['strata'][mask]

def extract(tag,p,paths):
    y,s,ids,strata=cached(tag,p,*paths)
    n,t,j=s.shape
    assert (n,t,j)==(p['n'],p['t'],p['j'])
    assert len(set(ids))==p['clusters'] and p['draws']==4096
    q,num,den,_,_,w=exact(y,s)
    assert num.tolist()==[[int(x) for x in r] for r in p['exact_num']] and int(p['exact_den'])==den
    mu=(q@w).mean(0)
    np.testing.assert_allclose(mu,p['utility'],rtol=0,atol=1e-12)
    rng=np.random.default_rng(p['seed'])
    order=np.argsort(-mu,axis=0,kind='stable')
    idx=np.arange(t)
    db=[];mx=[]
    for step in range(32):
        cnt=np.zeros((128,n))
        for stratum in np.unique(strata):
            mask=strata==stratum
            groups,inv=np.unique(ids[mask],return_inverse=True)
            m=len(groups)
            cnt[:,mask]=rng.multinomial(m,np.full(m,1/m),128)[:,inv]
        cnt/=cnt.sum(1)[:,None]
        e=(cnt@q.reshape(n,-1)).reshape(128,j,t)@w-mu
        mx.append(np.ptp(e,axis=1).max(1))
        db.append(abs(e[:,order[0],idx]-e[:,order[1],idx]))
    b=float(np.quantile(np.concatenate(mx),.95))
    assert abs(b-p['bands']['fband'][0])<1e-12,(tag,b,p['bands']['fband'][0])
    point=np.quantile(np.concatenate(db),.95,axis=0)
    assert max(point)<b+1e-12
    print(tag,'verified',b,flush=True)
    return {str(k):[int(order[0,k-1]),int(order[1,k-1]),float(point[k-1])]
            for k in range(2,t+1) if k&(k-1)}

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    data={tag:extract(tag,p,list(map(Path,sys.argv[1:4]))) for tag,_,p in records()}
    with Path(sys.argv[4]).open('x') as fp:json.dump(data,fp,sort_keys=True)

### pointcheck.py

"""Check all pointwise threshold counts from the saved estimates and certificates."""
from histogram_check import Panel,records,MATERIAL,HERE,Q,PROOFS,classify
from coverage_counts import DEST
from itertools import accumulate
import json,gzip,sys

def check(create=False):
    assert __debug__
    target=HERE/'point_proofs.json.gz'
    def data(p):return json.loads(gzip.decompress(p.read_bytes()))
    widths=json.loads((HERE/'widths.json').read_bytes())
    source=data(MATERIAL);orig=[data(DEST),data(PROOFS)]
    proof=[{},{}] if create else data(target)
    extend=None
    if create:from derive import derive as extend
    result=[0]*2
    for tag,_,p in records():
        for id in [0,1]:
            panel=Panel(p,source[tag]['powers'])
            if id==0:
                s=sum(panel.c);cap=panel.c[0]
                panel.c=[min(cap,max(0,s-i*cap)) for i in range(panel.t)]
                panel.prefix=list(accumulate(panel.c))
            before=orig[id][tag]
            saved=proof[id].setdefault(tag,{}) if create else proof[id][tag]
            assert not set(before)&set(saved)
            entries={**before,**saved}
            for k,(_,_,w) in widths[tag].items():
                panel.b=Q(str(w))
                flags,_=classify(panel,int(k),entries,extend)
                result[id]+=flags[-1]
            if create:saved.update({k:v for k,v in entries.items() if k not in before})
    print('Pointwise thresholds. Certified leads above observed-pair width with coverage, all counts',result)
    if create:
        with target.open('xb') as out:out.write(gzip.compress(json.dumps(proof,sort_keys=True).encode(),mtime=0))
    return result
if __name__=='__main__':check(sys.argv[1:]==['--create'])

### sensitivity.py

"""Compare reported within-panel bands and pointwise thresholds using saved data."""
import json,gzip
from itertools import accumulate
from histogram_check import Panel,records,MATERIAL,PROOFS,HERE,Q
from coverage_counts import DEST

def run():
    def data(p):return json.loads(gzip.decompress(p.read_bytes()))
    m=json.loads((HERE/'map.json').read_bytes())
    widths=json.loads((HERE/'widths.json').read_bytes())
    old=data(MATERIAL)
    extra=[data(DEST),data(PROOFS)]
    rows=[]
    for tag,_,p in records():
        a=old[tag]['powers']
        panel=Panel(p,a)
        v=Panel(p,a)
        cap=v.c[0];s=sum(v.c)
        v.c=[min(cap,max(0,s-i*cap)) for i in range(v.t)]
        v.prefix=list(accumulate(v.c))
        assert set(widths[tag])==set(m[tag])
        for key,(j,z,w) in widths[tag].items():
            k=int(key)
            order=sorted(range(panel.j),key=lambda i:-panel.u[i][k])
            assert order[:2]==[j,z]
            g=panel.u[j][k]-panel.u[z][k]
            b=panel.b
            w=Q(str(w))
            assert 0<=w<=b
            t=Q(a[j]['bounds'][key][0])-max(Q(a[i]['bounds'][key][1]) for i in order[1:])
            low=[t];high=[t]
            for x,proofs in zip([v,panel],extra):
                def bound(i,d):
                    f=f'{i},{k},{d}'
                    if f in proofs[tag]:
                        alpha,prof=proofs[tag][f]
                        y=x.inside(i,k,d,prof)
                    else:
                        alpha=x.initial(i,k,d)
                        y=d*panel.u[i][k]
                    top=x.outside(i,k,d,alpha)
                    assert top>=y
                    return y,top
                r=bound(j,-1)
                peers=list(zip(*(bound(i,1) for i in order[1:])))
                low.append(-r[1]-max(peers[1]))
                high.append(-r[0]-max(peers[0]))
            assert all(l<=h<=g for l,h in zip(low,high))
            assert [int(l>0) for l in low]+[int(g>b)]+[int(l>b) for l in low]==m[tag][key]
            rows.append((tag,k,g,b,w,low,high))
    assert len(rows)==515
    for title,f in [('panel',lambda b,w:b),('point',lambda b,w:w),('90%',lambda b,w:b*9/10),('110%',lambda b,w:b*11/10)]:
        z=[(tag,k,l,h,f(b,w)) for tag,k,g,b,w,l,h in rows if g>f(b,w)]
        print(title,len(z),len(set(t for t,*_ in z)),[sum(l[i]>0 for _,_,l,h,d in z) for i in range(3)],
              [(sum(l[i]>d for _,_,l,h,d in z),sum(h[i]>d for _,_,l,h,d in z)) for i in range(3)])
    print('closest observed clearance in pp',min((float(100*(g-b)),tag,k) for tag,k,g,b,w,l,h in rows if g>b))
    print('closest missed threshold in pp',min((float(100*(b-g)),tag,k) for tag,k,g,b,w,l,h in rows if g<b))
    for tag,k,g,b,w,l,h in rows:
        if (tag,k) in [('h6',28),('ppe_ifeval',25),('ppe_gpqa',25)]:
            print(tag,k,'gap, simultaneous, pointwise, pointwise limits pp',[round(float(100*d),6) for d in [g,b,w,g-w,g+w]])
    return rows
if __name__=='__main__':run()

### widths.json

{"college_math": {"10": [1, 0, 0.004233273886434838], "11": [1, 0, 0.004432339792568796], "12": [1, 0, 0.004627107866365693], "13": [1, 0, 0.004826493884930463], "14": [1, 0, 0.005009834051337786], "15": [1, 0, 0.005188774121507658], "17": [1, 0, 0.005504304958084502], "18": [1, 0, 0.0056686236027219256], "19": [1, 0, 0.0058230622747850735], "20": [1, 0, 0.005970896476633583], "21": [1, 0, 0.00615544141588506], "22": [1, 0, 0.006344201137206254], "23": [1, 0, 0.006497684711424145], "24": [1, 0, 0.006656740022281657], "25": [1, 0, 0.006804087984133483], "26": [1, 0, 0.006960437685917656], "27": [1, 0, 0.007137356354037949], "28": [1, 0, 0.007280764498045683], "29": [1, 0, 0.007462695757015761], "3": [1, 0, 0.0017006486305814333], "30": [1, 0, 0.00758522030359389], "31": [1, 0, 0.007727289947608781], "33": [1, 0, 0.008035939388165797], "34": [1, 0, 0.008187176711422939], "35": [1, 0, 0.008332254209779302], "36": [1, 0, 0.008482157242354307], "37": [1, 0, 0.008628310712926773], "38": [1, 0, 0.008773513814941056], "39": [1, 0, 0.008922659157094365], "40": [1, 0, 0.009045057061387696], "41": [1, 0, 0.009190965955437336], "42": [1, 0, 0.009378615439422852], "43": [1, 0, 0.009548234883367049], "44": [1, 0, 0.00974594652649502], "45": [1, 0, 0.009936754185743135], "46": [1, 0, 0.010040787649365404], "47": [1, 0, 0.010211942628474774], "48": [1, 0, 0.01040316953553845], "49": [1, 0, 0.010604434663785245], "5": [1, 0, 0.002760145746457568], "50": [1, 0, 0.01074458269417701], "51": [1, 0, 0.01091899153251047], "52": [1, 0, 0.011096203335275737], "53": [1, 0, 0.0112990874160281], "54": [1, 0, 0.01147949310090303], "55": [1, 0, 0.011670472910995405], "56": [1, 0, 0.011864764028656022], "57": [1, 0, 0.012049705177382436], "58": [1, 0, 0.01218510242790502], "59": [1, 0, 0.01235169662744054], "6": [1, 0, 0.0031781163422393705], "60": [1, 0, 0.012523797609368142], "61": [1, 0, 0.012687987486616065], "62": [1, 0, 0.012821663667331104], "63": [1, 0, 0.012980260266858376], "7": [1, 0, 0.003514657348773542], "9": [1, 0, 0.004041825027561979]}, "gaokao2023en": {"10": [0, 1, 0.023525653889770126], "11": [0, 1, 0.024319785396101384], "12": [0, 1, 0.025125953468580486], "13": [0, 1, 0.025722840148676013], "14": [0, 1, 0.026423614691833103], "15": [0, 1, 0.026942536874317663], "17": [0, 1, 0.027886801848680226], "18": [0, 1, 0.028388647363617153], "19": [0, 1, 0.02878569267003242], "20": [0, 1, 0.029007987635143367], "21": [0, 1, 0.02945196414716031], "22": [0, 1, 0.029817820755511038], "23": [0, 1, 0.03015883227578639], "24": [0, 1, 0.030488652973675368], "25": [0, 1, 0.03072937666175382], "26": [0, 1, 0.031000929553135992], "27": [0, 1, 0.03133074160495167], "28": [0, 1, 0.03160472624999583], "29": [0, 1, 0.03178433701612671], "3": [1, 0, 0.01040462693508501], "30": [0, 1, 0.03204784212560857], "31": [0, 1, 0.03224307719795455], "33": [0, 1, 0.03264485877041107], "34": [0, 1, 0.03277013088021577], "35": [0, 1, 0.032912426397742195], "36": [0, 1, 0.03301608855257143], "37": [0, 1, 0.033118891993077604], "38": [0, 1, 0.033292360962102724], "39": [0, 1, 0.03340572519031834], "40": [0, 1, 0.03350420466023232], "41": [0, 1, 0.033618705777695906], "42": [0, 1, 0.03372592933209048], "43": [0, 1, 0.033804745385238755], "44": [0, 1, 0.0338321449179565], "45": [0, 1, 0.03384905602233418], "46": [0, 1, 0.03382096537313872], "47": [0, 1, 0.0338563219356445], "48": [0, 1, 0.03401476927100064], "49": [0, 1, 0.0343090075525021], "5": [1, 0, 0.01639350152956695], "50": [0, 1, 0.03440270629699316], "51": [0, 1, 0.03452440643169305], "52": [0, 1, 0.03469786956268614], "53": [0, 1, 0.034638355568949036], "54": [0, 1, 0.034906061843112623], "55": [0, 1, 0.034998679062679505], "56": [0, 1, 0.03517698200709238], "57": [0, 1, 0.03546407458170048], "58": [0, 1, 0.03580841876181942], "59": [0, 1, 0.0361669723400512], "6": [1, 0, 0.018333493183490313], "60": [0, 1, 0.036672941916057716], "61": [0, 1, 0.03722100552097651], "62": [0, 1, 0.037784976680065724], "63": [0, 1, 0.03836495535714293], "7": [1, 0, 0.01983168865579696], "9": [0, 1, 0.022469043345644535]}, "gsm": {"10": [0, 5, 0.01838263086560027], "11": [0, 5, 0.019294725428835507], "12": [0, 5, 0.02021099380455471], "13": [0, 5, 0.021002272645639253], "14": [0, 5, 0.02189231790949081], "15": [0, 5, 0.02263271759348051], "17": [0, 5, 0.023740853641070953], "18": [0, 5, 0.024150078602044572], "19": [0, 5, 0.024700997680071973], "20": [0, 5, 0.025413739765529048], "21": [0, 5, 0.025812745565581052], "22": [0, 5, 0.026272016745207794], "23": [0, 5, 0.02659795399745038], "24": [0, 5, 0.026950738187047824], "25": [0, 5, 0.02737692467276301], "26": [0, 5, 0.027834538667901754], "27": [0, 5, 0.028318397051616706], "28": [0, 5, 0.028814852399770413], "29": [0, 2, 0.02910438080537167], "3": [0, 2, 0.00862638083837422], "30": [0, 2, 0.029679376980126654], "31": [0, 2, 0.029999593098958277], "5": [0, 5, 0.01315383449626975], "6": [0, 5, 0.014437525194140877], "7": [0, 5, 0.015417851438557423], "9": [0, 5, 0.017516619256537108]}, "h6": {"10": [0, 1, 0.0115664593158962], "11": [0, 1, 0.01214477070830361], "12": [0, 1, 0.012745971652197957], "13": [0, 1, 0.013299191494713675], "14": [0, 1, 0.013756047972096702], "15": [0, 1, 0.014119407182305144], "17": [0, 1, 0.015031861619652392], "18": [0, 1, 0.015445985263420142], "19": [0, 1, 0.015920965363725476], "20": [0, 1, 0.016262450198214456], "21": [0, 1, 0.01660820103497987], "22": [0, 1, 0.01697506295914608], "23": [0, 1, 0.017284095299890972], "24": [0, 1, 0.01770050722453609], "25": [0, 1, 0.018068109547282163], "26": [0, 1, 0.0183918974088558], "27": [0, 1, 0.018713678411175994], "28": [0, 1, 0.019054207981330368], "29": [0, 1, 0.019395821414425946], "3": [0, 1, 0.005187864901934319], "30": [0, 1, 0.01980347096920873], "31": [0, 1, 0.019994173487949046], "5": [0, 1, 0.007698257396569652], "6": [0, 1, 0.008525208315814325], "7": [0, 1, 0.009422137916823281], "9": [0, 1, 0.010968012958116197]}, "h7": {"10": [0, 1, 0.012628526394085043], "11": [0, 1, 0.013265234295303963], "12": [0, 1, 0.013858373797009021], "13": [0, 1, 0.01445338288579373], "14": [0, 1, 0.014957830314837745], "15": [0, 1, 0.015445949018770805], "17": [0, 1, 0.01652347106377791], "18": [0, 1, 0.016949603114039563], "19": [0, 1, 0.017244413564686756], "20": [0, 1, 0.017647332525468656], "21": [0, 1, 0.01791930707166739], "22": [0, 1, 0.01833467109041606], "23": [0, 1, 0.018719237715606324], "24": [0, 1, 0.019084183238181507], "25": [0, 1, 0.01938413511550441], "26": [0, 1, 0.01978935173230406], "27": [0, 1, 0.020247901727779932], "28": [0, 1, 0.02055197395253988], "29": [0, 1, 0.0207847425835255], "3": [0, 1, 0.00515930779569948], "30": [0, 1, 0.0211110971102155], "31": [0, 1, 0.02156835937499979], "5": [0, 1, 0.00797990963835507], "6": [0, 1, 0.009171133651403984], "7": [0, 1, 0.010083092643128122], "9": [0, 1, 0.011838202997012742]}, "llama_gsm": {"10": [0, 1, 0.05954101374356943], "11": [0, 1, 0.06268680444450955], "12": [0, 1, 0.06497447512449078], "13": [0, 1, 0.06712616634724486], "14": [0, 1, 0.06952198936516638], "15": [0, 1, 0.07193910757790989], "17": [0, 1, 0.07583896512448235], "18": [0, 1, 0.07774001771311884], "19": [0, 1, 0.07923921109151086], "20": [0, 1, 0.08115989358006465], "21": [0, 1, 0.08291752435654587], "22": [0, 1, 0.0850365389379677], "23": [0, 1, 0.08680584689544305], "24": [0, 1, 0.08822354361077961], "25": [0, 1, 0.08968145898154928], "26": [0, 1, 0.090666707546574], "27": [0, 1, 0.09163862871193906], "28": [0, 1, 0.0936977647836934], "29": [0, 1, 0.09549078438317327], "3": [0, 1, 0.02440957842923555], "30": [0, 1, 0.09707615882011025], "31": [0, 1, 0.09811373873873877], "5": [0, 1, 0.03896643234188435], "6": [0, 1, 0.044284544369273815], "7": [0, 1, 0.04861536648656903], "9": [0, 1, 0.05644719263896811]}, "llama_math": {"10": [0, 1, 0.06396072015769338], "11": [0, 1, 0.0678923696046713], "12": [0, 1, 0.07178478878669202], "13": [0, 1, 0.07605981509558493], "14": [0, 1, 0.0802090958419007], "15": [0, 1, 0.08408338019374573], "17": [0, 1, 0.09086963723131392], "18": [0, 1, 0.09428970422489871], "19": [0, 1, 0.09715647202825535], "20": [0, 1, 0.09913925343512459], "21": [0, 1, 0.10114358287980316], "22": [0, 1, 0.10377836356896639], "23": [0, 1, 0.10656394141013395], "24": [0, 1, 0.10927141080432771], "25": [0, 1, 0.1117629658318143], "26": [0, 1, 0.1147430580142729], "27": [0, 1, 0.1177974265126108], "28": [0, 1, 0.12081729455730549], "29": [0, 1, 0.12371648627617435], "3": [0, 1, 0.021507144878324697], "30": [0, 1, 0.12648556876061134], "31": [0, 1, 0.12911184210526305], "5": [0, 1, 0.03745144807235014], "6": [0, 1, 0.04364157345997591], "7": [0, 1, 0.04961530516686387], "9": [0, 1, 0.0594978165716942]}, "math_extra": {"10": [0, 3, 0.018040704438479938], "11": [0, 3, 0.018872538654887944], "12": [0, 3, 0.019633454799457217], "13": [0, 3, 0.020478245394478234], "14": [0, 3, 0.0213288976751852], "15": [0, 3, 0.02200064037686339], "17": [0, 3, 0.023275370044291366], "18": [0, 3, 0.024047169825307663], "19": [0, 3, 0.02493920846372008], "20": [0, 3, 0.025496267978085074], "21": [0, 3, 0.026081492685687907], "22": [0, 3, 0.02683986840733965], "23": [0, 3, 0.027621986083953748], "24": [0, 3, 0.02830897903666807], "25": [0, 3, 0.028986515370880456], "26": [0, 3, 0.02969687840992452], "27": [0, 3, 0.030392473135521986], "28": [0, 3, 0.03101495392256856], "29": [0, 3, 0.03159398451500886], "3": [0, 3, 0.007844799289377535], "30": [0, 3, 0.032089081478992615], "31": [0, 3, 0.03264853395061751], "5": [0, 3, 0.01200961851979962], "6": [0, 3, 0.01349282449223621], "7": [0, 3, 0.014879448144212493], "9": [0, 3, 0.016986789749838554]}, "minerva_math": {"10": [1, 0, 0.022978822087529882], "11": [1, 0, 0.02441585157210903], "12": [1, 0, 0.02575061736714046], "13": [1, 0, 0.027136925194871403], "14": [1, 0, 0.028236597255268142], "15": [1, 0, 0.029500409982503653], "17": [1, 0, 0.031769764213996715], "18": [1, 0, 0.03297982650048975], "19": [1, 0, 0.034256800291181194], "20": [1, 0, 0.03526694464345212], "21": [1, 0, 0.03613810980322288], "22": [1, 0, 0.037063106849425695], "23": [1, 0, 0.038089017277510864], "24": [1, 0, 0.03892641170650557], "25": [1, 0, 0.03962167568086905], "26": [1, 0, 0.040654865661741965], "27": [1, 0, 0.04164265601822524], "28": [1, 0, 0.042759702790666224], "29": [1, 0, 0.043778897046835116], "3": [1, 0, 0.009768032561491558], "30": [1, 0, 0.04424860815799907], "31": [1, 0, 0.04487895586036836], "33": [1, 0, 0.046433076914833546], "34": [1, 0, 0.047323356718910733], "35": [1, 0, 0.04832273075756996], "36": [1, 0, 0.049242249016327025], "37": [1, 0, 0.05013431844561121], "38": [1, 0, 0.05100031183788917], "39": [1, 0, 0.051671313287497675], "40": [1, 0, 0.05241100768476975], "41": [1, 0, 0.053307967064477824], "42": [1, 0, 0.053879260548413216], "43": [1, 0, 0.054708009939483174], "44": [1, 0, 0.055231674430395686], "45": [1, 0, 0.0559383050937621], "46": [1, 0, 0.05650100456481502], "47": [1, 0, 0.057015271066410966], "48": [1, 0, 0.05772266853445031], "49": [1, 0, 0.0584771653971987], "5": [1, 0, 0.014721951534993422], "50": [1, 0, 0.05923980125006552], "51": [1, 0, 0.05999769430323505], "52": [1, 0, 0.06064953542934012], "53": [1, 0, 0.061263709569287395], "54": [1, 0, 0.06238504488703682], "55": [1, 0, 0.06287945948387613], "56": [1, 0, 0.0633841131810864], "57": [1, 0, 0.06389414760266716], "58": [1, 0, 0.06516291910529655], "59": [1, 0, 0.06622077850626637], "6": [1, 0, 0.016457357412971788], "60": [1, 0, 0.06777973964387557], "61": [1, 0, 0.06934403061055161], "62": [1, 0, 0.07091416813639034], "63": [1, 0, 0.07249067644032918], "7": [1, 0, 0.01830190555762573], "9": [1, 0, 0.021405661802336107]}, "olympiadbench": {"10": [1, 0, 0.010846722696354921], "11": [1, 0, 0.011446394707551544], "12": [1, 0, 0.012047525425309916], "13": [1, 0, 0.012624086775337023], "14": [1, 0, 0.013090498418938043], "15": [1, 0, 0.01355490641033849], "17": [1, 0, 0.014470882984898528], "18": [1, 0, 0.014953439237149146], "19": [1, 0, 0.015423013313780543], "20": [1, 0, 0.01580230582655756], "21": [1, 0, 0.016144843216931215], "22": [1, 0, 0.016470055488255544], "23": [1, 0, 0.016844414333178237], "24": [1, 0, 0.01721524597930535], "25": [1, 0, 0.017583317620689792], "26": [1, 0, 0.017989296088250603], "27": [1, 0, 0.01826790282338976], "28": [1, 0, 0.01870439980647476], "29": [1, 0, 0.019053384899023168], "3": [1, 0, 0.004223262566796393], "30": [1, 0, 0.01933307794439898], "31": [1, 0, 0.019701701045009082], "33": [1, 0, 0.020380747448230277], "34": [1, 0, 0.020697447294284785], "35": [1, 0, 0.021077741625587634], "36": [1, 0, 0.021394608874414273], "37": [1, 0, 0.021668643670813656], "38": [1, 0, 0.02192238123730092], "39": [1, 0, 0.02225437888891363], "40": [1, 0, 0.022529346328974395], "41": [1, 0, 0.022828155110882403], "42": [1, 0, 0.02310810438415961], "43": [1, 0, 0.023456215796375177], "44": [1, 0, 0.023762263791954424], "45": [1, 0, 0.02404016705414372], "46": [1, 0, 0.02433778750371779], "47": [1, 0, 0.02474486794139004], "48": [1, 0, 0.024948786847685034], "49": [1, 0, 0.02524385374973738], "5": [1, 0, 0.0069231292207433265], "50": [1, 0, 0.025676444008342555], "51": [1, 0, 0.025960217225831292], "52": [1, 0, 0.026233264249194255], "53": [1, 0, 0.02659704550069575], "54": [1, 0, 0.02703641582013766], "55": [1, 0, 0.02742182515626894], "56": [1, 0, 0.027687338852969687], "57": [1, 0, 0.02797516354119277], "58": [1, 0, 0.028314428920695106], "59": [1, 0, 0.02873007734764743], "6": [1, 0, 0.007909970426036028], "60": [1, 0, 0.02918059355330352], "61": [1, 0, 0.02959856226165243], "62": [1, 0, 0.030020932922718693], "63": [1, 0, 0.030450651544401408], "7": [1, 0, 0.008764081931705012], "9": [1, 0, 0.010179991480914474]}, "ppe_gpqa": {"10": [1, 12, 0.02717956485194621], "11": [1, 12, 0.028191623483129133], "12": [1, 12, 0.029541077660183657], "13": [1, 12, 0.030641123799716466], "14": [1, 12, 0.031801799663290234], "15": [1, 12, 0.032683146115891265], "17": [1, 12, 0.034843573372965064], "18": [1, 12, 0.03588299206627525], "19": [1, 12, 0.03685908316955558], "20": [1, 12, 0.0379198673266712], "21": [1, 12, 0.03871373247652611], "22": [1, 12, 0.03978941831611356], "23": [1, 12, 0.04077279913083985], "24": [1, 12, 0.041772352854165806], "25": [1, 12, 0.042571286538960446], "26": [1, 12, 0.04353587776495724], "27": [1, 12, 0.04422330412573024], "28": [1, 12, 0.04536797573416147], "29": [1, 12, 0.04668848554446482], "3": [1, 12, 0.013406978069801151], "30": [1, 12, 0.047765517674543984], "31": [1, 12, 0.04887650260900235], "5": [1, 12, 0.019119387095159507], "6": [1, 12, 0.021346967286294316], "7": [1, 12, 0.023061878423226656], "9": [1, 12, 0.025825627098676543]}, "ppe_ifeval": {"10": [11, 6, 0.022931120181047066], "11": [11, 4, 0.024299062344760675], "12": [11, 4, 0.025387614132969832], "13": [11, 4, 0.02635850616981472], "14": [11, 4, 0.02736483418726951], "15": [11, 4, 0.0284664924555193], "17": [11, 4, 0.03034212708502207], "18": [11, 4, 0.03106964448733618], "19": [11, 4, 0.03180291523945972], "20": [11, 4, 0.03265493065777986], "21": [11, 4, 0.03346248050550854], "22": [11, 4, 0.03414484639382159], "23": [11, 10, 0.03039414601875509], "24": [11, 10, 0.03169115346106041], "25": [11, 10, 0.0330865341509525], "26": [11, 10, 0.03422730796661311], "27": [11, 10, 0.035472801043440694], "28": [11, 10, 0.03672746810089528], "29": [11, 10, 0.03816426870342857], "3": [6, 12, 0.01130138623309826], "30": [11, 10, 0.03956500349781891], "31": [11, 10, 0.04112159570500673], "5": [6, 4, 0.012290730332231548], "6": [6, 11, 0.01761742372646649], "7": [6, 11, 0.01914609463349387], "9": [11, 6, 0.021578328469936903]}, "ppe_math": {"10": [1, 11, 0.02668726654265227], "11": [1, 11, 0.027832193574406666], "12": [1, 11, 0.02897529592963291], "13": [1, 11, 0.030095751590416636], "14": [1, 11, 0.031160910820521442], "15": [1, 11, 0.03228634466316618], "17": [1, 11, 0.033975561450210356], "18": [1, 11, 0.03507089198497321], "19": [1, 11, 0.036118197540714214], "20": [1, 11, 0.03711982277520584], "21": [1, 11, 0.038237507459177866], "22": [1, 11, 0.03899458447001808], "23": [1, 11, 0.039840814841367256], "24": [1, 11, 0.04081622094845541], "25": [1, 11, 0.04168097613055219], "26": [1, 11, 0.042478997442717326], "27": [1, 11, 0.043609875450630026], "28": [1, 11, 0.04453862721854335], "29": [1, 11, 0.04563707079574125], "3": [1, 11, 0.012142392419863215], "30": [1, 11, 0.046837740496711966], "31": [1, 11, 0.04817541839019021], "5": [1, 11, 0.018381280484879192], "6": [1, 11, 0.020401262363465955], "7": [1, 11, 0.022271305119266588], "9": [1, 11, 0.025477843327090743]}, "ppe_mbpp_plus": {"10": [4, 1, 0.026607886705718065], "11": [4, 1, 0.02754780150275682], "12": [4, 1, 0.028357872717209104], "13": [4, 1, 0.029067857296040472], "14": [4, 1, 0.029637725882718485], "15": [4, 1, 0.030452131583688924], "17": [4, 1, 0.032185727472379716], "18": [4, 1, 0.03308810058457459], "19": [4, 1, 0.03374507143617675], "20": [4, 1, 0.03417895827171988], "21": [4, 1, 0.034813423416738876], "22": [4, 1, 0.035720235288795726], "23": [4, 1, 0.03661404613526961], "24": [4, 1, 0.03738720716307997], "25": [4, 1, 0.0380893700981588], "26": [4, 1, 0.038880132339133316], "27": [4, 1, 0.03971771660384324], "28": [4, 1, 0.04055662677948818], "29": [4, 1, 0.04138844223923416], "3": [4, 1, 0.014547627047857559], "30": [4, 1, 0.042340706523134486], "31": [4, 1, 0.04331715790907609], "5": [4, 1, 0.020195203958297964], "6": [4, 1, 0.022105220282712834], "7": [4, 1, 0.023484622140243883], "9": [4, 1, 0.025584469051737363]}, "ppe_mmlu_pro": {"10": [1, 12, 0.023564400110949707], "11": [1, 12, 0.024453968967122625], "12": [1, 12, 0.025277979319006078], "13": [1, 12, 0.026077055861165044], "14": [1, 12, 0.02685572508399131], "15": [1, 12, 0.02767149142341735], "17": [1, 12, 0.028882807965146445], "18": [1, 12, 0.029568430014879743], "19": [1, 12, 0.030341325342800818], "20": [1, 12, 0.03082415685962439], "21": [1, 12, 0.031624677061388856], "22": [1, 12, 0.032266930588498915], "23": [1, 12, 0.03275249714909126], "24": [1, 12, 0.0336196104109526], "25": [1, 12, 0.03429721166968516], "26": [1, 12, 0.035061814547228454], "27": [1, 12, 0.03584900501137392], "28": [1, 12, 0.03673193072336817], "29": [1, 12, 0.037655064349531], "3": [1, 12, 0.012593845214196708], "30": [1, 12, 0.03833339251107082], "31": [1, 12, 0.039360986628379085], "5": [1, 12, 0.01768560778657738], "6": [1, 12, 0.019296630841962537], "7": [1, 12, 0.020449002474948352], "9": [1, 12, 0.022553397890016952]}, "rb": {"3": [2, 8, 0.01374819102749636]}}### check_gaps.py (verification only, skipping private extraction code)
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
