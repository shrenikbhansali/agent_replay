Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction. No separate code archive accompanies this review.

What Every Pairwise Leaderboard Leaves Out
Anonymous ACL submission
Abstract
001
A reward model earns credit for preferring cor-
002
rect answers to incorrect ones. Will it pick a cor-
003
rect answer from eight? Suppose we know its
004
aggregate score under every pairing of the two
005
groups with equal exposure. We characterize
006
exactly which functions of the ranked grades
007
these reports determine. They identify best-of-
008
two accuracy within a fixed grade composition.
009
Every larger budget can vary. On 1,043 Col-
010
lege Math questions, all 24 rankings of four
011
judges by best-of-64 accuracy fit the same re-
012
ports. We certify adjacent gaps of at least 1.90
013
percentage points while changing at most 102
014
of 66,752 scores per judge. These are possible
015
hidden orders. To measure the cost of actually
016
choosing a judge, we compare 16 evaluation
017
rules with fixed scores and a common call bud-
018
get. In three prospectively specified settings,
019
switching from pairwise to early-stopped direct
020
evaluation under successive halving changes
021
accuracy by −0.25, −0.44 and −0.11 points.
022
Exhaustive pair credit picks the same leader as
023
deployment on these finite panels and can cover
024
many more questions. We give a reporting rule
025
that preserves the entire deployment curve.
026
1 Introduction
027
A laboratory has eight correct and eight incorrect
028
answers to a question. It matches them at ran-
029
dom, presents the eight pairs to a reward model and
030
records seven wins. Concerned about the draw, it
031
tries all 8! matchings. The model wins seven times
032
on each of them. The laboratory plans to sample
033
eight of the sixteen answers without replacement
034
and return the highest scoring one. How often will
035
it succeed?
036
Figure 1 gives two answers. One model places
037
seven correct answers first, then all eight errors,
038
then the last correct answer. It succeeds in 99.93%
039
of eight-answer subsets. The other puts one error
040
first, then all eight correct answers, then seven er-
041
rors. It succeeds exactly half the time. The answer
042
1 2 4 8 12 16
Number of answers considered
0
25
50
75
100
Success
(%)
Same 7 of 8 wins
on every matching
Fail first
Pass first
Figure 1: Two strict orders of the same sixteen answers.
Each wins seven of eight comparisons on every match-
ing. The curves give the sharp upper and lower accuracy
at each subset size under this report. There is no sam-
pling error in either curve.
grades and exposures are identical. An evaluator 043
who retained the individual scores could distin- 044
guish the models immediately. 045
The example raises a practical dilemma. Reward 046
models often guide selection from a pool of can- 047
didate completions. We can evaluate this action 048
directly on a sample of questions, or evaluate a 049
cheaper proxy on more questions. Several bench- 050
marks report both pair and selection metrics (Frick 051
et al., 2025; Malik et al., 2026; Liu et al., 2025). 052
Evidence of disagreement between metrics tells us 053
little about which evaluation buys a better decision. 054
We start from opponent assignment on a released 055
benchmark. With fixed scores, a curator who sees 056
them can induce all 13! model rankings on one 057
subtest. A random curator almost never dislodges 058
its leader. Asking how many rankings are possible 059
obscures a second, logically distinct problem. 060
What does an evaluation reveal? Give the 061
reader the total correct count for each model under 062
every possible assignment, indexed by the assign- 063
ment itself. Now vary the hidden scores while 064
keeping this entire record fixed. A rotation of the 065
ranked grades changes every assignment by the 066
same amount. These changes can cancel across 067
1
questions. We characterize all identifiable aver-
068
ages of functions of ranked grades, derive sharp
069
bounds, and verify that sparse changes suffice for
070
every order in two archives. This is a statement
071
about the information a release retains. It places no
072
probability on hidden models.
073
What decision does it buy? Restore the actual
074
model scores. We froze a selection study and nu-
075
merical forecasts before examining the held-out
076
decisions. In College Math, GSM8K and Reward-
077
Bench 2 (RB2), exhaustive average pair credit and
078
the target action choose the same leading judge
079
across independent question splits. This is a favor-
080
able setting for the proxy. At a small budget, even
081
an adaptive direct evaluation that saves up to half
082
the calls per eight-answer slate fails to show a one-
083
point benefit over pairing. We separate switching
084
judges, changing the correctness of a decision, and
085
gaining accuracy on average.
086
The practical distinction is whether the scores
087
already exist. A benchmark with scores can pub-
088
lish an aggregate grade at each rank to support
089
all budgets. A laboratory paying for scores must
090
also decide how widely to sample. We give exact
091
checks for the former and measure the trade-off for
092
the latter.
093
2 Holding scores fixed
094
A pointwise judge assigns a scalar to each answer
095
given the question. On a mixed pair, it wins if
096
it ranks the passing answer above the failing one.
097
The file specifies which comparisons are made. All
098
judges receive the same file.
099
A released test. We reconstruct the GPQA pair
100
subtest in Preference Proxy Evaluations (PPE,
101
Frick et al., 2025; LMArena, 2024, 2026; Rein
102
et al., 2024). The release also evaluates selection
103
directly. Our analysis concerns its pair scores for
104
13 scalar judges. There are 512 question–generator
105
rows with five comparisons each. Keep every pass
106
in place, permute failing slots within each display
107
side of its row and preserve the histogram of un-
108
ordered slot-pair multiplicities. The scorer favors
109
the right on ties. We recover all 13 published ac-
110
curacies. This legality rule defines a sensitivity
111
analysis, with no allegation about how PPE was
112
constructed.
113
An exact certificate. Summed across rows,
114
9,550 legal choices yield 5,769 distinct within-
115
row joint credit vectors. For each potential leader
116
the certificate picks one vector per row giving that 117
leader a 139-win advantage over twelve tied rivals. 118
Each rival has eleven distinct rows on which a sec- 119
ond choice adds one win to it alone. All 132 switch 120
rows within a base are disjoint. Giving the desired 121
runner-up eleven switches, the next ten, down to 122
zero realizes any order with a 128/2560 = 5 point 123
lead. 124
This guarantee is sharp. For each ordered pair of 125
judges, sum their largest attainable score difference 126
per row. The smallest of the 156 sums is 139. Put 127
this pair first and last. Integer scores require the 128
runner-up to exceed last by at least eleven, leaving 129
at most 128 for the top gap. A 33 kB certificate and 130
a solver-free checker suffice to verify both claims 131
against the public data. 132
Probability. Instead choose a legal assignment 133
uniformly and independently on each row. Con- 134
volving the integer gap histograms gives probability 135
1.4084 × 10−6 that the released runner-up strictly 136
beats the leader. Summing the twelve individual 137
risks bounds the probability of any strict overtake 138
by 1.5131 × 10−6. Ties are excluded. On PPE’s 139
IFEval subtest (Zhou et al., 2023), by contrast, two 140
independent files select different judges an esti- 141
mated 25.59% of the time in a held-out-prompt 142
analysis (§5.3). These numbers depend on the field 143
and the sampling law. Averaging files addresses 144
this source of variation. We next ask what the entire 145
indexed table can establish. 146
3 Holding every report fixed 147
A stronger observation model. Consider a sep- 148
arate idealized benchmark. A row has P passing 149
and N failing slots, T = P + N in total, with 150
P, N > 0. A file uses each pass L/P times and 151
each failure L/N times, for a common multiple L. 152
It can pair copies in any way, allowing repeated 153
edges. Choices are independent across R rows of 154
this composition. For P = N = m take L = m to 155
get all perfect matchings. For each judge the reader 156
gets the sum of wins for each indexed file. Indi- 157
vidual pair outcomes and row contributions remain 158
hidden. This is much richer than an average or a 159
histogram of file scores. 160
Start with arbitrary strict scalar orders uncon- 161
strained across judges and rows. Let y record the 162
binary grades of one row in descending score order, 163
C(y) its number of wins on the full grid of PN 164
comparisons and [y] its circular word, meaning the 165
sequence up to rotation. A statistic is identified if it 166
2
Descending score File 1 File 2 Top
P1 F1 F2 P2 1/2 1/2 Pass
F2 P2 P1 F1 1/2 1/2 Fail
Figure 2: Move the first two slots to the end. The files
match by equal or opposite subscripts. Both still give
one win, although the top grade changes. Identities are
fixed throughout.
has the same value in every score array producing
167
the reports. We call it universally identified if this
168
holds for every possible report.
169
3.1 The missing starting point
170
Lemma 1. The feasible grade words are exactly
171
the rotations of the individual rows preserving
172
∑︁
r C(yr).
173
Proof. Moving a leading pass to the end costs
174
L/P wins in every file and N on the grid. Moving
175
a leading failure instead adds L/N and P, respec-
176
tively. Thus every collection of rotations preserving
177
the grid total works, keeping identities attached to
178
slots. Figure 2 illustrates one row.
179
Conversely, the mean over all files fixes the
180
pooled grid count by symmetry. To see what else is
181
visible, write Wij for the win against failure j by
182
pass i, and wi =
∑︁
j Wij. Swap the two failures
183
assigned to a pair of passes, holding the other edges
184
and all other rows fixed. Differences of file totals
185
reveal every rectangle contrast of W. Summing
186
over the second failure ℓ gives
187
∑︂
ℓ
(Wij − Wiℓ − Whj + Whℓ)
188
= N(Wij − Whj) − (wi − wh).
189
This identifies wi − wh modulo N. In the ranked
190
list, N − wi failures precede pass i. The residues
191
locate every pass in the gaps between consecutive
192
failures on a circle, up to a common origin. The
193
gap counts fix [y]. With one pass or one failure
194
only one circle exists. □
195
This argument specializes the connection be-
196
tween cycle imbalances and source-to-sink changes
197
in acyclic orientations (Pretzel, 1986; Develin et al.,
198
2016). Absolute totals now impose a constraint
199
across different questions.
200
Theorem 1. For R ≥ 2, the average of a common 201
function f(y) is universally identified if and only 202
if 203
f(y) = aC(y) + b([y]) (1) 204
for a constant a and any function b. 205
Proof. Lemma 1 proves sufficiency. Take any 206
two words starting with a pass. Rotate the first by 207
one step. On a second row start with the rotation 208
of the second word and undo it. All file changes 209
cancel. Hence a step starting with a pass must 210
change f by the same amount d1 on every word. 211
Likewise a failure gives a fixed d0. Following a 212
full circle, Pd1 + Nd0 = 0. Subtracting (d0/P)C 213
leaves a rotation-invariant function. □ 214
For a rank-weighted statistic
∑︁
i wiyi this per- 215
mits precisely weights affine in rank. Move a 216
leading member of a grade with at least two slots. 217
The change must be constant over all tails with 218
fixed counts. Swapping a pass and failure in any 219
two tail positions shows all successive differences 220
wi−1 −wi coincide. The two-slot case is automatic. 221
Conversely C(y) =
∑︁
i(T − i)yi −
(︁P
2
)︁
. 222
The budget boundary. Draw a uniform K- 223
subset without replacement. The probability of 224
success on one question equals 225
FK(y) =
T
∑︂
i=1
yi
(︁T−i
K−1
)︁
(︁T
K
)︁ . (2) 226
The weight counts subsets in which rank i wins 227
(Gui et al., 2026; Wang et al., 2026). Only K = 228
1, 2 have affine weights. The weight vectors form a 229
triangular basis in reverse rank order, so no nonzero 230
linear combination of the other budgets has a uni- 231
versally identified mean. This failure needs just two 232
slots to change scores, one per row in the necessity 233
proof. Each change may be arbitrarily large. 234
Even observing every other budget can leave a 235
missing K ≥ 3 ambiguous. Appendix A constructs 236
examples and explains why this stronger failure 237
can be numerically tiny. With heterogeneous lists, 238
recover F2 by using grade-count strata or weighting 239
pair accuracy by the probability of a mixed pair 240
(Wang et al., 2026). A plain average of per-question 241
pair scores need not work. 242
3.2 How much can be missing? 243
Theorem 2. For m passes and m failures, let 244
A, B be the minimum and maximum total wins 245
3
across files. The possible numbers of passing full-
246
list winners are exactly the integers in
247
[max(0, B − (m − 1)R), min(R, A)]. (3)
248
Every pattern of row successes of an allowed size
249
is possible, independently for each judge.
250
Proof. A passing top always wins its pair and
251
a failing top always forces a loss. For sharpness
252
scan each row from the top, taking a step +1 for
253
a failure and −1 for a pass. Write lr, hr for the
254
walk’s minimum and maximum. Its least attainable
255
wins are −lr. Each excess pass in any prefix forces
256
a win. Matching each pass to an unused earlier
257
failure whenever available attains the bound, since
258
an unmatched pass appears precisely at a new low.
259
Reversing grades gives maximum m − hr. Thus
260
A = −
∑︁
r lr and B = mR −
∑︁
r hr.
261
Rotating a prefix to the end changes all reports
262
by the height at the cut. A pass on top needs a
263
down-step next, allowing every height from lr + 1
264
through hr. A failure permits lr through hr − 1. A
265
closed unit walk crosses each level boundary both
266
ways. For any s desired successes, the possible
267
total shifts fill the integer interval from
∑︁
lr + s to
268
∑︁
hr − R + s. It contains zero exactly under (3).
269
□
270
Thus even a method that knows the indexed ta-
271
ble can face worst-case accuracy loss one if it must
272
pick a judge deterministically. When all J intervals
273
cover [0, R], the sharp randomized loss is 1 − 1/J.
274
The least probable choice can be made uniquely
275
perfect and the rest always wrong. Uniform ran-
276
domization attains the bound. Appendix B gives
277
sharp simultaneous bounds for every K given full-
278
grid credit and proves the endpoints in Figure 1.
279
4 Certificates on real answer pools
280
How much of this ambiguity survives the grade
281
imbalance, score ties and duplicates of recorded an-
282
swers? We use the fixed fields in Table 2, described
283
in §5. These are exploratory certificates on the two
284
question splits used for selection and deployment.
285
Labels, slot identities and every score tie are fixed.
286
Each indexed file reports a separate aggregate for
287
each source and pass count, with exposure uniform
288
within grade. We allow arbitrary new scalar val-
289
ues on edited slots. This does not assume that a
290
change in a model’s parameters would realize the
291
new scores.
292
Pool K h Sel. Dep. Edits Slots
College 64 1 1.005 1.901 102 66752
College 8 8 0.158 0.299 1796 66752
GSM 32 4 0.625 0.572 134 10240
GSM 8 8 0.155 0.034 616 10240
Table 1: Every order with every report unchanged. We
certify the displayed minimum adjacent gaps in points,
rounded down. h caps edits per question per judge. The
last two columns give the maximum edits per judge and
total slots on deployment. The search gives sufficient
budgets.
Search and check. Cut only between distinct 293
scores. Moving a prefix of i passes and j failures 294
to the bottom changes the mean pair credit on that 295
row by j/N − i/P, including half credit for ties. 296
Equivalently promote the remaining suffix. Charge 297
the shorter side in slots, counting duplicates. Keep 298
zero-shift changes or combine two rows with oppo- 299
site shifts in the same stratum. Greedily combine 300
disjoint operations to reach a target accuracy band 301
per judge. Homogeneous rows remain untouched. 302
If every judge can reach every one of J disjoint 303
bands, assigning the bands bijectively proves all J! 304
orders. A separate checker verifies each change ma- 305
trix has zero rectangle contrasts, checks its pooled 306
shift exactly, and recomputes subset accuracy with 307
integer counts including top ties. It never calls the 308
search procedure. 309
Results. On College Math, 102 edits per judge 310
suffice for all 24 orders with a 1.90-point minimum 311
gap at K = 64 (Figure 3A). This is 0.153% of 312
slots, though up to 9.8% of questions. Another 313
construction guarantees a 5.60-point lead with the 314
same one-per-row cap. At K = 8 the effect is 315
harder to produce. Our one-edit search failed to 316
certify all orders on either archive. Eight edits per 317
row suffice on both splits of each, including all 720 318
GSM orders (Table 1). The smallest guaranteed gap 319
there is only 0.034 points. These results quantify 320
what the reports permit. We now return to choices 321
among the observed judges. 322
5 Buying a selection decision 323
Design. We used PPE for development. We spec- 324
ified three assessment settings, a primary compari- 325
son, a one-point threshold for practical benefit, and 326
an analysis plan before inspecting the new pilot 327
decisions. We then made numerical predictions 328
from the pilot and froze them before combining 329
selection or deployment grades with scores. The 330
4
44 46 48 50
College Math best-of-64 success (%)
Ace 7B
Ace 72B
Qwen 1.7B
Llama 1B
A Every judge can occupy every position
−1.2 −0.8 −0.4 0.0 0.4
Change in deployment success (points)
College
GSM
RB2
B Early direct minus pair halving
Figure 3: Two experiments. A Dark dots give the observed accuracies. Each judge can attain a value in each green
band while preserving every pair report, by changing at most one score per affected question. Assign distinct bands
to realize a desired order. B Keep the actual scores fixed and change the selection method. Diamonds are pilot
forecasts, points are realized changes, and bars are adjusted bootstrap intervals. The target here is best of eight for
College and GSM, and best of four for RB2.
Judges T K Pilot Select Deploy
College 4 64 8 522 1,044 1,043
GSM 6 32 8 160 320 320
RB2 17 4 4 344 690 691
Table 2: Question counts in three disjoint roles. Each
question has T graded answers. Deployment selects one
of K with a single judge chosen on the selection split.
versioned plans concern our own access to these
331
data. They are private timestamped records. Many
332
scores are publicly available. We knew panel sizes
333
and grade counts. Exploratory analyses include the
334
inverse certificates, omitted competitors and source
335
attribution.
336
Panels. On College Math (Tang et al., 2024)
337
we use AceMath-RewardBench (Liu et al., 2025;
338
NVIDIA, 2025), including its 7B and 72B judges.
339
We add two Skywork Reward V2 judges, Qwen3
340
1.7B and Llama 3.2 1B (Liu et al., 2026; Sky-
341
work AI, 2025d,c), scoring the same 64 answers
342
per question. Generator identifiers for individual
343
slots are unverified. The second panel uses the
344
six bfloat16 verifiers on Qwen2.5 1.5B answers
345
to GSM8K (Cobbe et al., 2021; Borobia et al.,
346
2026b,c,a). Both tasks use the archived correct-
347
ness grades. RB2 uses 17 scalar judges on ordinary
348
four-answer items (Malik et al., 2026; Allen Insti-
349
tute for AI, 2025b,a). Success means retrieving the
350
designated reference. Every item has one positive.
351
Varying a distractor is possible here even though
352
balanced rematching is impossible.
353
We group near-duplicate question texts across
354
archives, excluding overlaps with development and
355
retaining one representative per group. We split
356
by hashed question group, stratifying RB2 by cat-
357
egory (Appendix C). Within a question repeated
358
texts keep their slot multiplicity and share their first 359
stored score. No judge trains on any split in our 360
study. 361
Outcome. A lab selects one judge for the entire 362
deployment panel. For judge j let uj be the mean 363
of (2) on all deployment questions, including homo- 364
geneous ones. In a tie block use its fraction passing 365
at every tied rank. For a pair of judges let Dij be 366
the chance their selected grades differ on the same 367
question, subset and uniform slot priority. We inte- 368
grate these draws exactly (Appendix D). With lab 369
choice probabilities p, two independent labs switch 370
judges with probability 1 − p⊤p and disagree in 371
grade with probability p⊤Dp. Replacing the first 372
policy by one with probabilities q changes mean 373
accuracy by (q − p)⊤u. No coupling of labs can 374
change this last number. 375
5.1 The same call budget 376
Assume labels and answers are available. Charge 377
one call per judge scoring a distinct answer on a 378
question. A scalar can serve many comparisons. A 379
policy may spend at most 192J calls for J judges, 380
equivalent to one mixed pair on each of 96 ques- 381
tions per judge. We also assess 48 and 384 calls 382
per entry. These prices exclude obtaining grades, 383
generating answers and differences in model size. 384
Each lab permutes selection questions without re- 385
placement, permutes slots independently per ques- 386
tion and uses an independent uniform model prior- 387
ity for tied totals. Methods share these draws. Pair 388
takes the first pass and first failure in the permu- 389
tation on each mixed question. It scores half on a 390
tie. Direct scores the first K answers and returns 391
the mean grade among the maxima. Homogeneous 392
slates contribute no distinction and cost zero. Pair 393
can use a question with a pure K-subset if its full 394
5
pool is mixed.
395
Early. Obtaining the winning grade can cost less
396
than finding the top response (Sui and Tang, 2026).
397
Start with one distinct input per grade. Query the
398
grade opposite the current maximum until that side
399
is exhausted. On a mixed tie at the maximum, con-
400
tinue with a remaining side. A final mixed tie re-
401
quires all distinct scores. For a pure winning grade
402
the cost is exactly the number of distinct losing-
403
grade inputs plus the index of the first winning-
404
grade input that beats every loser. Until this de-
405
cisive input appears, some losing score can still
406
catch up. Afterward the rule queries only remain-
407
ing losers. Thus every completed slate has the ex-
408
act Direct grade. We check the offline cost against
409
an online implementation and measure throughput
410
separately.
411
Primary test. Use successive halving (SH)
412
(Karnin et al., 2013; Jamieson and Talwalkar, 2016)
413
for both Pair and Early. In s = ⌈log2 J⌉ stages,
414
spend up to cumulative caps ⌊192Ja/s⌋ for stage
415
a. Keep the top half rounded up by cumulative
416
credit on shared completed questions. Charge un-
417
finished work at each cap, discard that question
418
and move on. The primary contrast is Early SH
419
minus Pair SH. We also evaluate 14 alternatives
420
including exhaustive SH, all crossings on the same
421
inputs, direct evaluation with a control variate and
422
sampling pairs conditional on mixed K-subsets
423
(Appendix E).
424
Forecast and inference. We paid separately for
425
all pilot scores and simulated labs on pilot ques-
426
tions resampled to the size of the selection inven-
427
tory. No pilot scores enter the fixed policies. We
428
predict signed effects using the pilot utility vec-
429
tor. For actual selection we simulate 32,768 labs
430
per panel at the main budget, using eight indepen-
431
dent banks of 128 random permutations per ques-
432
tion. Monte Carlo standard errors for the primary
433
gain range from 0.006 to 0.021 points. These labs
434
measure randomization within a fixed panel. For
435
variation across questions we independently boot-
436
strap selection and deployment in strata, rerunning
437
1,024 labs on each of 2,048 resamples. We use
438
Bonferroni-adjusted two-sided percentile intervals
439
for the three primary contrasts. These are approx-
440
imate intervals under prompt resampling, condi-
441
tional on the fields, candidate pools per prompt and
442
source mix.
443
Forecast Gain 98.33% interval
College -0.261 -0.255 [-0.548, -0.060]
GSM -0.527 -0.436 [-1.278, +0.219]
RB2 -0.177 -0.106 [-0.821, +0.092]
Table 3: Early SH minus Pair SH in deployment percent-
age points. The sign favors the cheaper pair observations
on all three panels. Only the College interval excludes
zero.
Judge Grade Better Worse
College 57.31 3.02 7.13 19.24
GSM 51.06 4.42 17.10 30.87
RB2 6.54 0.75 2.27 4.25
Table 4: Paired labs changing from Pair SH to Early SH.
First two columns give percentage disagreement. Last
two give percentages of runs gaining or losing at least
one deployment accuracy point. Opposite changes can
cancel.
5.2 Does direct evaluation help? 444
No large average advantage. All upper end- 445
points in Table 3 are below +0.22 points, well 446
below the prespecified one-point gain. Two inter- 447
vals span zero and one extends to a loss exceeding 448
a point. Changing the policy can matter in a given 449
run. On GSM, moving to Early SH improves the 450
judge by a point or more in 17% of runs and wors- 451
ens it by at least as much in 31% (Table 4). The 452
relatively small mean differences coexist with quite 453
frequent reversals. 454
Why a proxy works here. Even given every ran- 455
dom pair on every selection question, pair accuracy 456
need not order judges by deployment success. In 457
these fields it does identify the same leader on every 458
panel, as does direct selection using all K-subsets. 459
The match extends to 151 of 157 two-judge restric- 460
tions, all six discrepancies on RB2. These overlap- 461
ping pairs describe three fields. They provide no 462
independent replications. All three Early SH gains 463
remain negative when excluding the pilot winner 464
or restricting to the pilot top three. 465
Coverage then matters. Early saves 49.9%, 466
39.8% and 11.4% of exhaustive calls on mixed 467
slates, respectively. On GSM, Early SH completes 468
88 questions on average across stages versus 192 469
for Pair SH. At the same budget, ordinary Pair with- 470
out elimination achieves 84.55% against 84.08% 471
for Early SH. The best estimated methods differ 472
across panels (Appendix E). The main design gives 473
little evidence about settings in which the proxy 474
6
favors the wrong leader.
475
Forecasting is harder than the signs suggest.
476
Pilot estimates of all three gains fall within 0.10
477
points of the finite-panel estimates. A zero forecast
478
misses by 0.11–0.44 points. Yet pilot resampling
479
predicts switches for ordinary Pair of 49.6%, 34.7%
480
and 48.6% against 55.8%, 46.3% and 31.4%. A
481
Gaussian forecast accounting for shared-pair co-
482
variance still errs by 5.7–16.6 points. Three fore-
483
casts cannot establish calibration. In particular,
484
frequent switches among near-equivalent judges
485
have little leverage on mean utility.
486
5.3 Where opponent variation enters
487
For a separate diagnostic, sample 96 selection ques-
488
tions with at least two slots per grade. Sample up
489
to five disjoint pairs per question. Fix the questions,
490
selected slots and model priority, then redraw the
491
matching. This switches the selected model 13.21%
492
of the time on College and 10.44% on GSM, chang-
493
ing deployment grades 0.54% and 0.89% of the
494
time. Comparing every pass to every failure among
495
the sampled slots averages away matching random-
496
ness at no additional scalar cost. It improves mean
497
utility by just 0.040 and 0.093 points.
498
The same distinction matters on PPE. Over re-
499
peated prompt splits on IFEval, changing only op-
500
ponents switches the selected judge 25.59% of the
501
time and changes held-out best-of-32 grades 6.91%
502
of the time. Averaging improves accuracy by 0.32
503
points. Adding three judges eliminates all observed
504
fixed-split switches. Resampling selection prompts
505
as well as assignments changes the problem again
506
(Appendix F). A large switch rate alone is a poor
507
guide to the value of averaging.
508
6 What to retain
509
When scores are available, compute each judge’s
510
descending grade vector, replacing ties with the
511
mean within their block. Release its average ȳ
512
across questions of a common pool size, together
513
with the question count and tie policy. Equation (2)
514
recovers the entire mean curve from T numbers.
515
Conversely, reading the equation from K = T
516
down recovers ȳ by back substitution from the
517
curve. Reporting one more matching can never
518
guarantee this information. For comparisons across
519
judges, preserve aligned per-question summaries
520
privately to estimate uncertainty. Aggregate pro-
521
files alone cannot recover prompt covariance or
522
disagreement.
523
When commissioning a new evaluation, first 524
specify which pool, subset and grading rule de- 525
fine success. Account separately for evaluation and 526
data acquisition. Assessment of assignment effects 527
can compare all crossings of already scored slots. 528
If the use case requires exactly the winning grade 529
on a sampled slate, batched Early is an option. For 530
choosing among judges with a fixed budget, our 531
strongest evidence for Pair comes from fields where 532
its preferred judge transfers. The negative results 533
for direct evaluation cannot certify that this condi- 534
tion holds elsewhere. 535
7 Related work 536
Prior work already shows that preference accu- 537
racy can miss downstream behavior (Wen et al., 538
2025; Zhou et al., 2025) and that sampling nega- 539
tives changes ranking metrics (Krichene and Ren- 540
dle, 2020). Wen et al. (2025) compare breadth and 541
depth by correlation with regret under a synthetic 542
gold model. Our outcome is the expected grade of 543
the answer chosen by a selected judge on disjoint 544
questions. 545
A full ROC curve can determine best-of-N un- 546
der independent draws (Dorner et al., 2026). Our 547
population consists of finite answer pools. The 548
rank weights and best-of-two link to within-prompt 549
AUC are known (Gui et al., 2026; Wang et al., 550
2026). Whitehill (2019) enumerates binary order- 551
ings of given AUC. Shi et al. (2024) bound prefix 552
measures using partial AUC. Viola (2026) studies 553
attainable routing performance subject to evalua- 554
tor summaries and gives the cost in pair errors of 555
forcing a top choice. The question here is what 556
survives all indexed totals simultaneously. The 557
rotation characterization, across-question cancel- 558
lation and finite witnesses address that stronger 559
observation. 560
8 Conclusion 561
The ability to certify a decision and the ability to 562
estimate it cheaply can come apart. Equal expo- 563
sure under every matching leaves the starting point 564
of the ranked grades uncertain. With the original 565
scores, retaining grades by rank repairs this loss. 566
When scores cost money, reaching more questions 567
with a proxy can still select a better judge. 568
Limitations 569
The inverse model permits independently chosen 570
real scores, including large changes. It does not 571
7
measure how likely a particular order is under re-
572
training. Strict-order necessity arguments need the
573
stated assignment family. The empirical witnesses
574
accommodate actual ties and duplicate slots but
575
give inner bounds on ambiguity. Other exposure
576
rules reveal different information.
577
Our measured decisions concern fixed judge ros-
578
ters, overlapping model families and finite answer
579
pools. Generalization to fresh generators, larger
580
budgets and human judgments remains open. Pub-
581
lic questions can overlap training. The text filter
582
may miss paraphrases or merge distinct questions.
583
Grade checks are partial. RB2 measures retrieval
584
of a designated answer. Correct final answers need
585
not reflect valid reasoning. Intervals may miscover
586
under residual dependence or near ties, and power
587
is limited for sub-point gains. The pilot forecasts
588
require many more calls than a single evaluation.
589
Scores per call vary in cost and numerical repro-
590
ducibility. Our interventions neither generate new
591
answers nor establish effects on training.
592
Ethics statement
593
We use public research releases under their respec-
594
tive terms. We provide reconstruction code, ag-
595
gregate measurements and anonymous certificates
596
without republishing answer texts or model weights.
597
Score-aware constructions could facilitate selective
598
reporting. Fixing and disclosing candidate inclu-
599
sion, pairing, tie rules and deployment metrics be-
600
fore scoring makes such choices easier to audit. An
601
arbitrary response ordering in a proof should never
602
be attributed to an actual model.
603
References
604
Allen Institute for AI. 2025a. reward-bench-2-results.
605
Hugging Face dataset, revision b19c703.
606
Allen Institute for AI. 2025b. RewardBench 2 Evalua-
607
tion Dataset. Hugging Face dataset, revision 7ff0885.
608
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten
609
Bosma, Henryk Michalewski, David Dohan, Ellen
610
Jiang, Carrie Cai, Michael Terry, Quoc Le, and
611
Charles Sutton. 2021. Program Synthesis with Large
612
Language Models. arXiv:2108.07732.
613
Hector Borobia, Elies Seguí-Mas, and Guillermina
614
Tormo-Carbó. 2026a. Quantized reward-model veri-
615
fiers in Best-of-N: candidate pools and verifier scores.
616
Hugging Face dataset, revision eaa2378.
617
Hector Borobia, Elies Seguí-Mas, and Guillermina
618
Tormo-Carbó. 2026b. Quantized reward-model ver-
619
ifiers in Best-of-N mathematical answer selection:
620
accuracy, memory and value retention. Manuscript 621
submitted to Neurocomputing. 622
Hector Borobia, Elies Seguí-Mas, and Guillermina 623
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code, 624
analysis plans and analysis scripts. GitHub reposi- 625
tory, tag v1.0-submission. 626
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, 627
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias 628
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro 629
Nakano, Christopher Hesse, and John Schulman. 630
2021. Training Verifiers to Solve Math Word Prob- 631
lems. arXiv:2110.14168. 632
Mike Develin, Matthew Macauley, and Victor Reiner. 633
2016. Toric partial orders. Transactions of the Amer- 634
ican Mathematical Society, 368(4):2263–2287. 635
Florian E. Dorner, Yatong Chen, André F. Cruz, and 636
Fanny Yang. 2026. ROC-n-reroll: How verifier im- 637
perfection affects test-time scaling. In International 638
Conference on Learning Representations. 639
EvalPlus Team. 2023. EvalPlus v0.2.0: MBPP+ release. 640
GitHub release. 641
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, 642
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua 643
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How 644
to Evaluate Reward Models for RLHF. In Interna- 645
tional Conference on Learning Representations. 646
Fabrice Gamboa, Alexandre Janon, Thierry Klein, and 647
Agnès Lagnoux. 2014. Sensitivity analysis for multi- 648
dimensional and functional outputs. Electronic Jour- 649
nal of Statistics, 8(1):575–603. 650
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and 651
Maolin Wang. 2026. Whether or Where? Tail Cal- 652
ibration Signals Finite-Budget Reward Hacking in 653
Best-of-N Selection. arXiv:2610.34375. 654
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul 655
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja- 656
cob Steinhardt. 2021. Measuring Mathematical Prob- 657
lem Solving With the MATH Dataset. In Proceedings 658
of the Neural Information Processing Systems Track 659
on Datasets and Benchmarks, volume 1. 660
Kevin Jamieson and Ameet Talwalkar. 2016. Non- 661
stochastic Best Arm Identification and Hyperparame- 662
ter Optimization. In Proceedings of the 19th Interna- 663
tional Conference on Artificial Intelligence and Statis- 664
tics, volume 51 of Proceedings of Machine Learning 665
Research, pages 240–248. 666
Zohar Karnin, Tomer Koren, and Oren Somekh. 2013. 667
Almost Optimal Exploration in Multi-Armed Bandits. 668
In Proceedings of the 30th International Conference 669
on Machine Learning, volume 28 of Proceedings of 670
Machine Learning Research, pages 1238–1246. 671
Walid Krichene and Steffen Rendle. 2020. On Sampled 672
Metrics for Item Recommendation. In Proceedings 673
of the 26th ACM SIGKDD International Conference 674
8
on Knowledge Discovery and Data Mining, pages
675
1748–1757.
676
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji-
677
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang
678
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork-
679
Reward-V2: Scaling Preference Data Curation via
680
Human-AI Synergy. In International Conference on
681
Learning Representations.
682
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and
683
Lingming Zhang. 2023. Is Your Code Generated
684
by ChatGPT Really Correct? Rigorous Evaluation
685
of Large Language Models for Code Generation. In
686
Advances in Neural Information Processing Systems,
687
volume 36.
688
Zihan Liu, Yang Chen, Mohammad Shoeybi, Bryan
689
Catanzaro, and Wei Ping. 2025. AceMath: Advanc-
690
ing Frontier Math Reasoning with Post-Training and
691
Reward Modeling. In Findings of the Association for
692
Computational Linguistics: ACL 2025, pages 3993–
693
4015.
694
LMArena. 2024. ppe-result-data. Hugging Face dataset,
695
revision e12638f.
696
LMArena. 2026. PPE: Scoring implementation.
697
GitHub repository, revision d10a92f.
698
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob
699
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and
700
Nathan Lambert. 2026. RewardBench 2: Advancing
701
Reward Model Evaluation. In International Confer-
702
ence on Learning Representations.
703
NVIDIA. 2025. AceMath-RewardBench. Hugging
704
Face dataset, revision 4dcc58e.
705
Art B. Owen. 2013. Variance components and gener-
706
alized Sobol’ indices. SIAM/ASA Journal on Uncer-
707
tainty Quantification, 1(1):19–41.
708
Oliver Pretzel. 1986. On reorienting graphs by pushing
709
down maximal vertices. Order, 3(2):135–153.
710
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack-
711
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju-
712
lian Michael, and Samuel R. Bowman. 2024. GPQA:
713
A Graduate-Level Google-Proof Q&A Benchmark.
714
In First Conference on Language Modeling.
715
Wentao Shi, Chenxu Wang, Fuli Feng, Yang Zhang,
716
Wenjie Wang, Junkang Wu, and Xiangnan He. 2024.
717
Lower-Left Partial AUC: An Effective and Efficient
718
Optimization Metric for Recommendation. In Pro-
719
ceedings of the ACM Web Conference 2024, pages
720
3253–3264.
721
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.1-
722
8B. Hugging Face model card, revision cba2f84.
723
Skywork AI. 2025b. Skywork-Reward-V2-Llama-
724
3.1-8B-40M. Hugging Face model card, revision
725
412c425.
726
Skywork AI. 2025c. Skywork-Reward-V2-Llama-3.2- 727
1B. Hugging Face model card, revision b755d39. 728
Skywork AI. 2025d. Skywork-Reward-V2-Qwen3- 729
1.7B. Hugging Face model card, revision e51ea3e. 730
Skywork AI. 2025e. Skywork-Reward-V2-Qwen3-8B. 731
Hugging Face model card, revision 6f19fde. 732
Yuhe Sui and Yingzhi Tang. 2026. Certify the Decision, 733
Not Every Score: Exact Top-k Selection from Few 734
Evaluations. arXiv:2610.14996. 735
Zhengyang Tang, Xingxing Zhang, Benyou Wang, and 736
Furu Wei. 2024. MathScale: Scaling Instruction Tun- 737
ing for Mathematical Reasoning. In Proceedings of 738
the 41st International Conference on Machine Learn- 739
ing, volume 235 of Proceedings of Machine Learning 740
Research, pages 47885–47900. 741
Michele Viola. 2026. Ninety-Six Percent Correct: What 742
an Evaluator’s Agreement with Reality Guarantees 743
About Decision Regret. arXiv:2611.41627. 744
Xiaoyang Wang, Tianrui Wang, and Christo- 745
pher C. Yang. 2026. The Harm Audits Can’t 746
See: How Reward-Model Bias Reaches Users. 747
arXiv:2612.02240. 748
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, 749
Abhranil Chandra, Shiguang Guo, Weiming Ren, 750
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max 751
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang 752
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More 753
Robust and Challenging Multi-Task Language Un- 754
derstanding Benchmark. In Advances in Neural In- 755
formation Processing Systems, volume 37. 756
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu, 757
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and 758
Le Sun. 2025. Rethinking Reward Model Evaluation: 759
Are We Barking up the Wrong Tree? In International 760
Conference on Learning Representations. 761
Jacob Whitehill. 2019. How Does Knowledge of the 762
AUC Constrain the Set of Possible Ground-Truth 763
Labelings? In Proceedings of the AAAI Conference 764
on Artificial Intelligence, volume 33, pages 5425– 765
5432. 766
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng 767
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong, 768
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui, 769
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com- 770
prehensively Benchmarking Reward Models in LLM 771
Alignment. In International Conference on Learning 772
Representations. 773
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha 774
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and 775
Le Hou. 2023. Instruction-Following Evaluation for 776
Large Language Models. arXiv:2311.07911. 777
9
A Identification at a missing budget
778
We show how to conceal exactly one mean Fk for
779
any 3 ≤ k ≤ T. In the two-row construction of
780
Theorem 1, choose a leading member from a grade
781
with at least two slots. The tails can then differ
782
by exchanging a pass and failure at any adjacent
783
positions i + 1, i + 2. Rotate one word and undo
784
the other. Choosing the direction gives a change in
785
the sum of the rank profiles equal to
786
±(ei − 2ei+1 + ei+2).
787
Here ei denotes the ith coordinate vector. The grid
788
shift cancels. Every indexed report is identical.
789
By Pascal’s identity the change in the summed
790
numerator of (2) for size l ≥ 3 is ±
(︁T−i−2
l−3
)︁
.
791
Set s = k − 3. For j = 0, . . . , s take
(︁s
j
)︁
copies
792
of this pair of rows with i = T − 2 − j and sign
793
(−1)s−j. Binomial inversion gives
794
s
∑︂
j=0
(−1)s−j
(︃
s
j
)︃(︃
j
l − 3
)︃
= 1{l=k}.
795
This uses R = 2k−2 rows. Each changes only
796
one scalar. The gain is 1/(R
(︁T
k
)︁
) at k and zero
797
elsewhere. This construction demonstrates exact
798
ambiguity. For agreement on all other budgets
799
there is also a stringent size constraint. Let di be
800
the integer change in total grade at rank i. Consider
801
G(z) =
∑︂
i
di(1 + z)T−i
.
802
Its coefficient of zl−1 is precisely the change in
803
summed numerator at l. Thus G(z) = czk−1 for an
804
integer c. Re-expanding in powers of 1 + z shows
805
d is supported on the last k ranks, with alternating
806
binomial coefficients multiplied by c. Since |di| ≤
807
R, the mean change is at most
808
1
(︁T
k
)︁(︁ k−1
⌊(k−1)/2⌋
)︁.
809
This constraint uses strict grades per rank. Mixed
810
ties can yield noninteger changes, in which case
811
the magnitude bound still holds without the integer
812
restriction.
813
B The finite grid envelope
814
The full family of assignments reveals more than
815
the total grid win count C. Nevertheless for many
816
values of C even the most extreme utilities compat-
817
ible with that count remain possible under a single
818
common family of reports.
819
Upper envelope. Assume strict orders on R rows 820
of composition (P, N). Give each row P passes 821
indexed by descending score among passes. To 822
maximize average FK at any K, distribute C wins 823
among passes in order of increasing within-grade 824
index j, breaking index ties by row. Give each pass 825
as many of the remaining wins as possible up to 826
N. A pass with w wins goes immediately before 827
the last w failures. Multiple passes in one gap can 828
appear in their assigned order. 829
Indeed, this pass has P − j + w slots below it, 830
so its contribution to the numerator of (2) is 831
hj(w) =
(︃
P − j + w
K − 1
)︃
. 832
For K = 1 all configurations agree. For K ≥ 2 its 833
first difference is
(︁P−j+w
K−2
)︁
, increasing weakly in 834
w and decreasing weakly in j. Drop the ordering 835
constraints temporarily. With two counts strictly 836
between zero and N, transferring wins between 837
them at fixed total gives a convex function, so one 838
endpoint is at least as good as the current point. 839
Continue until at most one count is partial. By the 840
first-difference formula, swapping a larger count 841
to a smaller index cannot decrease the objective. 842
This produces the claimed allocation and satisfies 843
the original ordering constraints. It works simul- 844
taneously for all K. To obtain the lower envelope, 845
maximize failures by exchanging grades and using 846
RPN − C wins, then complement. 847
Joint attainment under all reports. If P and 848
N both divide C, the upper construction has each 849
pass beating every failure or none, and the lower 850
construction has each failure beating every pass or 851
none. Thus every file gives LC/(PN) total wins 852
under either construction. For Figure 1, R = 1, 853
P = N = L = 8, C = 56. At K = 8, failure in 854
the upper construction requires missing all seven 855
leading passes and drawing at least one failure, 856
with probability
(︁9
8
)︁
/
(︁16
8
)︁
. Success in the lower 857
construction requires missing one specified failure, 858
with probability 1/2. For an arbitrary observed ta- 859
ble, further constraints can make the sharp interval 860
narrower. 861
Why the empirical search checks every file. 862
For a row let D be the change in the full ma- 863
trix of pair credits, doubled so ties count one. If 864
Dij −Di1 −D1j +D11 = 0 for all entries, D is ad- 865
ditive in pass and failure identity. Any assignment 866
with uniform exposure has change in mean credit 867
∑︁
ij Dij/(2PN), including copies. Our verifier 868
10
checks these equalities directly for each witness
869
and their sum within each stratum. For a block
870
containing p passes and f failures, with z lower
871
slots, its contribution to the subset numerator is
872
∑︂
a≥1,b≥0
(︃
p
a
)︃(︃
f
b
)︃(︃
z
K − a − b
)︃
a
a + b
.
873
Infeasible choices have zero coefficient. Scaling
874
by the least common multiple of 1, . . . , T gives
875
exact integer comparisons. We check every judge
876
in every band and the ordering of the band extrema.
877
These combinatorial checks assume no scoring con-
878
straint between distinct questions.
879
C Panel construction
880
Question identity. We tokenize normalized ques-
881
tion strings into word and punctuation tokens. Link
882
identical strings and pairs sharing at least 85% of
883
the smaller set of token four-grams. For fewer than
884
five distinct four-grams require equal sets. Take
885
connected components, exclude those shared with
886
PPE, and process College, GSM and RB2 in that
887
order. Select the minimum hashed representative
888
per component and allocate each component once.
889
A second deterministic hash orders components
890
for splitting within source. Use rounded fractions
891
20% and 40% for pilot and selection, with the re-
892
mainder for deployment. We retain exact answer-
893
slot multiplicities. Our text checks do not remove
894
dependence due to common templates or model
895
families.
896
Scoring. For College we keep the original order
897
in AceMath-RewardBench and the two historical
898
judge outputs. For the two additional reward mod-
899
els we tokenize a question and one candidate in
900
the native chat format. We use bfloat16 inference,
901
grouped by sequence length, with the scalar head
902
applied at the final nonpadding position. We check
903
the 8,192-token cap and audit 48 inputs per parti-
904
tion against single-example native inference. Both
905
selection and deployment contain over 66,500 dis-
906
tinct inputs each. For the two new tokenizers, just
907
one deployment slot exceeds 4,096 tokens. Remov-
908
ing that prompt leaves the primary gain at −0.255
909
points. These proxy lengths cannot establish what
910
an older scoring pipeline truncated.
911
For GSM the archive’s six outputs are the PRM
912
at 7B, Skywork at 1.7B, 4B and 8B, its Llama 8B
913
variant and Tulu 8B. The PRM uses its archived
914
scalar reduction over reasoning steps. We join
915
Slots K = T Primary 95% limits
College -0.254 -0.606 -0.476 -0.091
GSM -0.498 -1.292 -1.093 0.094
RB2 -0.106 -0.106 -0.541 0.043
Table 5: Alternative gains in points and unadjusted pri-
mary interval endpoints. The sensitivity columns are
point estimates. RB2 already uses K = T.
by question and candidate index, using only the 916
bfloat16 files. On RB2 the scalar field contains 917
OffsetBias, WorldPM, seven Skywork Reward V2 918
models, three InternLM2 models, two QRM mod- 919
els and three other scalar RMs. We use the ordinary 920
reference plus three alternatives with common text 921
coverage. Full model identifiers and archive revi- 922
sions are in the accompanying manifests. 923
Reliability checks. Ten RB2 source positions 924
have identifier discrepancies despite matching text. 925
Excluding the two retained in selection and four in 926
deployment yields −0.103 points. Dropping each 927
of Factuality, Focus, Math, Precise IF and Safety in 928
turn from both roles gives a range from −0.162 to 929
−0.069. Changing the unit of caching and payment 930
to individual slots gives Table 5. For K = T we 931
change both evaluation and deployment and retain 932
the same budget. The primary policy comparison 933
now concerns far fewer complete slates. 934
As an exploratory check we separately parse un- 935
ambiguous numeric final answers and compare to 936
parseable reference scalars. The check covers 8,511 937
of 66,752 College slots and 6,175 of 10,240 GSM 938
slots, with three disagreements on each. Replac- 939
ing just these labels changes the primary contrast 940
by less than 0.01 points. Allowing unrestricted er- 941
rors on uncovered slots admits either sign. This 942
check supplies little evidence for questions with 943
nonnumeric answers. 944
D Paired grades 945
For two judges consider each pair of possible max- 946
imum score levels. Keep the d slots weakly be- 947
low both. Within these slots let A, B be the two 948
sets at the respective maxima. Skip empty sets. 949
Write X = A \ B, Z = B \ A, H = A ∩ B, 950
U = A ∪ B, and use lower case for cardinalities. 951
Let p(d) =
(︁ d
K
)︁
/
(︁T
K
)︁
. The mass of slates attaining 952
both levels with the earliest sampled member of U 953
11
under the common priority in X is
954
mX = x
u {p(d) − p(d − u)}
955
− {p(d − |B|) − p(d − u)}.
956
Among slates inside the allowed region hitting U,
957
the first boundary slot is uniform on U. Subtract
958
those missing B. Conditional on this event the two
959
choices are independent uniform members of X
960
and B, by separate permutation symmetry within
961
the disjoint sets. Multiply mX by the probability
962
of opposite grades under these draws. Add the
963
symmetric term using Z, A. An earliest slot in
964
H wins for both judges. Summing all levels and
965
averaging questions gives D. Two-dimensional
966
cumulative counts of passes and total slots allow
967
constant-time evaluation of each term after prepro-
968
cessing. Exhaustive small-list tests include exact
969
ties and duplicate texts.
970
E Selection methods and checks
971
Operational definitions. Tables 6 and 7 report
972
the tournament. Each question carries equal weight
973
among completed informative questions. A permu-
974
tation within a grade is inherited from the common
975
slot permutation. Match averages up to five disjoint
976
pairs, limited by the smaller grade count, and Cross
977
averages the entire grid of these same scored slots.
978
Two negatives compares one pass to at most two
979
failures. Mixed pair uses Pair only if the first K
980
slots are mixed. Four runs Direct on min(K, 4)
981
slots. Groups runs Early with the distinct inputs of
982
each grade partitioned into at most three near-equal
983
contiguous groups, small groups first. It queries
984
one group at a time after an initial group per grade.
985
Larger pool and All score the first min(T, 2K)
986
or all T answers, respectively, on mixed lists of
987
that size, then average the K-subset grade using
988
(2). Blend uses the mean of Early and the first
989
pair on the mixed slate. Correct reserves up to
990
one third of the budget for mixed-slate pairs. On
991
fresh questions it runs Early, retaining each initial
992
pair credit. Add to the Early mean one half of the
993
difference between overall pair mean and mean pair
994
credit on the Early questions. These coefficients
995
were fixed before assessment. SH uses the same
996
cumulative halving procedure for Direct, Early or
997
Pair. All unfinished rows consume queries up to
998
the cap. Stages exhaust either budget or questions.
999
Equal cumulative scores after rounding to 10−10
1000
count units use a shared random judge priority. We
1001
check every budget and recompute expected utility 1002
from the choice distributions. 1003
Forecast costs. Pilot collection costs 133,188, 1004
19,956 and 23,358 distinct scalar calls across each 1005
field respectively, including pure questions. The 1006
forecast simulation uses eight independent banks, 1007
128 permutations per question, 2,048 replications 1008
per bank and sampling with replacement. For Pair 1009
we also forecast leader probabilities via Gaussian 1010
perturbations of the pilot’s exact mixed-question 1011
pair means. Independent coordinates use Bernoulli 1012
variance divided by 96. Shared covariance uses 1013
the average within-question covariance plus the 1014
between-question covariance scaled by one minus 1015
the finite selection sampling fraction, all divided 1016
by 96. This approximation treats the pilot as rep- 1017
resentative. Table 8 shows the risks implied by the 1018
three forecasts. 1019
Inference. For each bootstrap draw we resam- 1020
ple entire questions with replacement within roles 1021
and sources and use common random numbers 1022
across policies. We randomly permute selection 1023
occurrences and sample a candidate permutation 1024
from a bank at each visit. The outer bootstrap 1025
uses 16 banks of 128 resamples. Halving the in- 1026
ner sample to 512 changes adjusted limits from 1027
Table 3 to [−0.572, −0.053], [−1.308, 0.253] and 1028
[−0.803, 0.108] points. Holding selection probabil- 1029
ities fixed gives much narrower deployment-only 1030
intervals of [−0.408, −0.115], [−0.661, −0.186] 1031
and [−0.141, −0.049]. These answer a different 1032
conditional question. We retain selection variation 1033
in the main intervals. 1034
The finite best judge is an optimistic reference 1035
for new questions. All three pilot utility maxi- 1036
mizers are also the deployment maximizers. They 1037
are AceMath 72B, the 7B PRM and Skywork Re- 1038
ward V2 Llama 3.1 8B, with deployment accu- 1039
racy 49.03%, 85.42% and 89.87%. An unstu- 1040
dentized bootstrap band for all pairwise deploy- 1041
ment differences uses the 98.33rd percentile of the 1042
range across judges of bootstrap mean errors. Half- 1043
widths of 1.22, 2.99 and 8.03 points illustrate the 1044
difficulty of confidently ordering close competi- 1045
tors. At each secondary budget the main evaluation 1046
uses 8,192 labs. We make no multiplicity-adjusted 1047
claims for secondary contrasts. 1048
Calls and time. We evaluate the two newly 1049
scored heads on the 242 mixed slates out of 522 1050
College pilot questions at K = 8. We measure wall 1051
12
College GSM RB2
Calls per judge 48 192 384 48 192 384 48 192 384
Pair 48.30 48.63 48.79 83.61 84.55 85.00 84.07 88.77 89.63
Match 48.25 48.52 48.68 83.44 84.28 84.74 84.07 88.77 89.63
Cross 48.32 48.57 48.72 83.61 84.42 84.84 84.07 88.77 89.63
Two negatives 48.32 48.64 48.81 83.62 84.54 84.97 84.32 88.96 89.72
Mixed pair 48.41 48.76 48.89 83.58 84.52 85.00 84.07 88.77 89.63
Four 48.18 48.48 48.63 83.19 84.08 84.61 83.57 88.27 89.41
Direct 48.06 48.24 48.36 82.85 83.71 84.20 83.57 88.27 89.41
Early 48.13 48.37 48.50 83.12 84.07 84.58 83.99 88.50 89.53
Groups 48.11 48.34 48.48 83.09 84.01 84.54 83.99 88.50 89.53
Larger pool 48.19 48.26 48.36 83.12 83.79 84.30 83.57 88.27 89.41
All 47.93 48.28 48.30 83.05 83.65 84.12 83.57 88.27 89.41
Blend 48.28 48.58 48.73 83.38 84.33 84.81 84.14 88.66 89.59
Correct 48.06 48.29 48.44 82.96 83.80 84.29 83.47 88.10 89.29
Direct SH 48.09 48.28 48.42 82.79 83.69 84.23 86.48 89.56 89.85
Early SH 48.16 48.41 48.55 83.06 84.08 84.61 86.69 89.63 89.86
Pair SH 48.35 48.67 48.84 83.53 84.52 84.92 87.24 89.73 89.86
Table 6: Expected deployment success (%) under each policy with a pooled cap. Bold indicates the largest unrounded
point estimate per column. Comparing all rows post hoc does not establish statistical superiority. Several methods
coincide by construction for RB2.
College GSM RB2
Judge Grade Near n Judge Grade Near n Judge Grade Near n
Pair 55.8 2.9 80.5 96.0 46.3 4.0 70.4 96.0 31.4 4.0 82.1 96.0
Direct 71.8 4.2 62.9 24.0 67.5 6.0 50.0 26.4 41.7 5.4 75.1 48.0
Early 69.1 3.9 68.4 47.6 60.3 5.3 57.3 44.2 37.4 4.8 78.1 53.7
Mixed pair 50.0 2.1 89.9 96.0 47.2 4.1 70.2 96.0 31.4 4.0 82.1 96.0
Direct SH 71.1 4.1 64.8 36.0 69.1 6.1 47.5 52.4 11.5 1.3 94.0 194.0
Early SH 67.8 3.8 70.6 71.6 61.0 5.3 56.1 88.3 9.2 1.1 95.2 205.5
Pair SH 52.8 2.7 82.4 144.0 48.5 4.2 68.8 192.0 5.5 0.6 97.2 391.0
Table 7: Two independent runs of the same method at 192 calls per entry. Judge and Grade give disagreement (%).
Near gives the percentage choosing within half a point of the best observed deployment judge. The last column per
panel counts average completed informative questions across stages. Later stages may compare only two survivors.
Indep. Joint Replay Realized
College 62.4 50.1 49.6 55.8
GSM 59.4 32.7 34.7 46.3
RB2 66.4 48.0 48.6 31.4
Table 8: Forecast and observed probabilities (%) of
different judges under two independent Pair evaluations
at the main budget.
time in seconds on one H200 per head with bfloat16
1052
inference, including collation, scheduling, transfers
1053
and score extraction after tokenization and warmup.
1054
Recompute every score for each condition. Fixed
1055
batches round lengths to buckets, pad the final
1056
batch of each bucket with real copies and use at
1057
most 64 inputs and 32,768 padded tokens per batch.
1058
Dynamic batches follow the length-sorted measure-
1059
ment schedule. Compare every shared score with
1060
the exhaustive reference.
1061
Medians over three randomized passes for Llama 1062
1B and Qwen 1.7B respectively are 8.52 and 14.27 1063
seconds for fixed exhaustive, 18.65 and 29.27 for 1064
fixed sequential, and 14.10 and 20.73 for fixed 1065
Groups. Fixed batches agree bitwise on shared 1066
scores. Dynamic exhaustive takes 6.88 and 11.53 1067
seconds, and dynamic Groups takes 5.40 and 1068
8.40. The Llama dynamic Groups run changes 1069
one shared score relative to fixed dense. No grade 1070
changes. Timing concerns these sizes and hard- 1071
ware. The small number of runs does not support a 1072
general speedup claim. 1073
F PPE verification 1074
We keep the released GPQA, IFEval, MATH, 1075
MBPP+ and MMLU-Pro question–generator rows 1076
(Rein et al., 2024; Zhou et al., 2023; Hendrycks 1077
et al., 2021; Austin et al., 2021; Liu et al., 2023; 1078
13
EvalPlus Team, 2023; Wang et al., 2024). We re-
1079
construct PPE’s handling of missing score entries
1080
by substituting the minimum valid scalar in the
1081
model file for scoring affected pairs. A repeated
1082
slot is the same slot, whereas different slots with
1083
identical strings can have distinct historical scores.
1084
The inverse theorem uses a different tie and expo-
1085
sure model. For the GPQA certificate the checker
1086
sorts the distinct joint credit vectors within each
1087
row and then sorts rows by their entire supports.
1088
The stored ordinals recover each base and optional
1089
alternative. For probability calculations we count
1090
each legal slot assignment separately before col-
1091
lapsing equal credit vectors.
1092
For the exploratory selection analysis, group
1093
identical whitespace-normalized prompts, retain-
1094
ing all generator rows together. Use 20 repetitions
1095
of five folds, selecting on four and evaluating on
1096
the fifth, with equal weight per question–generator
1097
row. Selection ties use model order. For each of
1098
1,024 random files, select the winner and score its
1099
best-of-32 grade on held-out prompts. Pair distinct
1100
file draws to estimate switch and grade disagree-
1101
ment. The IFEval file jackknife standard errors are
1102
0.55 and 0.15 points respectively, conditional on
1103
these prompts and splits. The other four switch
1104
estimates are 2.81% on GPQA and zero on MATH,
1105
MBPP+ and MMLU-Pro. The enlarged field in-
1106
cludes three additional Skywork judges (Skywork
1107
AI, 2025a,b,e). No switches occurred in this analy-
1108
sis with that field.
1109
Crossing two randomizations. In a separate cal-
1110
culation resample training prompts with replace-
1111
ment and redraw a legal file independently. Re-
1112
peated prompt occurrences share that file. Within
1113
each split evaluate both prompt samples under both
1114
files. Let V be the probability of a different winner
1115
when both factors vary, and VQ, VF the probabili-
1116
ties when only prompts or only files vary at a com-
1117
mon realization of the other factor. For one-hot win-
1118
ners, disagreement is half the squared Euclidean
1119
distance. Variance decomposition thus gives main
1120
file effect V − VQ and interaction VQ + VF − V
1121
(Owen, 2013; Gamboa et al., 2014). We average 16
1122
batches of 128 crossed draws per split. On IFEval
1123
V = 68.02%, VF = 30.05%, with 27.64 points at-
1124
tributable to interaction. Conditional averaging of
1125
file scores changes deployment success by +0.018
1126
points under this law. This differs from the fixed-
1127
split comparison because resampling changes the
1128
margins between judges.
1129
Outside PPE the separate 96-question rematch- 1130
ing calculation uses sample sizes drawn without 1131
replacement from 616 eligible College and 255 1132
GSM questions. There are 16 batches of 1,024 1133
trials. Standard errors across batches for the two 1134
rematching switch percentages are 0.22 and 0.32 1135
points. These trials share a deployment split with 1136
the main analysis. 1137
14
