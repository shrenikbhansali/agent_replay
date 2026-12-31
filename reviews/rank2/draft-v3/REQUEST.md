Please review this anonymous ACL submission. Rendered images show the first eight pages. Extracted text below covers the entire manuscript, including all appendices. Mathematical expressions and tables can lose formatting during extraction.

Should a Judge See More Answers?
Evaluating Selection When the Candidates Change
Anonymous ACL submission
Abstract
001
Would a judge choose a better answer if it
002
could pick from twenty systems instead of four?
003
Across five LLMRouterBench tasks, expanding
004
a random four raised benchmark acceptance by
005
6.37 percentage points. Expanding the four his-
006
torical leaders lowered it by 8.98 points, even as
007
more questions had an accepted answer avail-
008
able. The judge’s information also mattered.
009
Keeping all answers fixed, supplying the source
010
passage improved the effect of expansion by
011
13.57 points on Natural Questions and 12.11 on
012
an exploratory test with human annotations in
013
RAGTruth. Neither result establishes that a raw
014
judge with evidence benefits from expansion.
015
We also give a sharp bound on what knowing
016
the groups can be worth when choosing a judge,
017
even if every pair competes equally often. The
018
worst case costs 18.75 points for four judges on
019
sixteen systems. Across 30 panels, matching
020
fitted judges to their groups changed a third of
021
decisions and gained 0.01 points over swapping
022
the judges.
023
1 Introduction
024
Suppose an evaluator compares choosing from
025
twenty systems with choosing from a random four.
026
The judge does better with twenty. A team already
027
using the four strongest systems takes this as a rea-
028
son to expand. What would make that inference
029
valid?
030
This inference matters for ensembles that select
031
a response after several systems have answered
032
(Jiang et al., 2023; Li et al., 2026). Even when all
033
responses are already in hand, a new candidate can
034
displace a correct answer. An evaluator varying the
035
number of candidates must also decide which sys-
036
tems compete. We call the available set of systems
037
a menu.
038
Figure 1 shows what happened when we re-
039
played the decision on five additional tasks in LLM-
040
RouterBench. We fixed the responses, the judge,
041
each score, the tie rule, the recorded grades and the
042
final twenty candidates. Changing only the initial 043
four reversed the estimated value of expansion. A 044
team starting with the historical leaders would need 045
a different evaluation. 046
How closely should an evaluation match the in- 047
tended menu? We study three decisions. First, we 048
ask when to expand a strong initial set. We pre- 049
dict the effect from historical questions, commit 050
the choices, then test on unseen grades. Second, 051
we ask which judge to choose when we know only 052
how often each pair will meet. We give a sharp an- 053
swer for four-way competition and measure what 054
is at stake in archived evaluations. Finally, we vary 055
the information given to a judge while leaving the 056
competing answers unchanged. On two question- 057
answering archives, supplying source text greatly 058
reduced the loss from expansion. A simple his- 059
torical correction also reduced it, at the cost of 060
relying on familiar generators. We report where 061
our forecasts succeeded and where the historical 062
leader alone remained hard to beat. 063
2 What does expanding a menu measure? 064
On a question i, each of n systems has supplied 065
one answer. Let Yis ∈ [0, 1] denote the recorded 066
grade for system s. A pointwise judge j assigns 067
score Zijs to that answer in isolation. When a set 068
M of systems is available we release the answer 069
with the highest score in M. Write Rij(M) for its 070
system. Our main studies break ties by historical 071
priority, fixed before assessment. For a tie lottery 072
the formulas below also apply after averaging over 073
random priority orders. This gives a total order for 074
each judge on each question. 075
For a distribution d on nonempty sets, indepen- 076
dent of the question, define 077
Vj(d) = Ei,M∼d Yi,Rij(M). (1) 078
We also write Vj(M) for a single menu. Coverage 079
is the same expectation with maxs∈M Yis in place 080
1
1 4 8 12 16 20
Candidates in historical order
65%
75%
85%
95%
Any accepted answer
92.6
Judge + system offsets
75.7
Raw judge
64.6
−30 −20 −10 0 +10
Change in acceptance (points)
Five tasks −8.98
BBH
KOR-Bench
FinQA
MedQA
Knights & Knaves
HumanEval
MBPP
a Answers accepted across five tasks b What changes from four to twenty?
Figure 1: Adding answers in order of historical performance. a On five tasks, more questions have at least one
answer the benchmark accepts. The fraction of selected answers it accepts falls. A historical adjustment to each
system’s score removes much of the loss. Symbols mark four and twenty candidates. b Change from four to twenty
for the unadjusted judge. Bars show paired 95% intervals over linked questions. The two tasks below the line expose
unit tests and are reported separately.
of the selected grade, for binary grades. We keep
081
a single generated answer per system fixed across
082
menus, including failures. Our target is conditional
083
on the systems and their response process in the
084
archive.
085
Uniform competitors. If the k systems are sam-
086
pled uniformly without replacement, the probabil-
087
ity of choosing global rank r on a question is
088
pk(r) =
(︃
n − r
k − 1
)︃/︂(︃
n
k
)︃
. (2)
089
The other k − 1 members must rank below it. This
090
familiar counting argument lets us average exactly
091
over all possible groups with no new model calls.
092
Only the grades in ranked order enter the value.
093
A ranking evaluation that keeps even the entire
094
curve for k = 1, . . . , n can therefore discard the
095
identities that drive selection in restricted groups.
096
Historical competitors. Let Mk be the k systems
097
with highest mean grade on a disjoint historical
098
subset of questions. The order is the same on every
099
new question. Fix k < ℓ, and on each item let s
100
win in Mk and t win among the entrants Mℓ \ Mk.
101
Omitting subscripts for clarity, we have
102
Vj(Mℓ) − Vj(Mk) = E
[︁
1{Zt > Zs}(Yt − Ys)
]︁
.
(3)
103
A tie leaves the incumbent in place. For binary
104
grades, the gain is the frequency of replacing a re-
105
jected answer with an accepted one, less the reverse
106
frequency. Gains can come from new coverage or 107
from repairing a bad choice where the smaller set 108
already contained an accepted answer. Changes in 109
identity, in grade and in average utility can be very 110
different in size. 111
What an intervention costs. We charge the same 112
bank of generated answers to the alternatives com- 113
pared on each question. Deploying a fixed judge on 114
k of them needs k scalar scores, while deploying 115
the historical leader alone needs none. Evaluat- 116
ing all widths or integrating Eq. 2 needs at most n 117
scores per judge. The number of menus need not 118
increase inference cost. We report separate train- 119
ing and scoring costs in Appendix A. Reranking 120
slates jointly, generating new answers and balanc- 121
ing the cost of different generators would require 122
other experiments. 123
3 Should we admit sixteen challengers? 124
Design. We used two tasks from LLMRouter- 125
Bench, translation evaluations and multilingual re- 126
sponse ratings for development. We then specified 127
an expansion test on seven additional tasks in LLM- 128
RouterBench (Li et al., 2026; NPULH, 2026). The 129
same twenty generators appear on each task. The 130
primary mean gives one fifth each to Big-Bench 131
Hard (BBH), KOR-Bench, FinQA, MedQA and 132
Knights and Knaves. We separated HumanEval 133
and MBPP because the prompts expose tests used 134
in grading. We use the archive’s binary acceptance 135
for one recorded response per system per question. 136
2
The archive can reward formatting or an evaluator
137
error. We return to both risks below.
138
For each task separately, historical questions pro-
139
vide a grade for every candidate. We choose one of
140
four reward models by agreement on all historical
141
pairs. Following Deutsch et al. (2023), we allow
142
each judge a threshold for declaring near scores
143
tied, chosen to maximize exact agreement on the
144
three possible relations. We then use the chosen
145
judge’s raw scores at all widths. The agreement
146
threshold never changes a selection. We compare
147
releasing the historical leader (H), judging the four
148
historical leaders (S) and judging all twenty (A).
149
We froze inclusion, metrics and decision crite-
150
ria before fitting, then saved forecasts and hashes
151
of future choices before using assessment grades.
152
This tests generalization to additional questions
153
and tasks with overlapping systems. The historical
154
strength of a generator need only be informative
155
within its task. We make no claim that a judge
156
never saw these public questions in training.
157
Uncertainty. We give equal weight to linked
158
question groups and equal weight to questions
159
within each group. All policies on a question use
160
exactly the same candidates when the menus agree.
161
Our descriptive 95% intervals use 16,384 sets of in-
162
dependent exponential weights, normalized within
163
task, shared over policies and across linked ques-
164
tions. They condition on each task, roster, set of
165
historical decisions and judge run. The five tasks
166
are fixed. Differences and intervals are in percent-
167
age points.
168
Prediction and outcome. Our primary predic-
169
tion was that S would beat both A and H. We re-
170
quired positive one-sided 95% lower limits for both
171
differences. We estimated a detectable improve-
172
ment of approximately 2.3 points in each contrast
173
using historical paired variances (Appendix A).
174
That prediction failed (Table 1). Restricting
175
competition to four improved acceptance over all
176
twenty by 8.98 [7.40, 10.56]. The gain was posi-
177
tive on each task. Yet the historical leader alone
178
achieved 76.19%, beating the four by 2.58 [1.02,
179
4.12]. The two one-sided limits for S − A and
180
S − H were +7.67 and −3.89. The latter conclu-
181
sion is sensitive to one task. Omitting Knights and
182
Knaves leaves the four ahead of the single system
183
by 0.36 points on average.
184
A different starting point reverses the answer.
185
Instead of the four leaders, draw four systems uni-
186
Task H S A Pred. Obs.
BBH 89.84 91.09 82.17 −5.39 −8.91
KOR 58.41 60.19 36.84 −20.35 −23.35
FinQA 73.99 73.99 68.72 −5.01 −5.27
MedQA 80.00 78.41 77.14 −2.64 −1.27
K&K 78.73 64.36 58.29 −6.80 −6.08
Mean 76.19 73.61 64.63 −8.04 −8.98
HumanEval 74.71 75.86 67.82 −23.38 −8.05
MBPP 77.22 72.89 60.13 −14.34 −12.76
Table 1: Recorded acceptance by task. The last two
columns compare judging all twenty to judging the his-
torical four. The forecast uses held-out folds of histori-
cal questions. The mean excludes the last two controls.
formly. Integrating Eq. 2 gives 58.26% acceptance. 187
Expanding to all twenty gains 6.37 [5.11, 7.61] 188
points. The two evaluations of expansion differ by 189
15.35 [14.11, 16.57] points. Even always including 190
the best historical system with three random part- 191
ners gives only 61.50%. Exact score ties favor the 192
stronger historical answer throughout. 193
Where the gain went. The fraction of questions 194
with any accepted answer rose from 88.07% to 195
92.60%. Per hundred questions, the judge used 196
an entrant 64.53 times. It found 1.00 of the 4.53 197
newly available successes. It also repaired 3.40 198
prior errors on questions where one of the four an- 199
swers already passed. These 4.40 improvements 200
fell short of 13.38 previously accepted choices dis- 201
placed by rejected answers. The remaining changes 202
preserved the grade. This accounting uses the same 203
denominator for all terms in Eq. 3. 204
Can history forecast the damage? We parti- 205
tioned the historical groups into five folds. For 206
each fold, we refit the order and chose the judge 207
on the other four, then applied the three policies to 208
that fold. The weighted average forecast a loss on 209
expansion in all five tasks, with a mean absolute 210
error of 1.78 points. The simpler in-sample esti- 211
mate also got all five directions right and missed 212
by 1.89 points. For S − H the fold forecast got 213
just two of four nonzero directions right. Selecting 214
among H, S, A by that forecast chose H through- 215
out. The result supports a warning about challenger 216
admission. It provides little evidence for using the 217
forecast to choose a different width on each task. 218
Can an adjustment make expansion worth- 219
while? We tried to preserve useful question-level 220
evidence while accounting for systematic differ- 221
3
ences between generators. Write Ȳs and Z̄s for
222
historical mean grades and scores of generator s.
223
Rank candidates using
224
ˆ︁
Yis = Ȳs + β(Zis − Z̄s). (4)
225
Fit a common nonnegative slope by weighted least
226
squares after removing question and generator
227
means from both grades and scores. A slope of
228
zero trusts the historical order alone. A positive
229
slope amounts to adding a constant per generator,
230
with the same number of judge calls. We fit the ad-
231
justment once on history and use it at every width.
232
All four individual unadjusted judges declined
233
on the five-task mean. Even choosing the best
234
raw judge for all twenty in hindsight separately on
235
each task gave 65.53%. The adjusted rule achieved
236
75.72% with twenty. Its loss relative to its own
237
four-candidate score was 0.68 [0.11, 1.27]. This
238
shows how much of the decline can be prevented
239
with historical information. The resulting policy
240
still trailed H.
241
Sensitivity to grading. The design flagged KOR-
242
Bench and FinQA in advance. On the three remain-
243
ing tasks the advantage of S over A was 5.42 [3.48,
244
7.44]. In a later check we held decisions fixed
245
and compared marked final answers with released
246
targets where conservative text matching was pos-
247
sible. Of 24,260 slots on the two flagged tasks, we
248
checked 6,054 and disputed 304. Arbitrary changes
249
to just those disputed grades leave the five-task ad-
250
vantage between 8.23 and 9.71. Allowing changes
251
throughout a broader set with suspect parser sig-
252
natures gives [−1.24, 19.02]. These are sensitivity
253
ranges. Neither the text check nor the archived bit
254
establishes semantic correctness (Appendix A).
255
4 If every pair meets equally often
256
Changing the first four changes how often each
257
system is available. We next hold the menu size and
258
the availability of each system fixed. How much
259
can still depend on which systems appear together?
260
We first study the cost of the missing information,
261
then ask whether a historical evaluation can exploit
262
it.
263
Pair balance. Consider sixteen systems. In five
264
rounds, partition them into four groups of four per
265
round so that every pair meets once. A deployment
266
draws uniformly from these twenty groups. It uses
267
the same judge across groups. For each question
268
we can evaluate the deployment exactly by scor- 269
ing sixteen answers once per judge. Each answer 270
competes in five groups. Every possible pairwise 271
comparison between scores occurs in exactly one 272
group. The only freedom is in the grouping. 273
A sharp limit. Let D include every distribution 274
on quartets of the sixteen names in which each pair 275
appears with probability 1/20. For J judges, let 276
R = min
π∈∆J
max
d∈D
{︄
max
j
Vj(d) −
∑︂
c
πcVc(d)
}︄
.
(5) 277
Here π chooses a judge independently of the group. 278
Both sides know the question population and all 279
judge performance on it. The comparator addition- 280
ally knows the distribution of groups. Neither sees 281
the realized group when choosing a judge. Thus R 282
measures the cost of incomplete information about 283
availability in the absence of estimation error. 284
Theorem 1. For every field of J pointwise judges 285
on sixteen systems, 286
R ≤ 1
4(1 − 1/J). 287
Equality is attainable for each J ≤ 7 using binary 288
grades and five-round schedules. All judges can 289
agree in utility under uniform sampling at every 290
width. For J ≤ 4 they can also have identical 291
decision and grade histograms on every named 292
pair. 293
Proof. A given name appears with probability 294
5/20, by summing its fifteen pair exposures and 295
dividing by three. For a fixed question, a judge 296
selects the answer at global rank r with probability 297
at least (6 − r)/20 for r ≤ 5. At most (r − 1)/20 298
of its availability is lost to higher-ranked answers. 299
These five guarantees sum to 3/4. Only a quarter 300
of the probability can move, so each judge’s utility 301
has range at most 1/4. 302
For completeness, consider a mixture of sched- 303
ule and comparator choices that maximizes the 304
advantage against the best fixed judge. This gives 305
Eq. 5 by minimax on the vertices of a finite poly- 306
tope. Let p denote the marginal probabilities of 307
the comparator judges. Compare to drawing inde- 308
pendently from p. Judge j gains at most its range 309
times pj(1 − pj), by comparing its expected utility 310
when recommended to that when another is recom- 311
mended. Summing gives (1 −
∑︁
j p2
j )/4, proving 312
the bound. This step is an interval decision argu- 313
ment (Stoye, 2007). The issue is whether such 314
4
a Assign names to slots b Judge A’s picks c Successes in 20 groups
Layout A
0 1 2 3
4 5 7 6
b 8 9 a
c d e f
A 19
Layout B
0 1 4 8
2 5 9 6
b 3 7 a
c d e f B 14
1 2 3 4 5 Σ
Judge A ranks 0–3 first, then
the failures c–f, then 4–b.
4 groups × 5 rounds
accepted rejected
A
A 19
B 14
C 14
D 14
B
14
19
14
14
C
14
14
19
14
D
14
14
14
19
Judge
Layout
Every pair meets once.
Figure 2: A sharp example. a Two permutations of the same sixteen candidate answers. Each row is a group in the
first round. Each remaining round uses four groups that take one name from each row. b Each dot is one group.
Judge A makes one error in layout A and six in layout B. c Four judges and four layouts attain the maximum
possible regret. Every judge has the same grade at every global rank. On every layout, 19 of 20 groups contain at
least one accepted answer.
adverse states can coexist under the same rankings,
315
grades and pair exposures.
316
Figure 2 gives four such states. In its own layout
317
a judge’s four favorite answers occupy one row.
318
On every other layout they lie on three rows with
319
no three in a group. Each judge ranks the four
320
failures next and all remaining successes last. On
321
its own layout it succeeds on all groups except the
322
failure row. On any other, its four favorites reach
323
4·5−
(︁4
2
)︁
= 14 groups. Every other group contains
324
a failure. Thus each layout gives its own judge
325
19/20 and every other judge 14/20. An adversary
326
can use the layout of a least probable judge in π.
327
Appendix B gives the layouts, the generalization to
328
seven and the histogram proof. □
329
What transfers? The bound for four judges is
330
18.75 points. To look for a practical instance, we
331
studied 30 panels from three sources, giving each
332
source equal weight. The panels include four trans-
333
lation directions, 24 multilingual response and sum-
334
mary panels and the two LLMRouterBench devel-
335
opment tasks. We took the top sixteen systems on
336
history in each panel. Results here are exploratory.
337
They use interval-scaled ratings and binary accep-
338
tance on a common 100-point scale (Appendix D).
339
On history we searched permutations of the six-
340
teen names to produce two schedules under which
341
swapping the judges selected for them would be
342
costly. On each schedule we selected the judge
343
with highest historical grade. We froze the layouts
344
and the two judges before evaluating these choices
345
on the remaining items. Both layouts were always
346
evaluated on the same questions. The search used
347
already inspected panels and deliberately targeted
348
large differences.
349
The two historical recommendations differed on 350
29 of 30 panels. Over equally weighted layouts, 351
matching each judge to its own schedule instead 352
of swapping the two changed the chosen system 353
32.35% of the time, and the grade 18.29%. Gains 354
of 2.22 points and losses of 2.21 left a net +0.01 355
[−0.05, 0.07]. Matching trailed the best single 356
judge in hindsight per panel by 0.42 points. Even 357
a positive result against swapping can exaggerate 358
the benefit of knowing the schedule. Either of the 359
two judges can be used throughout. Their aver- 360
age as fixed choices equals the midpoint between 361
matching and swapping, so the advantage over the 362
best fixed judge is at most half the advantage over 363
swapping. 364
Ordinary variation. We also randomized the 365
evaluation schedule and held deployment fixed at 366
uniform quartets. For a fixed historical order and 367
roster, one random layout shared across questions 368
changed the historical choice relative to Eq. 2 in 369
19.60% of trials. Its mean held-out cost was 0.04 370
points. Independently redrawing the layout per 371
question gave 20.09% and 0.04 points. Reweight- 372
ing historical question groups with exact integra- 373
tion gave 32.01% and 0.11 points. This isolates 374
uncertainty in judge choice, keeping generator or- 375
der fixed (2,048 replicates). In these panels, inte- 376
grating over layouts is cheap and prevents a source 377
of switches. The much larger stakes in Figure 1 378
arise when the evaluation changes who is likely to 379
compete. 380
5
1 4 10 15 20 25 31
Candidates in historical order
15%
20%
25%
30%
35%
40%
45%
First match
True passage
Question only
Other passage
−25 −20 −15 −10 −5 0 5
Acceptance change (points)
Closed answers
Open answers
Question −11.82
Other passage −15.76
True passage +1.75
First match +2.73
Question −23.03
True passage −13.11
a Closed-book answers, fixed at generation b Effect of expanding from four to 31
Figure 3: Natural Questions. a Acceptance by the number of systems admitted, with the same closed-book answers
and grades throughout. The three direct judges receive the question alone, the question with its annotated passage,
or the question with another item’s passage. First match takes the highest-priority answer found in the annotated
passage, falling back to the historical leader. b Paired changes with 95% intervals. The last two rows use different
answers, generated with passage prompts.
5 What if the judge has evidence?
381
Would a more informative evaluation input make
382
admitting the challengers worthwhile? We tested
383
this on 1,000 Natural Questions items with 31 sys-
384
tems each in HELM Lite v1.0.0 (Kwiatkowski
385
et al., 2019; Liang et al., 2023). HELM records
386
answers both to the question alone and to a prompt
387
including its annotated passage. This lets us vary
388
the judge’s information while holding fixed every
389
answer from the first run. The passage comes from
390
the benchmark. A real retriever would have to find
391
that information.
392
We used 330 linked groups for history and 660
393
for assessment. We checked all score banks be-
394
fore fitting, then saved the historical order, judges,
395
predictions and hashes of their choices before read-
396
ing assessment grades. Success is the archived
397
quasi-exact match. Correct paraphrases may fail
398
and string matches can pass for the wrong reason.
399
Our two primary tests each required two positive
400
one-sided 97.5% lower limits.
401
Replication. With the question alone the his-
402
torical pair rule gave an advantage of 15.76
403
[12.82,18.89] points to the four leaders over all
404
31. Its forecast was 13.48. The four again failed to
405
beat the single leader (−0.91 [−3.42, 1.51]). Here
406
the historical metric could reach 83.84% agreement
407
by declaring every pair tied. All four reward mod-
408
els attained that optimum, so the registered priority
409
decided which to use. Every individual reward
410
model lost at least ten points on expansion. Even 411
expanding a random four hurt the selected judge 412
on this task. 413
Intervention. For a direct test of factual judg- 414
ing we used three instruction models, Qwen3-14B, 415
Mistral Small 24B and Olmo 3.1 32B. Each scored 416
answers separately by the log odds of a positive 417
correctness verdict. We averaged the grades of 418
their choices, giving each model equal weight. We 419
supplied the question alone (Q), or added the anno- 420
tated passage (E) or a passage from another ques- 421
tion (W). 422
Write D for the effect of expanding from four to 423
31. We predicted both DE − DQ > 0 and DE > 424
0. On historical folds the estimates were +16.11 425
and +5.40. Figure 3 shows the assessment. The 426
passage raised full-pool acceptance by 21.83 points 427
and four-way acceptance by 8.26. The difference 428
was +13.57 [11.09,16.16]. This interaction was 429
positive for all three judges. It remained large under 430
historical refits (Appendix E). 431
Yet the actual effect of expanding with evidence 432
was +1.75 [−0.48, 4.10]. Our second test there- 433
fore failed. The interval permits a small cost as 434
well as a useful gain. A different item’s passage 435
gave DW = −15.76. The contrast DE − DW 436
was +17.51 [14.83,20.17] when linking questions 437
sharing a passage through swaps. This control is 438
descriptive under the testing sequence. 439
6
How much does a string match buy? We tested
440
two simple policies that use the annotated passage.
441
Giving priority to answers it contains and using
442
the question-only score within each class reached
443
40.34% with 31 answers. The direct judges given
444
the passage reached 39.83%, a difference of −0.51
445
[−3.06, 2.05] relative to that rule. Giving prior-
446
ity to the first historical system whose answer oc-
447
curred in the passage reached 41.97% and gained
448
2.73 [1.19,4.42] points on expansion. These ex-
449
ploratory controls caution against attributing the
450
large interaction to reasoning over evidence.
451
Using history and evidence together. As a sec-
452
ondary comparison we fitted Eq. 4 separately for
453
each direct judge and information condition. Ad-
454
justed expansion still cost 3.69 [2.63,4.86] points
455
with the question alone. With evidence it gained
456
2.51 [0.46,4.65], reaching 40.99% at full width.
457
The first-match rule required no model scores and
458
remained competitive.
459
When generators had the passage. For
460
HELM’s passage-prompted answers we re-
461
estimated the historical order. Even with evidence
462
the direct judges lost 13.11 points on expansion.
463
A simple vote restricted to answers found in the
464
passage, falling back to the unrestricted vote,
465
achieved 71.11% with four and 65.35% with 31.
466
Both beat the direct judges with evidence at the
467
corresponding widths. The two prompt modes
468
change the answers, with possible differences in
469
truncation and generation settings. Only judge-side
470
contrasts within a bank keep the candidates fixed.
471
5.1 Does this hold with human annotations?
472
The lexical control raises the possibility that the
473
interaction depends on a short reference string. We
474
specified an external exploratory test on RAGTruth
475
QA (Niu et al., 2024). Each question has three
476
passages and six recorded answers generated with
477
access to them. We froze this design before ex-
478
amining numerical Natural Questions outcomes.
479
The same direct judges now assess passage support.
480
When the passage is unavailable they must estimate
481
whether the answer would be supported. This is a
482
deliberately difficult baseline.
483
An answer passes if nonblank, labeled good and
484
free of annotated hallucination spans. Even true
485
facts can be marked if the passage does not support
486
them. Incomplete answers and appropriate absten-
487
tions can pass. This measures recorded grounding
488
defects. It does not measure comprehensive an- 489
swer quality. We used 330 questions for historical 490
selection and 659 for assessment. 491
The historical forecast for the effect of evi- 492
dence on expansion was +10.59 points. In as- 493
sessment, expanding from four to six cost 12.93 494
[10.74,15.20] points with the question alone and 495
0.82 [0.17,1.49] with evidence. The change was 496
+12.11 [9.86,14.43]. All three judges showed this 497
pattern of smaller losses or improvement with evi- 498
dence. The interaction was +12.52 if standardized 499
abstentions always failed and +11.01 when allow- 500
ing spans marked as implicitly true. The full six 501
with evidence passed 91.35% of the time. The 502
historical leader alone reached 92.93%. 503
Historical adjustment largely removed the inter- 504
action. Under a generator correction the change 505
from four to six was below 0.06 points in mag- 506
nitude in both conditions. Thus the large effect 507
describes the vulnerability of raw scores to admit- 508
ting weaker candidates. A useful judge must still 509
improve on inexpensive ways of favoring stronger 510
generators. 511
6 Related work 512
Size and composition. A rising oracle and a 513
falling selection rate can occur under reward 514
overoptimization (Gao et al., 2023; Ma et al., 2026) 515
and deeper retrieval reranking (Jacob et al., 2025; 516
Huo et al., 2026). In ensembles, Grappy et al. 517
(2012) study adding a weaker QA system, and Mar- 518
janovic et al. (2026) already vary accuracy-ordered 519
prefixes with a tournament judge. Our interest is in 520
a narrower comparison. We hold every incumbent 521
score fixed, forecast the effect on new questions 522
and measure how the starting roster and the judge’s 523
information change the answer. 524
What the evaluation observes. Pair agreement 525
can leave uncertainty about selection quality (Vi- 526
ola, 2026). Balanced blocks and schedules have 527
been used in reranking (Dedov, 2025; Clavié et al., 528
2026), and pair summaries need not determine po- 529
sitional outcomes (Saari and McIntee, 2013). In 530
Theorem 1 the analyst can have even the full rank- 531
ings and grades. What is missing is a distribution 532
over competing groups. For observed groups, Per- 533
rella et al. (2024) evaluate the human quality of 534
selected translations. We separately test choosing 535
a judge on actual three-way translation displays 536
(Appendix D.1). 537
7
Evidence. Retrieval and tools can improve veri-
538
fication and best-of-N selection (Yun et al., 2025;
539
Zhang et al., 2026a; Badshah et al., 2026). Answer
540
agreement and lexical support are strong alterna-
541
tives (Burger and Henderson, 2003; Zhang et al.,
542
2026b). We cross evidence with admission of his-
543
torically weaker systems while keeping each sub-
544
mitted answer fixed. The intervention improves ac-
545
ceptance at both widths, but by different amounts.
546
7 Conclusion
547
Evaluate expansion from the set of systems already
548
in use. Hold incumbent scores fixed if the question
549
concerns displacement, and evaluate the single his-
550
torical winner as well. For each new pool, replay
551
the decision on the same questions with and with-
552
out the entrants. Report corrections and displace-
553
ments separately. If grades are expensive, items
554
where both choices coincide contribute exactly zero
555
to the paired difference. One can grade a random
556
sample of changes and weight the mean difference
557
by the known fraction that changed. This saving
558
requires stable grades for the same answer across
559
groups.
560
In our data, matching the initial set and the in-
561
formation given to the judge mattered much more
562
than matching a particular grouping with the same
563
pair frequencies.
564
Limitations
565
Historical decisions require grades for the same
566
named systems. New providers, cost constraints
567
and shifts in response quality can change them. The
568
public archives allow overlap with model training.
569
We did not sample new completions or vary the
570
wording of the verdict prompt. Our comparisons
571
hold the generation bill fixed and count scoring
572
calls. A long evidence prompt costs more per call.
573
Archived metrics can be wrong, especially with
574
terse reference answers (Kamalloo et al., 2023).
575
The true passage can contain the reference span.
576
Gains against string-based grades may reward copy-
577
ing and answer format. The human screens have
578
their own assignment and scale limitations. We
579
condition on fixed tasks and model runs. The ex-
580
ploratory stress tests reuse outcomes and allow
581
many contrasts. The primary failures limit claims
582
about improving on one system or profiting from
583
more candidates.
584
Ethical considerations 585
Evaluations can reward an answer that would mis- 586
lead a user. We report historical benchmark out- 587
comes and make no recommendation to deploy a 588
selector for medical or financial advice. We retain 589
raw generations and annotations locally and report 590
aggregate results. We rely on prior annotation work 591
and cannot independently assess its conditions. 592
References 593
Sher Badshah, Ali Emami, and Hassan Sajjad. 2026. 594
SAGE: A search-AuGmented evaluation of large lan- 595
guage models on free-form QA. In Proceedings 596
of the 64th Annual Meeting of the Association for 597
Computational Linguistics (Volume 1: Long Papers), 598
pages 1466–1491, San Diego, California, United 599
States. Association for Computational Linguistics. 600
John Burger and John Henderson. 2003. Exploiting 601
diversity for answering questions. In Companion 602
Volume of the Proceedings of HLT-NAACL 2003 - 603
Short Papers, pages 10–12. 604
Zhiyu Chen, Wenhu Chen, Charese Smiley, Sameena 605
Shah, Iana Borova, Dylan Langdon, Reema Moussa, 606
Matt Beane, Ting-Hao Huang, Bryan Routledge, and 607
William Yang Wang. 2021. FinQA: A dataset of nu- 608
merical reasoning over financial data. In Proceedings 609
of the 2021 Conference on Empirical Methods in Nat- 610
ural Language Processing, pages 3697–3711, Online 611
and Punta Cana, Dominican Republic. Association 612
for Computational Linguistics. 613
Benjamin Clavié, Herumb Shandilya, Hanna Lichten- 614
berg, Aamir Shakir, and Makoto P. Kato. 2026. Deal 615
with it: On better schedules for listwise reranking. 616
arXiv:2611.22392. 617
Evgeny Dedov. 2025. JointRank: Rank large set with 618
single pass. In Proceedings of the 2025 International 619
ACM SIGIR Conference on Innovative Concepts and 620
Theories in Information Retrieval. 621
Daniel Deutsch, George Foster, and Markus Freitag. 622
2023. Ties matter: Meta-evaluating modern metrics 623
with pairwise accuracy and tie calibration. In Pro- 624
ceedings of the 2023 Conference on Empirical Meth- 625
ods in Natural Language Processing, pages 12914– 626
12929, Singapore. Association for Computational 627
Linguistics. 628
Colten DiIanni and Daniel Deutsch. 2025. Don’t sweat 629
the small stuff: Segment-level meta-evaluation based 630
on pairwise difference correlation. In Proceedings 631
of the 2025 Conference on Empirical Methods in 632
Natural Language Processing, pages 25062–25070, 633
Suzhou, China. Association for Computational Lin- 634
guistics. 635
Leo Gao, John Schulman, and Jacob Hilton. 2023. Scal- 636
ing laws for reward model overoptimization. In Pro- 637
ceedings of the 40th International Conference on 638
8
Machine Learning, volume 202 of Proceedings of
639
Machine Learning Research, pages 10835–10866.
640
PMLR.
641
Arnaud Grappy, Brigitte Grau, and Sophie Rosset. 2012.
642
Methods combination and ML-based re-ranking of
643
multiple hypothesis for question-answering systems.
644
In Proceedings of the Workshop on Innovative Hy-
645
brid Approaches to the Processing of Textual Data,
646
pages 87–96, Avignon, France. Association for Com-
647
putational Linguistics.
648
Siqing Huo, Andrew Parry, Debasis Ganguly, and
649
Charles L. A. Clarke. 2026. Optimal re-ranking
650
depth. In Proceedings of the 49th International ACM
651
SIGIR Conference on Research and Development in
652
Information Retrieval, pages 3799–3804.
653
Mathew Jacob, Erik Lindgren, Matei Zaharia, Michael
654
Carbin, Omar Khattab, and Andrew Drozdov. 2025.
655
Drowning in documents: Consequences of scaling
656
reranker inference. In ReNeuIR Workshop at SIGIR
657
2025.
658
Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia
659
Yan, Tianjun Zhang, Sida Wang, Armando Solar-
660
Lezama, Koushik Sen, and Ion Stoica. 2025. Live-
661
CodeBench: Holistic and Contamination Free Eval-
662
uation of Large Language Models for Code. In
663
The Thirteenth International Conference on Learning
664
Representations.
665
Dongfu Jiang, Xiang Ren, and Bill Yuchen Lin. 2023.
666
LLM-blender: Ensembling large language models
667
with pairwise ranking and generative fusion. In Pro-
668
ceedings of the 61st Annual Meeting of the Associa-
669
tion for Computational Linguistics (Volume 1: Long
670
Papers), pages 14165–14178. Association for Com-
671
putational Linguistics.
672
Di Jin, Eileen Pan, Nassim Oufattole, Wei-Hung Weng,
673
Hanyi Fang, and Peter Szolovits. 2021. What disease
674
does this patient have? a large-scale open domain
675
question answering dataset from medical exams. Ap-
676
plied Sciences, 11(14):6421.
677
Ehsan Kamalloo, Nouha Dziri, Charles Clarke, and
678
Davood Rafiei. 2023. Evaluating open-domain ques-
679
tion answering in the era of large language models.
680
In Proceedings of the 61st Annual Meeting of the
681
Association for Computational Linguistics (Volume
682
1: Long Papers), pages 5591–5606, Toronto, Canada.
683
Association for Computational Linguistics.
684
Tom Kocmi, Sweta Agrawal, Ekaterina Artemova, Eleft-
685
herios Avramidis, Eleftheria Briakou, Pinzhen Chen,
686
Marzieh Fadaee, Markus Freitag, Roman Grund-
687
kiewicz, Yupeng Hou, Philipp Koehn, Julia Kreutzer,
688
Saab Mansour, Stefano Perrella, Lorenzo Proietti,
689
Parker Riley, Eduardo Sánchez, Patricia Schmidtova,
690
Mariya Shmatova, and Vilém Zouhar. 2025. Findings
691
of the WMT25 multilingual instruction shared task:
692
Persistent hurdles in reasoning, generation, and eval-
693
uation. In Proceedings of the Tenth Conference on
694
Machine Translation, pages 414–435, Suzhou, China.
695
Association for Computational Linguistics.
696
Tom Kocmi, Ekaterina Artemova, Eleftherios 697
Avramidis, Rachel Bawden, Ondřej Bojar, Sergey 698
Dukanov, Anton Dvorkovich, Mark Fishel, Markus 699
Freitag, Samuel Frontull, Thamme Gowda, Roman 700
Grundkiewicz, Barry Haddow, Stan Kharevich, 701
Philipp Koehn, Zheng Li, Jean Maillard, Christof 702
Monz, Alexander Murauski, and 12 others. 2026. 703
Findings of the WMT26 general machine translation 704
shared task: Contrastive dynamic human evaluation 705
at scale. In Proceedings of the Eleventh Conference 706
on Machine Translation, pages 873–923. Association 707
for Computational Linguistics. 708
Tom Kwiatkowski, Jennimaria Palomaki, Olivia Red- 709
field, Michael Collins, Ankur Parikh, Chris Alberti, 710
Danielle Epstein, Illia Polosukhin, Jacob Devlin, Ken- 711
ton Lee, Kristina Toutanova, Llion Jones, Matthew 712
Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob 713
Uszkoreit, Quoc Le, and Slav Petrov. 2019. Natu- 714
ral questions: A benchmark for question answering 715
research. Transactions of the Association for Compu- 716
tational Linguistics, 7:452–466. 717
Alon Lavie, Greg Hanneman, Stefano Perrella, 718
Shuoyang Ding, Eleftherios Avramidis, Lorenzo Proi- 719
etti, Chi-Kiu Lo, Ammon Shurtz, Chrysoula Zerva, 720
Archchana Sindhujan, Vilem Zouhar, Diptesh Kano- 721
jia, Frederic Blain, Brian Thompson, Giorgos Fi- 722
landrianos, Orfeas Menis Mastromichalakis, Tom 723
Kocmi, and Pranav Gupta. 2026. Findings of the 724
WMT26 shared task on automated translation qual- 725
ity evaluation systems: Compact open models are 726
competitive quality evaluators. In Proceedings of the 727
Eleventh Conference on Machine Translation, pages 728
924–1023, Budapest, Hungary. Association for Com- 729
putational Linguistics. 730
Hao Li, Yiqun Zhang, Zhaoyan Guo, Chenxu Wang, 731
Shengji Tang, Qiaosheng Zhang, Yang Chen, Biqing 732
Qi, Peng Ye, Lei Bai, Zhen Wang, and Shuyue Hu. 733
2026. LLMRouterBench: A massive benchmark and 734
unified framework for LLM routing. In Findings of 735
the Association for Computational Linguistics: ACL 736
2026, pages 37733–37754, San Diego, California, 737
United States. Association for Computational Lin- 738
guistics. 739
Percy Liang, Yifan Mai, Josselin Somerville, Farzaan 740
Kaiyom, Tony Lee, and Rishi Bommasani. 2023. 741
HELM Lite: Lightweight and broad capabilities eval- 742
uation. Stanford Center for Research on Foundation 743
Models. 744
Kaijing Ma, Xeron Du, Yunran Wang, Haoran Zhang, 745
Zhoufutu Wen, Xingwei Qu, Jian Yang, Jiaheng 746
Liu, Minghao Liu, Xiang Yue, Wenhao Huang, and 747
Ge Zhang. 2025. KOR-Bench: Benchmarking Lan- 748
guage Models on Knowledge-Orthogonal Reasoning 749
Tasks. In The Thirteenth International Conference 750
on Learning Representations. 751
Qianli Ma, Zhiqing Tang, Fanshuai Meng, Zhi Yao, 752
Hanshuai Cui, and Weijia Jia. 2026. Correct but uns- 753
electable: The hidden interface tax in multi-candidate 754
reasoning. In Advances in Neural Information Pro- 755
cessing Systems. 756
9
Sara Vera Marjanovic, Jiacheng Xu, Aleksandr Laptev,
757
Grigor Nalbandyan, Erik Arakelyan, and Evelina
758
Bakhturina. 2026. Mo’ models, mo’ problems:
759
How to best select model pools when designing
760
multi-agent systems. In Proceedings of the Second
761
Workshop for REsearch on Agent Language Mod-
762
els (REALM 2026), pages 484–507. Association for
763
Computational Linguistics.
764
Cheng Niu, Yuanhao Wu, Juno Zhu, Siliang Xu,
765
KaShun Shum, Randy Zhong, Juntong Song, and
766
Tong Zhang. 2024. RAGTruth: A hallucination cor-
767
pus for developing trustworthy retrieval-augmented
768
language models. In Proceedings of the 62nd An-
769
nual Meeting of the Association for Computational
770
Linguistics (Volume 1: Long Papers), pages 10862–
771
10878, Bangkok, Thailand. Association for Compu-
772
tational Linguistics.
773
NPULH. 2026. LLMRouter-
774
Bench release archive. Revision
775
b95870f9e60c589e82f7972c91ffa8de9ca89f85.
776
Stefano Perrella, Lorenzo Proietti, Pere-Lluís
777
Huguet Cabot, Edoardo Barba, and Roberto Navigli.
778
2024. Beyond correlation: Interpretable evaluation
779
of machine translation metrics. In Proceedings of the
780
2024 Conference on Empirical Methods in Natural
781
Language Processing, pages 20689–20714, Miami,
782
Florida, USA. Association for Computational
783
Linguistics.
784
Donald G. Saari and Tomas J. McIntee. 2013. Con-
785
necting pairwise and positional election outcomes.
786
Mathematical Social Sciences, 66(2):140–151.
787
Jörg Stoye. 2007. Minimax regret treatment choice with
788
incomplete data and many treatments. Econometric
789
Theory, 23(1):190–199.
790
Mirac Suzgun, Nathan Scales, Nathanael Schärli, Se-
791
bastian Gehrmann, Yi Tay, Hyung Won Chung,
792
Aakanksha Chowdhery, Quoc Le, Ed Chi, Denny
793
Zhou, and Jason Wei. 2023. Challenging BIG-bench
794
tasks and whether chain-of-thought can solve them.
795
In Findings of the Association for Computational Lin-
796
guistics: ACL 2023, pages 13003–13051, Toronto,
797
Canada. Association for Computational Linguistics.
798
Michele Viola. 2026. Ninety-Six Percent Correct: What
799
an Evaluator’s Agreement with Reality Guarantees
800
About Decision Regret. arXiv:2611.41627.
801
Chulin Xie, Yangsibo Huang, Chiyuan Zhang, Da Yu,
802
Xinyun Chen, Bill Yuchen Lin, Bo Li, Badih Ghazi,
803
and Ravi Kumar. 2025. On memorization of large lan-
804
guage models in logical reasoning. In Proceedings
805
of the 14th International Joint Conference on Natu-
806
ral Language Processing and the 4th Conference of
807
the Asia-Pacific Chapter of the Association for Com-
808
putational Linguistics, pages 2742–2785, Mumbai,
809
India. The Asian Federation of Natural Language
810
Processing and The Association for Computational
811
Linguistics.
812
Jaehoon Yun, Jiwoong Sohn, Jungwoo Park, Hyunjae 813
Kim, Xiangru Tang, Daniel Shao, Yong Hoe Koo, 814
Ko Minhyeok, Qingyu Chen, Mark Gerstein, Michael 815
Moor, and Jaewoo Kang. 2025. Med-PRM: Medical 816
reasoning models with stepwise, guideline-verified 817
process rewards. In Proceedings of the 2025 Con- 818
ference on Empirical Methods in Natural Language 819
Processing, pages 16554–16571, Suzhou, China. As- 820
sociation for Computational Linguistics. 821
Jiazheng Zhang, Ziche Fu, Zhiheng Xi, Wenqing Jing, 822
Mingxu Chai, Wei He, Guoqiang Zhang, Chenghao 823
Fan, Chenxin An, Wenxiang Chen, Zhicheng Liu, 824
Haojie Pan, Dingwei Zhu, Tao Gui, Qi Zhang, and 825
Xuanjing Huang. 2026a. AgentV-RL: Scaling re- 826
ward modeling with agentic verifier. In Findings of 827
the Association for Computational Linguistics: ACL 828
2026, pages 23078–23100, San Diego, California, 829
United States. Association for Computational Lin- 830
guistics. 831
Yiyao Zhang, Diksha Goel, and Hussain Ahmad. 832
2026b. When the judge should not decide: Evidence- 833
locked, non-compensatory selection bounds LLM- 834
judge failure in reasoning pipelines. Preprint, 835
arXiv:2608.07813. 836
Vilém Zouhar, Roman Grundkiewicz, Sara Rajaee, 837
Parker Riley, Martin Popel, Rachel Bawden, Philipp 838
Koehn, Marine Carpuat, and Tom Kocmi. 2026. Con- 839
trastive ESA: Human evaluation of multiple transla- 840
tions at once. In Proceedings of the Eleventh Confer- 841
ence on Machine Translation, pages 860–872. Asso- 842
ciation for Computational Linguistics. 843
A Protocol and audit trail 844
Units and chronology. A panel fixes the task, 845
language if applicable, named generators, evalua- 846
tors, recorded responses and grade definition. His- 847
tory and assessment are disjoint internal partitions. 848
Calendar order is irrelevant. For exploratory anal- 849
yses we had already seen results on some of the 850
assessment partitions. For prospective analyses we 851
fixed the questions to be tested and saved the plans 852
before using the relevant assessment grades. We re- 853
tain the historical choices even when their forecasts 854
missed badly. These are analysis commitments on 855
public data. They do not establish lack of prior 856
exposure by models, data providers or analysts to 857
related outcomes. 858
The first 30 panels were used to develop compar- 859
isons involving generator identities. The schedule 860
search on those panels followed exploratory find- 861
ings. The next seven LLMRouterBench tasks were 862
selected separately. Historical forecasts, including 863
predictions of utility differences and fingerprints of 864
future choices, were saved before their assessments. 865
The paired Natural Questions design preceded anal- 866
ysis of its grades. We recorded its primary and 867
10
Task Hist. Eval. Rnd. C4 C20 Adj.
BBH 519 561 74.2 97.0 99.3 88.2
KOR 592 618 37.3 73.5 77.8 61.4
FinQA 569 569 68.0 79.3 88.0 71.0
MedQA 643 630 74.6 91.7 98.1 79.2
K&K 338 362 37.1 98.9 99.7 78.7
HumanEval 77 87 61.4 96.6 100.0 75.9
MBPP 495 474 57.8 88.0 93.5 78.2
Table 2: Historical and assessment groups. Rnd. in-
tegrates over four uniform candidates. C is percent
coverage, with subscripts giving width in historical or-
der. Adj. uses the adjusted judge with all twenty.
additional historical forecasts in separate revisions
868
before using the assessment annotations. Before
869
examining the Natural Questions assessment we
870
also specified a grounding study and a comparison
871
using 17 additional translation directions.
872
LLMRouterBench. We fixed the released pre-
873
dictions (NPULH, 2026). The main set comprises
874
BBH (Suzgun et al., 2023), KOR-Bench (Ma et al.,
875
2025), FinQA (Chen et al., 2021), MedQA (Jin
876
et al., 2021) and Knights and Knaves (Xie et al.,
877
2025). Two additional tasks with test exposure are
878
reported separately. We aligned the twenty shared
879
named generators and their item prompts, treating
880
a recorded failure as a response. We strip leading
881
and trailing whitespace and keep the portion after
882
the last closing thinking tag, if present. For the de-
883
velopment LiveCodeBench task we instead use the
884
released code extraction surrounded by a Python
885
code fence.
886
We group identical normalized original queries
887
before splitting. Each group receives a salted hash
888
with a fixed threshold at one half of its range. Use
889
the same split for every generator and judge. Ta-
890
ble 2 gives the group counts. For an equal-task
891
mean of paired differences we placed the same
892
multiplier on each occurrence of a linked unit, in-
893
cluding across tasks. For planning we estimated
894
variance from historical paired differences with the
895
frozen fit, using linked assessment counts and nor-
896
mal critical values. Targeting 90% power for each
897
one-sided test gives a joint target of at least 80% by
898
the union bound. The detectable effects were 2.31
899
and 2.26 points for S − A and S − H, respectively.
900
A variance shift could change this calculation.
901
Forecast and scoring. On each task the history
902
estimates grade and judge means with equal group
903
mass. A judge receives one comparison for every
904
unordered pair on each historical question. The 905
threshold maximizes weighted agreement of the 906
three relations, including human or automatic ties. 907
For binary grades all equally graded pairs are ties. 908
For scores the tie condition is an absolute differ- 909
ence at most the threshold. We search zero and the 910
distinct absolute gaps. Near numerical ties between 911
evaluators within 10−12 resolve by fixed judge or- 912
der. A threshold chosen for agreement has no role 913
in the released answer. For the cross-fit forecast, 914
each historical group is evaluated under the order 915
and judge estimated without its fold. These deci- 916
sions are distinct from the one fit on all of history 917
used at assessment. 918
Our reward judges, in priority order, are Sky- 919
work Reward V2 with Llama 3.2 1B, Qwen3 1.7B 920
and Qwen3 4B backbones, and the Tülu 3 Llama 921
3.1 8B reward model. We take each scalar at the 922
last actual token using the native chat template. 923
The archived prompts need not match the training 924
distribution of these models. 925
Grade checks. No graded program is executed in 926
our replay. The sensitivity analysis for KOR-Bench 927
and FinQA fixes the decision indices. It checks a 928
restricted, interpretable subset against the target 929
strings. On any set of flagged slots one can bound 930
the paired difference by assigning each disputed 931
grade either zero or one according to the sign of its 932
total coefficient in the contrast. The extrema are 933
exact for that set because the contrast is linear in 934
the grades. They do not allow the historical order or 935
judge to change. The broader range in Section 3 is 936
a warning that changes outside the restricted subset 937
can matter. Neither set is a validated detector of all 938
grading errors. 939
Scoring budget. Historical fitting requires the 940
aligned grade table and one score per generator 941
and candidate judge on each historical item. After 942
fitting, scoring a new item with the historical win- 943
ner needs no judge call. An adjusted or raw scalar 944
judge takes four scores for S and twenty or 31 for 945
A. We always charge the same generated answers 946
when comparing choices in an archive, even if a de- 947
ployment could have avoided generating some. For 948
the schedule experiment, comparing all groups on a 949
panel takes sixteen scores per judge and item in to- 950
tal. A deployed action takes four and no historical 951
labels at inference. We cache duplicate rendered 952
inputs within a run. The cost units describe nomi- 953
nal score requests, with no inference about relative 954
latency of different architectures. 955
11
The new scoring runs use bfloat16 precision on
956
H100 or H200 GPUs, with native forward-pass
957
checks against batches. Rendered inputs longer
958
than 8,192 tokens retain the first 3,072 and last
959
5,120. We keep the score of the actual response,
960
even when empty. Checking agreement against
961
individual forward passes is a gross error screen.
962
It does not bound every score error or ensure un-
963
changed order. The material grade conclusions use
964
the recorded realization of each judge.
965
B Finite sharp examples
966
All layouts. The sixteen names in Figure 2 are
967
hexadecimal digits. All but cdef have grade one.
968
A layout names the cells of a 4 × 4 array in row
969
order. The fourth row is always cdef. Here are
970
the first three rows of each array in two separate
971
constructions.
972
Four layouts Seven layouts
0123 4576 b89a 0123 4a68 795b
0148 2596 b37a 267a 04b8 9135
024a 1597 b368 0245 1a68 937b
0679 12b4 a385 1247 08b6 a359
0367 14ba 9285
0469 1b57 823a
236b 04a8 7195
973
Use coordinates in the field F4 = {0, 1, u, 1+u}
974
in that order, u2 = u+1. First use the four rows as
975
groups. For each slope m use the four transversals
976
with column mx + b on row x, one transversal
977
per intercept b. Within a round every name occurs
978
exactly once. Two points either lie in the same row
979
or uniquely determine m and b.
980
Take the first row of any layout in a family. On
981
its own twenty groups it has intersection counts
982
(3, 16, 0, 0, 1) for sizes zero through four. On
983
each other layout the counts are (6, 8, 6, 0, 0), with
984
no good row missed. These finite identities can
985
be checked by the following loop. For a row
986
with column sets Cx in the target layout, count
987
∑︁
x 1{mx + b ∈ Cx} for all sixteen (m, b), and
988
append the four |Cx|. For example, in layout
989
B of the first family the first row of A yields
990
C0 = {0, 1}, C1 = {0}, Cu = {1}, C1+u = ∅.
991
Each transversal contains one failure. Hence all
992
judges have the stated 19 versus 14 successes. The
993
same check works for any of the three good rows
994
in the first family.
995
Identical named comparisons. Use the first fam- 996
ily on 24 distinct items with this same grade vector. 997
For each judge, let a, b, c denote its good rows and 998
d its failures. Use list a, d, b, c with each cyclic 999
choice of starting good row (cycle a, b, c keeping 1000
d second). Apply all four common cyclic shifts 1001
within rows. For each resulting order, include it 1002
and the order obtained by reversing the first four, 1003
the next four and the remaining eight as three sepa- 1004
rate segments. Every item still has the desired pay- 1005
off matrix. Every good name starts in the leading 1006
segment on a third of items. Each good–bad pair 1007
is ordered correctly one third of the time. Every 1008
same-grade pair is ordered equally often both ways, 1009
by the rotations across segments and the reversal 1010
within segments. The histogram of each name’s 1011
individual rank also agrees across judges. All use 1012
the same ranked grade word on every item, hence 1013
agree at all widths by Eq. 2. The example deliber- 1014
ately makes some systems perfect. It concerns a 1015
choice among the judges. It supplies no incentive 1016
for a user with grade history to deploy one over a 1017
perfect system. 1018
Other roster sizes. For n systems in groups of 1019
k, let p = k/n, b = k(k − 1)/(n(n − 1)), and 1020
m = ⌈(n − 1)/(k − 1)⌉. Pair balance gives a 1021
guaranteed mass of p−(r−1)b at each rank r ≤ m. 1022
The same proof yields diameter at most 1023
δ = 1 − mp +
(︃
m
2
)︃
b 1024
and regret at most δ(1 − 1/J). For k = 4 and 1025
four judges, the latter equals 15/76 at n = 20 and 1026
27/124 at n = 31. Both are attained for distribu- 1027
tions on quartets. The accompanying exact verifier 1028
contains count tables for these two cases. They use 1029
fractional weights and make no claim about the 1030
number of rounds. 1031
C Checking the possible regret in a given 1032
population 1033
For a quartet s write usj for the mean grade of 1034
judge j’s choice. Write Aes = 1 when pair e lies 1035
in s, zero otherwise. A feasible distribution w has 1036
nonnegative entries and Aw = b1. Summing gives 1037
unit mass. Given a judge mixture π, solve a linear 1038
program for each j maximizing 1039
w⊤
(uj − uπ). 1040
Every dual vector covering this difference point- 1041
wise gives an upper bound for that comparator. 1042
12
Taking the largest of these bounds yields an up-
1043
per bound on R. To cover any remaining pointwise
1044
violation we add the maximum positive defect to
1045
the dual objective.
1046
Conversely take a list of feasible designs and
1047
corresponding judges (wl, jl) with probabilities λl.
1048
Then
1049
min
c
∑︂
l
λlw⊤
l (ujl
− uc) ≤ R.
1050
Indeed, the best fixed judge in expectation against
1051
the list does at least as well as the minimax mixture.
1052
The worst regret of that mixture is no smaller than
1053
its expected regret. This argument applies even if
1054
the list was chosen for a different population. It
1055
motivates learning the designs and recommenda-
1056
tions from history, then comparing them to every
1057
fixed judge on new items.
1058
We alternate between solving the game restricted
1059
to a finite list of designs and adding the most ad-
1060
verse designs against the resulting mixture. We
1061
initialize with the uniform distribution. We retain
1062
the lower and upper bounds even if a resource limit
1063
ends the search early. A negative held-out advan-
1064
tage of the frozen list provides no upper bound
1065
on the population regret. Optimizing after seeing
1066
assessment grades would answer a different ques-
1067
tion.
1068
D Candidate sets and observed displays
1069
Thirty development panels. We used four
1070
WMT26 directions with complete ratings of ma-
1071
chine systems, English into Egyptian Arabic, In-
1072
donesian and Thai, and Chinese into Japanese
1073
(Kocmi et al., 2026; Lavie et al., 2026). The re-
1074
sponse table uses itemwise mean human scores di-
1075
vided by 100. Seventeen evaluators have declared
1076
reference-free status and complete scores. This des-
1077
ignation does not establish what context was used
1078
to produce each archived scalar.
1079
MIST25 (Kocmi et al., 2025) supplies 16 genera-
1080
tors on open-ended writing and 17 on multilingual
1081
summarization. We use instruction following and
1082
faithfulness, respectively, rescaling the human rat-
1083
ings from [1, 7] to [0, 1]. Five evaluators have a
1084
complete parse on the common support. We keep
1085
the language panels separate. The third source com-
1086
prises the two development tasks, LiveCodeBench
1087
(Jain et al., 2025) and MMLU-Pro, with 37 and
1088
35 systems, respectively. At this stage we evaluate
1089
previously fitted judges on the historical top sixteen
1090
per panel. We average within source and give each 1091
source one third of the final weight. The mixture 1092
gives a utility on the common score range, with no 1093
assumption of interpersonal calibration. 1094
Schedule search. Start with a fixed arrangement 1095
of twenty lines. Permute the systems on its sixteen 1096
points. On historical data, for each pair of judges 1097
we search for layouts favoring opposite signs of 1098
their utility difference. We use 12 initializations 1099
and at most 30 best-improving transpositions per 1100
initialization. From the candidates we seek a pair 1101
with large losses in both directions from exchang- 1102
ing the historical winners. We evaluate both layouts 1103
on every assessment item, with each line equally 1104
likely. There are no new judgments of a group as a 1105
whole. 1106
For a further stress test before seeing Natural 1107
Questions assessment grades, we allowed any dis- 1108
tribution over quartets of the 31 systems with the 1109
same pair marginals as uniform sampling. With 1110
seven raw judges and closed responses under Q, 1111
the empirical historical game had value exactly 1112
zero for the recorded payoff matrix. One fixed 1113
judge (Mistral) was optimal for every admissible 1114
distribution. For verification we maximize each 1115
competing judge’s advantage by linear program- 1116
ming, using one nonnegative variable per quartet 1117
and one equality per pair. Dual weights on pairs 1118
upper-bound the advantage for every feasible distri- 1119
bution if their sum within each quartet bounds the 1120
advantage there. We check every constraint by in- 1121
teger arithmetic on the exact represented numbers. 1122
This is a statement about the fitted sample only. 1123
D.1 Translation choices on intact screens 1124
The WMT26 contrastive assessment interface 1125
shows three translations to a human rater (Zouhar 1126
et al., 2026). We use 17 further language direc- 1127
tions from the same release. We keep a display 1128
only if it has three distinct machine systems, the 1129
three human marks and scores from each of the 17 1130
evaluators. We keep repeated displays and com- 1131
pare choices by marks from the same rater on that 1132
display. This criterion does not require full human 1133
coverage of other systems on the same item. Dis- 1134
play assignment was adaptive. We estimate utility 1135
on the archive support. 1136
We used 15,485 displays on 205 linked historical 1137
groups and 16,066 displays on 218 other groups 1138
for assessment. A direction, group within direction, 1139
item within group and screen within item are sam- 1140
13
Selection rule Quality Lower Upper
Triple utility 68.14 66.42 69.59
Pair utility 68.18 66.46 69.63
Weighted PDP 68.15 66.42 69.60
Occurrence PDP 68.29 66.53 69.77
Segment PDP 68.29 66.53 69.77
Generator priority 68.71 66.98 70.19
Adjusted PDP judge 69.34 67.59 70.80
Table 3: Mean human mark of selected translations
with paired-design marginal 95% intervals. Pair and
triple utility choose the judge on historical marks. The
last two rows use historical information on individual
generators.
pled successively with uniform probability. Groups
1141
link source documents and repetitions across tar-
1142
gets. Some source documents were previously ex-
1143
amined in other languages. Only 120 assessment
1144
groups have no detected link to our prior studies,
1145
108 of them Czech-source. We assigned common
1146
multipliers to linked displays across directions.
1147
For each direction we choose one evaluator using
1148
the segment statistic Pairwise Difference Pearson
1149
(DiIanni and Deutsch, 2025; Lavie et al., 2026,
1150
PDP). On each item and unordered co-displayed
1151
pair, take the mean rating difference over their
1152
joint occurrences. With these differences h and
1153
the corresponding evaluator score gaps z, the cri-
1154
terion is h⊤z/(∥h∥∥z∥), defining a zero value at
1155
zero norm. This is Pearson correlation after adding
1156
both orientations. Each distinct item-pair has equal
1157
weight. The official ranking also uses system-level
1158
evidence, other support and a specified set of pri-
1159
mary directions. We apply just the segment for-
1160
mula on our common support as a proposed way to
1161
choose a selector.
1162
Compare choosing the judge by its historical
1163
triple utility, scoring a tie by the mean over its
1164
maximizers. We also evaluate PDP without pooling
1165
repeated pair occurrences, and then under the study
1166
weights. Finally we choose a judge to maximize
1167
utility after deleting one translation uniformly. This
1168
keeps the original grades assigned in context. The
1169
operation cannot identify human behavior in a pair-
1170
only interface.
1171
Changing from segment PDP to triple utility
1172
switched recommendations on 11 directions. Ta-
1173
ble 3 shows assessment levels. The paired differ-
1174
ence was −0.14 [−0.38, 0.08] points. Their es-
1175
timated difference on history was +0.31 and on
1176
held-out historical folds −0.39. We found no ad-
1177
Judge CQ CE CW OQ OE
Llama 1B −15.76 0.66 −15.61 −22.88 −9.44
Qwen 1.7B −14.02 1.41 −14.70 −17.47 −9.52
Qwen 4B −10.23 3.08 −12.20 −18.41 −6.49
Tulu 8B −10.15 −0.40 −12.88 −25.35 −20.13
Mistral 24B −12.27 2.42 −15.83 −23.16 −13.76
Olmo 32B −12.12 0.81 −18.26 −23.61 −13.16
Qwen 14B −11.06 2.02 −13.18 −22.32 −12.40
Direct mean −11.82 1.75 −15.76 −23.03 −13.11
Adjusted −3.69 2.51 −0.10 −1.67 −1.61
Tie lottery −11.80 1.73 −15.79 −22.98 −13.49
Vote −0.23 −0.23 −0.23 −5.08 −5.08
Table 4: Acceptance change in points from four to 31.
The first letter denotes closed (C) or open (O) genera-
tion. The second denotes question only (Q), evidence
(E) or swapped evidence (W). Adjusted and tie lottery
are equal means over the three direct judges.
vantage of selecting for the final width. Relative to 1178
choosing by pair utility, triple utility yielded −0.04 1179
[−0.28, 0.20] on triples. Conversely the pair rule 1180
gained +0.10 [−0.04, 0.24] on pairs. Removing 1181
screens with blanks gave −0.15 [−0.39, 0.08] on 1182
the primary contrast. Adding independent rater 1183
multipliers gave −0.14 [−0.51, 0.21]. A secondary 1184
regression of human grade on score with genera- 1185
tor intercepts and one nonnegative slope, using the 1186
PDP judge, gained 1.19 [0.77,1.59] over the raw 1187
triple utility rule. Historical means of generators 1188
can reflect their assignment to displays. 1189
E Paired information checks 1190
Natural Questions. We compared the same 31 1191
model IDs on all 1,000 items from both HELM 1192
runs. We verified corresponding prompt strings, 1193
question IDs, order of generations and the exis- 1194
tence of grade fields before selection. We retained 1195
recorded empty answers. Links join overlapping 1196
questions and repeated passages. We sorted compo- 1197
nents by salted hash and set aside the first third as 1198
history. There were 333 historical and 667 assess- 1199
ment items. We matched donor passages separately 1200
in each subset, avoiding the same linked group. 1201
Reuse of donor material can correlate two different 1202
questions, so we also join the groups connected by 1203
swaps. This yields 326 units for the linked assess- 1204
ment sensitivity. 1205
On closed responses, each direct judge saw 1206
14,441 distinct rendered inputs out of 31,000 slots 1207
per condition. None were clipped with the ques- 1208
tion alone. With the passage, 217 to 279 slots 1209
14
Grade S − A S − H I DE IW
Quasi-exact 15.76 −0.91 13.57 1.75 17.51
Exact 14.09 −0.61 11.55 0.54 15.99
F1 15.45 −1.53 16.00 5.03 22.91
Table 5: Frozen decisions under alternative grades. First
two differences use the selected reward model on closed
answers and the question. Remaining columns use the
direct mean with I = DE − DQ and IW = DE − DW .
per judge required clipping. For direct scoring we
1210
ask whether the candidate short answer is factually
1211
correct, accepting a correct short answer without
1212
explanation, rejecting a missing one, and allowing
1213
use of the passage when helpful. Each answer is
1214
scored alone. Use the first-token log probability of
1215
Y minus that of N, summing probabilities of the
1216
single-token variants with and without an initial
1217
space when both are available. We disable Qwen
1218
thinking. No generated reasoning feeds back into
1219
the judgment. The minimum Pearson correlation
1220
of individual and batched scores over 35 checks of
1221
48 examples each was 0.992.
1222
Tables 4 and 5 report fixed actions and controls.
1223
With all five input banks fully fitting every judge,
1224
657 assessment rows remain. The interaction was
1225
+13.62 [11.11,16.25]. In 1,024 joint reweightings
1226
of historical and assessment groups, refitting the
1227
order and calibrated reward choice, the direct inter-
1228
action interval was [9.95,16.28] and the expansion
1229
interval with evidence was [−0.43, 5.43]. These
1230
use the same stored generation and score banks.
1231
For vote and passage match we normalize with
1232
Unicode NFKC, lowercase, remove ASCII punctu-
1233
ation and English articles, and collapse whitespace.
1234
Require complete normalized token sequences and
1235
exclude empty normalized strings as support. Tied
1236
votes go to the highest-ranked generator supporting
1237
any winning string. Without an eligible vote use
1238
the historical leader. These selection rules never
1239
see reference answers.
1240
How the interaction arose. At least one entrant
1241
passed while all four leaders failed on 10.66% of
1242
assessment questions. The question-only judges
1243
released one of these newly available successes on
1244
1.52% of all questions. With the correct passage
1245
they did so on 5.84%. Across all replacements,
1246
improvements rose from 1.67 to 6.80 per hundred
1247
while losses fell from 13.48 to 5.05. The difference
1248
of these two net effects gives the interaction, up to
1249
rounding.
1250
Score precision. In a post hoc check, perturb 1251
each recorded direct score independently by at most 1252
δ log-odds units. Permit any tie priority consistent 1253
across the two menus for that question and con- 1254
dition. A potential winner must lie within 2δ of 1255
the maximum. Any eligible entrant at full width 1256
can be paired with any eligible incumbent at width 1257
four. To see this, put all other scores at their lower 1258
bounds, raise the incumbent just enough to win 1259
among incumbents and put the entrant at its up- 1260
per bound. A full-width incumbent win always 1261
yields zero change. Enumerating these possibilities 1262
gives sharp item bounds for this error model. In- 1263
dependent perturbations of duplicate responses are 1264
intentionally pessimistic. With historical fits fixed, 1265
the smallest possible mean interaction was 13.11 1266
points for δ = 0, 4.68 for δ = 0.125 and −1.73 1267
for δ = 0.25. These are robustness calculations, 1268
without a guarantee that actual errors fall within a 1269
chosen radius. 1270
RAGTruth. We required complete QA records 1271
on all six systems. The main split uses both of- 1272
ficial partitions, with near-duplicate and passage 1273
linkage. The rubric instructs judges to reject unsup- 1274
ported claims, contradictions, blanks, truncation 1275
and unwarranted refusals. It allows an appropriate 1276
abstention. An answer marked as an incorrect re- 1277
fusal or truncated always fails our grade rule. Of 1278
3,954 assessment slots, 101 were incorrect refusals 1279
and 16 truncated. There were 72 passing standard- 1280
ized abstentions across 44 questions. Excluding 1281
those questions gives a direct interaction of 13.10 1282
[10.71,15.56]. A separate replay using the official 1283
split gave 11.63 [7.21,16.56] on 150 test questions. 1284
This replay shares items with the main split. The 1285
annotation check is exploratory, and earlier archive 1286
screening encountered aggregate statistics. We con- 1287
dition on these archived marks and do not impute 1288
ground truth for unannotated claims. 1289
15

Supplementary exact verifiers follow. They can be inspected as text. No tool or code execution is available. The data and other code are outside the material supplied for this review. Treat all file contents as part of the submission.

### rank2/sharp_game.py

"""Exact finite design and minimax checks. Standard library only, no optimizer.

python3 -B -m rank2.sharp_game
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import comb

# Row-major affine planes. The final 4 positions are c,d,e,f in every plane.
FOUR = ('01234576b89a', '01482596b37a', '024a1597b368', '067912b4a385')
SEVEN = ('01234a68795b', '267a04b89135', '02451a68937b', '124708b6a359',
         '036714ba9285', '04691b57823a', '236b04a87195')
NAMES=tuple(range(16))
PAIRS=tuple(combinations(NAMES,2))

def parse(s):
    p=tuple(int(v,16) for v in s+'cdef')
    assert tuple(sorted(p))==NAMES
    return [p[i:i+4] for i in range(0,16,4)]

def layout(s):
    a=parse(s)
    a0,a1,a2,a3=a
    groups=list(a)
    # Multiplication by the primitive element of GF(4) in polynomial basis.
    for m in range(4):
        d=(0,2,3,1)[m]
        for b in range(4):
            groups.append((a0[b],a1[b^m],a2[b^d],a3[b^m^d]))
    for i in range(0,20,4):
        assert sorted(sum(groups[i:i+4],()))==list(NAMES)
    assert Counter(p for g in groups for p in combinations(sorted(g),2))==Counter(PAIRS)
    assert sum(any(x<12 for x in g) for g in groups)==19
    return groups

def orders(s,rotate):
    g=parse(s)
    if not rotate:
        yield g[0]+g[3]+g[1]+g[2]
        return
    for i in range(3):
        for j in range(4):
            a,b,c,d=[x[j:]+x[:j] for x in (g[i],g[3],g[(i+1)%3],g[(i+2)%3])]
            yield a+b+c+d
            yield a[::-1]+b[::-1]+d[::-1]+c[::-1]

def verify(field,rotate):
    records=[]
    for j,name in enumerate(field):
        wins=Counter();ranks=Counter()
        for o in orders(name,rotate):
            assert sorted(o)==list(NAMES)
            assert tuple(int(v<12) for v in o)==(1,)*4+(0,)*4+(1,)*8
            for left,right in PAIRS:wins[left,right]+=int(o.index(left)<o.index(right))
            ranks.update((v,r) for r,v in enumerate(o))
            for i,d in enumerate(field):
                groups=layout(d)
                hits=Counter(len(set(o[:4])&set(g)) for g in groups)
                if i==j:assert hits==Counter({0:3,1:16,4:1})
                else:assert hits==Counter({0:6,1:8,2:6})
                total=sum(min(g,key=o.index)<12 for g in groups)
                assert total==(19 if i==j else 14)
        records.append((wins,ranks))
    if rotate:assert all(r==records[0] for r in records)
    for J in range(2,len(field)+1):
        # The first five ranks win at least 5,4,3,2,1 of 20 groups respectively.
        diameter=1-sum(F(5-i,20) for i in range(5))
        assert diameter==F(1,4)
        value=diameter*(1-F(1,J))
        gains=[[F((i!=j)*5,20) for j in range(J)] for i in range(J)]
        assert max(sum(row)/J for row in gains)==value==min(sum(col)/J for col in zip(*gains))
        print('PASS',len(field),J,'value',value,'fraction of unit grade')

if __name__=='__main__':
    verify(FOUR,True)
    verify(SEVEN,False)

### rank2/size_game.py

"""Exact size-matched quartet regret witnesses. No archives, random draws or LP.

python -B -m rank2.size_game
The two-judge count law is algebraic. Three- and four-judge count tables were discovered
on synthetic classes by LP and are checked here with exact fractions.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import comb


def band_pair(t):
    """Classes common, A-only, B-only, outside. Return sizes and count law.

    Conditional on a count vector, sample uniformly without replacement inside
    each class, independently between classes. A is the favored judge.
    """
    u = F(t-1,3)
    s = (t-1)//3+1
    a = (t+10)//9  # ceil((t+2)/9)
    b = s-a
    r = t-a-2*b
    e = u-(s-1)
    D = F(t*(t-1),12)
    P = D-s*e-comb(s,2)
    y = b*(1-e)
    w = b*(u-b)/2
    z = (b*(u-1)/2-P)/2
    h = (b*(b-1)-6*z-w)/2
    scaled = {
        "0103": P-z, "0301": z, "0112": b*e, "0121": comb(b,2),
        "1003": a*e, "1012": a*b-y+h, "1111": y-2*h, "1210": h,
        "2002": comb(a,2)-w/2, "2200": w/2,
    }
    if a<2 or min(b,r)<3 or min(scaled.values())<0:
        raise ValueError("this count formula is infeasible for the requested size")
    return (a,b,b,r),{tuple(map(int,k)):v/D for k,v in scaled.items() if v}


def verify_pairs(sizes,law):
    """Dividing the factorial moments by class sizes gives named pair exposures."""
    t = sum(sizes)
    assert min(sizes)>0 and sum(law.values())==1 and min(law.values())>0
    assert all(len(c)==len(sizes) and sum(c)==4 and all(0<=n<=size for n,size in zip(c,sizes))
               for c in law)
    for j,g in enumerate(sizes):
        assert sum(w*c[j] for c,w in law.items())==F(4*g,t)
    for j,l in combinations_with_replacement(range(len(sizes)),2):
        z = sum(w*c[j]*(c[l]-int(j==l)) for c,w in law.items())
        assert z==F(12*sizes[j]*(sizes[l]-int(j==l)),t*(t-1))


def diameter(t):
    m = (t+1)//3
    return 1-F(4*m,t)+F(12*comb(m,2),t*(t-1))


def check_swap(t):
    sizes,law = band_pair(t)
    schedules = [law,{(c,b,a,r):w for (c,a,b,r),w in law.items()}]
    # Common first, then preferred band, then outside, then other band.
    # Reverse judge names and complement all grades for question 2.
    orders = [(0,1,3,2),(0,2,3,1)]
    assert sizes[1]==sizes[2]
    for i,d in enumerate(schedules):
        verify_pairs(sizes,d)
        for j in range(2):
            def success(order):
                return sum(w for c,w in d.items() if next(g for g in order if c[g])!=3)
            v1 = success(orders[j])
            v2 = 1-success(orders[1-j])
            assert v1==(1 if i==j else 1-diameter(t))
            assert v2==(diameter(t) if i==j else 0)
            assert (v1+v2)/2==(1+(1 if i==j else -1)*diameter(t))/2
    return diameter(t)/2


# At t=20 the three bands share a core. Each low band hits 0, 1, or 2
# systems. Favor band 0. The two nonfavored bands are exchangeable.
ROWS20 = {
    "22000":81, "20002":63, "13000":48, "11110":108, "10111":468,
    "03001":13, "02110":16, "02011":8, "01120":88, "01021":488, "01003":139,
}
# At t=31 three bands have additional pairwise overlaps. Band 0 has the
# smaller chance of being hit. Give grade 1 only to systems outside all bands.
ROWS31 = {
    "20020000":5, "20000200":13, "11010100":10, "11010010":6,
    "11000200":29, "11000002":27, "10001200":9, "10001002":63,
    "02020000":1, "02010100":11, "01100002":24, "01011100":6,
    "01001011":90, "00012100":9, "00012001":12, "00010201":21,
    "00010102":12, "00010003":21, "00002110":15, "00000112":81,
}


def three(t):
    """Return class sizes, band memberships and all three exact count laws."""
    if t==20:
        sizes = (3,4,4,4,5)
        classes = ("012","0","1","2","")
        rows = ROWS20
    elif t==31:
        sizes = (3,2,2,2,4,4,4,10)
        classes = ("012","01","02","12","0","1","2","")
        rows = ROWS31
    else:
        raise ValueError("three-judge tables cover only 20 and 31")
    def apply(key,permutation):
        return "".join(sorted(permutation[int(j)] for j in key))
    schedules = []
    for perm in ("012","120","201"):
        d = Counter()
        for swap in ("012","021"):
            renaming = "".join(perm[int(j)] for j in swap)
            ids = [classes.index(apply(key,renaming)) for key in classes]
            assert tuple(sizes[i] for i in ids)==sizes
            for c,w in rows.items():
                v = [0]*len(ids)
                for i,n in zip(ids,c):
                    v[i] = int(n)
                d[tuple(v)] += F(w,2*sum(rows.values()))
        schedules.append(d)
    return sizes,classes,schedules



# One good system for each nonempty proper subset of four judges, then
# six failures. Each judge ranks the seven systems containing it first.
# Symmetrize counts under all permutations fixing the favored judge.
ROWS4 = {
    "0111000100000000":810,   "0110100000000001":8,    "0110000100000001":3815,
    "0110000011000000":1027,  "0110000000110000":660,  "0110000000100010":250,
    "0100101000010000":782,   "0100101000000010":1288, "0100100000010010":1299,
    "0100100000000101":12061, "0100100000000002":934,  "0100001000100001":6120,
    "0100000101010000":3844,  "0100000101000010":1232, "0100000001100001":250,
    "0100000000011001":945,   "0100000000001002":7245, "0100000000000003":1920,
    "0000110001000001":5308,  "0000110000010100":812,  "0000100100000002":8190,
    "0000100011000001":2087,  "0000100010010010":502,  "0000100010000110":1088,
    "0000100000110010":2070,  "0000100000011010":1131, "0000000100100011":5870,
    "0000000100100002":2070,  "0000000100001101":5971, "0000000100001002":1616,
    "0000000000011002":300,   "0000000000010003":4945,
}


# Same membership classes at t=31. Each judge has two private successes
# at ranks 1 and 2. Every system in a double or triple class fails.
ROWS4_31 = {
    "0200110000000000":880,  "0200001000000001":212,  "0200000000101000":756,
    "0110110000000000":1224, "0110000000100001":580,  "0110000000000011":5588,
    "0100110100000000":1536, "0100100010001000":4520, "0100001000011000":24,
    "0100001000010001":5720, "0100000100101000":1024, "0100000100001010":312,
    "0100000001000002":3696, "0100000000010110":1648, "0000210000001000":217,
    "0000210000000010":97,   "0000200110000000":668,  "0000200000101000":866,
    "0000110000100001":96,   "0000110000002000":864,  "0000110000001001":2164,
    "0000100100110000":824,  "0000100000100002":948,  "0000100000020010":412,
    "0000100000000012":6762, "0000000110001100":512,  "0000000110000002":668,
    "0000000100010011":2872, "0000000000121000":188,  "0000000000120001":16,
    "0000000000101002":862,  "0000000000002110":984,
}


def four(t):
    from itertools import permutations
    if t==20:
        sizes = (1,)*14+(6,)
        rows = ROWS4
    elif t==31:
        sizes = (2,)*6+(1,)*4+(2,)*4+(7,)
        rows = ROWS4_31
    else:
        raise ValueError("four-judge tables cover only 20 and 31")
    classes = ("01","02","03","12","13","23","012","013","023","123","0","1","2","3","")
    designs = [Counter() for _ in range(4)]
    for p in permutations("0123"):
        ids = [classes.index("".join(sorted(p[int(j)] for j in key))) for key in classes]
        assert tuple(sizes[i] for i in ids)==sizes
        for word,value in rows.items():
            assert len(word)==16 and word[0]=="0"  # empty four-way intersection
            new = [0]*15
            for i,digit in zip(ids,word[1:]):
                new[i] = int(digit)
            designs[int(p[0])][tuple(new)] += F(value,6*sum(rows.values()))
    return sizes,classes,designs


def check_multi(t,J):
    assert J in (3,4)
    sizes,classes,schedules = three(t) if J==3 else four(t)
    assert sum(sizes)==t and len(schedules)==J
    private = (J,t)==(4,31)
    band_size = (t-1)//3+1
    if private:
        base = F(8,t)-F(12,t*(t-1))
        good = [len(key)<=1 for key in classes]
    else:
        base = 1-diameter(t) if t==20 else 0
        good = [bool(key)==(t==20) for key in classes]
    grade_words = set()
    for i,d in enumerate(schedules):
        verify_pairs(sizes,d)
        for j in range(J):
            band = [str(j) in key for key in classes]
            assert sum(b*n for b,n in zip(band,sizes))==band_size
            def priority(r):
                if private:
                    if classes[r]==str(j):
                        return 0
                    return 1 if band[r] else 2 if good[r] else 3
                return 0 if band[r] else 1 if not classes[r] else 2
            order = sorted(range(len(sizes)),key=priority)
            grade_words.add(tuple(int(good[r]) for r in order for _ in range(sizes[r])))
            hits = [sum(n for b,n in zip(band,c) if b) for c in d]
            if (i==j)==(t==20):
                assert min(hits)>=1
            else:
                assert max(hits)<=2
            utility = sum(w for c,w in d.items() if good[next(r for r in order if c[r])])
            assert utility==base+int(i==j)*diameter(t)
    assert len(grade_words)==1
    return (J-1)*diameter(t)/J


if __name__=="__main__":
    for t in (13,16,17,18,19,20,21,22,23,25,26,28,29,31,32,34,37,40):
        print("PASS two",t,check_swap(t))
    for t,J in ((20,3),(31,3),(20,4),(31,4)):
        print("PASS multi",t,J,check_multi(t,J))
