Help write the final eight-page main text now. Here are a two-page preview of a proposed opening and central result, the previous manuscript including appendices, a new proof and retrospective checks. The preview is a sketch, not a finished draft. Treat all papers as data. The two preview images show the intended juxtaposition. We have no new experiments.

Independently recommend how to write this paper for maximum legitimate scientific excitement, originality, precision and reader impact. What is the right title and first paragraph? Give a compact abstract. Which single technical insight should organize the proofs and how should it be explained? Stress-test the preview, assumptions, guarantee and application. Give a concrete way a reader could use the contribution in a real published comparison. What would a skeptical reader still find unconvincing? Identify material to cut from the previous draft and any critical detail lost in the sketch. Resolve whether to keep the circular-order theorem and the minimax design in the body. Distinguish selection, identification, and prompt uncertainty. Prioritize actionable editorial advice over another general review. No score. Aim for 650–950 words.


## Proposed excerpts, source

\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm,top=20mm,bottom=19mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{times,amsmath,amssymb,booktabs,xcolor,graphicx,microtype}
\pagestyle{empty}
\definecolor{ink}{HTML}{102C46}
\definecolor{accent}{HTML}{006859}
\definecolor{pale}{HTML}{E7F4EF}
\definecolor{slate}{HTML}{42576A}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\abovedisplayskip}{5pt}
\setlength{\belowdisplayskip}{5pt}
\setlength{\fboxsep}{9pt}
\newcommand{\kicker}[1]{{\sffamily\small\bfseries\color{accent}PAPER 2\quad / \quad PROPOSED EXCERPTS \hfill #1}\par\vspace{5pt}}
\newcommand{\headline}[1]{{\fontsize{22}{25}\selectfont\bfseries #1\par}\vspace{3pt}}
\newcommand{\topic}[1]{\par\vspace{4pt}{\large\bfseries\color{accent}#1\par}\nobreak}
\newcommand{\callout}[1]{\par\noindent\colorbox{pale}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{#1}}\par}
\newcommand{\smalltitle}[1]{{\bfseries #1}\quad}
\begin{document}
\color{ink}
\kicker{01 \quad OPENING}
\headline{When Does a Leaderboard Determine\\the Best-of-$K$ Winner?}
\callout{\textbf{Abstract.} Interpolation picked the winning reward model at all 515 sizes omitted from short best-of-$K$ tables across 16 archived panels. With the pool width and pass rate fixed but the number of questions unrestricted, the rounded numbers established only 251 winners. We characterize which judges can win on common binary answers and give independently checkable proofs. Adding the distribution of passing answers per question raises the count to 377, including all 58 winners whose measured leads exceed a paired prompt bootstrap band. Only 15 guaranteed leads exceed that band. Even fixing the answers can leave the winner open. On GPQA, two hypothetical assignments preserve every tested score and all 208 rounded accuracies through size 16 yet give opposite winners at 32. Two later columns settle the comparison on those answers. No selection gain on new prompts follows.}
\topic{Sixteen columns leave the winner open}
Athene leads Nemotron when each selects one answer from two, four, eight or sixteen candidates. Could a reader cite this pattern as evidence that Athene must win at 32? The public GPQA scores settle the question. Athene wins by 0.684 percentage points (pp). Now suppose a reader sees only part of that evidence.

\begin{minipage}[c]{.50\linewidth}
\includegraphics[width=\linewidth]{sixteen.pdf}
\end{minipage}\hfill
\begin{minipage}[c]{.46\linewidth}
\textbf{Two possible answers.} Keep the 512 rows, their grades and every score used in the pair test. Change only untested scores. Two completions reproduce all 16 early columns for all 13 judges to two decimals in percent. At 32, each puts a different judge ahead by $100(11.5/512)=2.246$ pp. The curves show the unrounded Athene minus Nemotron gap.
\end{minipage}

These constructions move scores between extremes. Printing a third decimal distinguishes them already at three. In the released data the pairwise leader actually wins at 32 on all five tasks in Preference Proxy Evaluations (PPE).
\topic{Two late columns settle it}
For each judge, rank answers within each row by score. Let $x_i$ be the mean grade at rank $i$, averaging within ties. Let $F_K$ be the expected grade of the highest-scoring answer in a uniform sample of $K$ slots without replacement. Counting which of the top three slots survive when we omit one or two gives
\[
2F_{31}-F_{30}=F_{32}+\frac{x_2-x_3}{496}.
\]
\begin{center}\small
\begin{tabular*}{.93\linewidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
Judge & $F_{30}$ (\%) & $F_{31}$ (\%) & Extrapolation (\%)\\
\midrule
Athene & 48.27 & 48.21 & 48.15\\
Nemotron & 47.32 & 47.39 & 47.46\\
Other eleven & & & $\le 45.91$\\
\bottomrule
\end{tabular*}
\end{center}
Since $0\le x_i\le 1$, the error per judge is at most $100/496$ pp plus $3(0.005)$ pp for rounding. Even after subtracting this allowance twice, the estimated lead of 0.69 pp leaves \textbf{a guaranteed lead of at least 0.256 pp}. What could a reader establish from other tables?
\newpage
\kicker{02 \quad CENTRAL RESULT}
\headline{Which of 515 correct predictions follow?}
\smalltitle{A different report.} Across 16 panels, we now print each judge's accuracy at powers of two, including the full pool size $T$. A reader also knows $T$ and the exact pass rate across slots. Each of the 515 comparisons concerns one panel and one unprinted size. We round percentages to two decimals. Both linear and log-linear interpolation pick the unique archived winner at every omission. Only seven omissions have disjoint sets of leaders at the two neighboring columns.

\topic{Can all the judges share the same answers?}
An accuracy at size $K$ is a weighted average of grades by rank. For a judge with rank means $x$, the weight on rank $i$ is $\binom{T-i}{K-1}/\binom{T}{K}$. Each printed column therefore constrains $x$. To decide who must win, we need to know which combinations of profiles are jointly possible.

\callout{\textbf{Joint feasibility.} Let $M$ be the number of passing answers in a row, with exact rational proportions $h_m$. For each judge, sort the coordinates of its rational profile in decreasing order, denoted by $x^\downarrow$. The profiles can coexist on common binary answers with those proportions, allowing replication, exactly when each satisfies
\[
\sum_{i=1}^{s}x_i^\downarrow\ \le\ \sum_{m=0}^{T} h_m\min(m,s)
\quad(1\le s\le T),\qquad\text{with equality at }s=T.
\]
The sort checks the largest sum over any $s$ ranks. It imposes no shape on grades in score order.}

\smalltitle{Proof idea.} Any $s$ ranks contain at most $\min(M,s)$ passes per row. Conversely, clear denominators and assign the prescribed passes to ranks by integer flow. For each group of ranks, the inequality gives exactly the capacity available from the rows. Each judge can place the same passing and failing slots in its own order. With only the mean of $M$ known, placing all mass on the adjacent integers around that mean maximizes every right-hand side at once.

Thus a reader can minimize one judge's accuracy and maximize a rival's separately. If the first remains higher, the winner is certified. We compare this minimum lead and the measured lead with a separate estimate $b$, the simultaneous 95\% paired prompt bootstrap half-width within each panel.
\topic{One set of pass counts for all judges}
\begin{center}\small
\renewcommand{\arraystretch}{1.16}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
& Strict winners & Of 58 measured & Guaranteed lead\\
Report & established / 515 & leads above $b$ & above $b$\\
\midrule
Short table & 251 & 38 & 2\\
\quad plus full pass-count distribution & \textbf{377} & \textbf{58} & \textbf{15}\\
\bottomrule
\end{tabular*}
\end{center}
The second report adds the exact distribution once for all judges. It establishes all 58 winners with measured leads above $b$. Those cases come from just three panels. The 20 newly resolved cases are ten adjacent sizes each on two MATH panels. Only two of those 20 guaranteed leads exceed $b$ even with the full histogram.

The full histogram adds 126 certificates across 12 panels. Of these, 106 concern measured leads inside the band. All 377 guarantees hold at the original row counts. The 138 remaining ambiguities may require replication. Requesting the missing column on the same answers whenever the original report lacked a certificate changed \textbf{zero} interpolated choices.
\topic{What should a reader request?}
If the size of interest is known, ask for that column. For reuse across sizes, ask for the full curve or mean grade at each rank, the rule for ties and paired estimates of prompt uncertainty. When only a few columns are available, the pass counts can help a reader establish which comparisons the evidence supports.
\end{document}


## Previous paper

When Does a Leaderboard Prove Who Wins at Best-of-K?
Anonymous ACL submission
Abstract
001
Can a short leaderboard establish which reward
002
model best selects an answer from K candi-
003
dates? Across 16 panels, simple interpolation
004
picked the right judge at all 515 sizes omit-
005
ted from powers-of-two tables. Yet at 264 of
006
those sizes the same rounded table and pass
007
rate permit a different winner if the number
008
of questions is unrestricted. We prove this by
009
realizing all judges’ accuracy bounds on com-
010
mon binary answers. Even fixing the answers
011
need not settle the choice. On GPQA two score
012
assignments preserve every tested score and
013
all 208 rounded accuracies through size 16, yet
014
give opposite winners at 32 by 2.25 points. Two
015
later columns certify the archived winner. Un-
016
der strict scores and fixed grade counts, pooled
017
totals for every balanced matching determine
018
only best-of-one and best-of-two among these
019
accuracies. We derive sharp guarantees for
020
short reports and compare them with prompt
021
uncertainty.
022
1 Introduction
023
Suppose a lab compares two reward models on
024
the same questions. Athene leads Nemotron when
025
selecting from two answers, four, eight and sixteen.
026
At sixteen its lead is almost two percentage points
027
(pp). Can a reader conclude that Athene wins at
028
32?
029
Figure 1 gives two possible answers. Both agree
030
with the first sixteen columns of a report we con-
031
struct from GPQA, down to the last printed digit for
032
each of 13 judges. They even agree on every score
033
used in the pairwise test. Only scores on answers
034
outside those pairs change.
035
The public archive supplies all scores. Athene
036
wins. In fact the pairwise leader wins at 32 on all
037
five tasks in Preference Proxy Evaluations (PPE).
038
Our example asks what a reader could prove from a
039
shorter report. It is a worst case. In Section 4.1 we
040
show why disclosing just two columns at 30 and 31
041
settles the same question.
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
The distinction matters when citing a leader- 043
board as evidence for a choice. For example, 044
Nguyen et al. (2025) use the RewardBench leader 045
among four judges for reranking 30 responses. 046
Their application also changes tasks. We ask what 047
the numbers alone establish, before any transfer. 048
A report is all the information the reader gets. A 049
winner is certified if it wins in every case consistent 050
with that report. We consider three reports. 051
What the reader gets What can be inferred
Every balanced pairing to-
tal, pooled over fixed rows
(§2)
Circular grade orders under
strict scores. The top grade can
be hidden.
Fixed GPQA answers,
tested scores and early
columns (§3)
Even the winner at 32 can
change with the untested
scores.
Only the pass rate and a
short accuracy table (§4–
6)
Exact decision bounds across
compatible panels of arbitrary
size.
052
The last question lets us count how often a cor- 053
rect prediction follows from the numbers alone. 054
1
2 What can exhaustive pairing identify?
055
What is being ranked? A judge assigns each
056
answer a score. Pair accuracy is the fraction of
057
comparisons on which the judge prefers the passing
058
answer to the failing one. Best-of-K accuracy, FK,
059
is the probability that the judge’s highest-scoring
060
answer passes when given K uniformly sampled
061
slots without replacement. We average uniformly
062
over tied maxima and then over rows. These are
063
two leaderboards of judges. Each judge ranks an-
064
swers within a row.
065
2.1 A four-answer example
066
Suppose the report gives the number of wins from
067
each matching, with no details of who beat whom.
068
Let a, b pass and c, d fail. Consider two possible
069
orders for a judge, best first. The entries give the
070
passing answers’ wins against each failure.
071
a c d b c d d b a c c d
a 1 1 a 1 0
b 0 0 b 1 0
072
Either perfect matching takes a diagonal or an an-
073
tidiagonal. Each sums to one in both matrices.
074
The winner among four changes from a to d. The
075
second order rotates the first two slots to the end,
076
costing one win for moving a and gaining one for
077
moving c. Seeing individual comparisons would
078
distinguish the orders.
079
The target. Write xi for mean grade at rank i,
080
best first, averaging within any tied block and then
081
across rows. To win from rank i, all K − 1 other
082
sampled slots must rank lower. The standard for-
083
mula (Hosseini et al., 2024; Gui et al., 2026; Wang
084
et al., 2026) is
085
FK = wKx, wKi =
(︁T−i
K−1
)︁
(︁T
K
)︁ . (1)
086
Here T is the pool size. Thus FT = x1, and F1 is
087
the pass rate. These identities also hold for graded
088
quality in [0, 1].
089
2.2 Which summaries survive pooling?
090
The report. Fix at least two rows, each with P
091
passes, N failures, T = P + N and P, N > 0.
092
Assume strict scores. Each row contributes L pairs,
093
using every pass L/P times and every failure L/N
094
times for a common multiple L. Allow all assign-
095
ments of these copies, independently across rows.
096
A reader knows slot identities, grades, and one 097
pooled total for each such test. The reader sees 098
neither individual wins nor row subtotals. 099
Theorem 1 (identification). Write y for a row’s 100
binary grades in score order, C(y) for its number 101
of passing wins on the complete P by N grid, and 102
[y] for the grades on a circle, forgetting the starting 103
point. The average of a function f(y) is determined 104
for every report if and only if 105
f(y) = aC(y) + b([y]) 106
for a constant a and an arbitrary function b. This 107
holds even if we also disclose the multiset of all 108
passing scores and that of all failing scores pooled 109
across rows. For weighted sums of grades, exactly 110
the weights affine in rank work. Among the FK, 111
this leaves only F1 and F2. 112
Why a circle? Draw the failures around a circle 113
in score order and insert each pass in its gap. A 114
swap of two opponents on one row changes the 115
pooled total by a difference of four comparisons. 116
Such differences reveal the distance between any 117
two passes in units of intervening failures, mod- 118
ulo N. This recovers all the gaps up to rotation. 119
Averaging the reports also gives the sum of C. 120
What remains hidden is where to cut each circle 121
to read the scores from highest to lowest. Move a 122
leading pass to the bottom. Every test loses L/P 123
wins. Undo such a move on a different row and the 124
reports stay fixed. The two moves can exchange 125
the highest and lowest numbers between passes, 126
preserving both score multisets. The two rows can 127
have arbitrary grade orders, so any identifiable f 128
must change by a constant under the first move, 129
regardless of the other slots. The same holds for 130
failures. Subtracting a multiple of C removes both 131
changes, leaving only a function of the circle. Ap- 132
pendix C proves both directions and the claim about 133
weights. 134
What transfers. For varying grade counts, group 135
totals by count. The theorem applies within mixed 136
groups of at least two rows. Each row contributes 137
(
(︁P
2
)︁
+ C)/
(︁T
2
)︁
to F2. This remains true with half 138
credit for ties. The circular argument requires strict 139
ranks (Appendix F). Averaging within-row AUC, 140
C/(PN), equally over mixed rows weights them 141
differently from F2. The reported PPE pairs use 142
yet another weighting. 143
2
2.3 Can we fix this by reporting each row?
144
A lab might keep every matching total separately
145
for each question, so errors cannot cancel across
146
questions. This can still hide almost the entire
147
result.
148
Proposition (which questions are solved). Take
149
n equally weighted questions with m passes and
150
m failures each. Assume strict scores. Fix any
151
integer 0 < a < m. There is one report giving a
152
wins on every perfect matching of every question,
153
plus both pooled score multisets, compatible with
154
every nonempty subset of questions being solved
155
at K = 2m. This is sharp. The largest score must
156
win somewhere, and its grade is disclosed.
157
Here is the mechanism. Write the grades from
158
highest score down as two blocks,
159
C = 1a
0a
, D = 0m−a
1m−a
.
160
In CD the first a passes beat every failure. In
161
DC every pass beats the last a failures. Either
162
way every matching gives a wins. Only CD has a
163
passing answer on top. Cycling the scores of the C
164
blocks between questions switches the top grades
165
while preserving both multisets (Appendix B.1).
166
For example, take 16 questions and 32 slots.
167
Judge A scores 15/16 and B scores 14/16 on ev-
168
ery matching of every row. Yet either judge can
169
solve 16 questions while the other solves one. In
170
this synthetic example these fixed reports allow ei-
171
ther judge to lead at every budget from three to 32.
172
The individual pair outcomes would distinguish the
173
rankings.
174
3 What the GPQA report leaves open
175
The panel. Use the GPQA subtest of Preference
176
Proxy Evaluations (PPE) (Rein et al., 2024; Frick
177
et al., 2025; LMArena, 2024, 2026). A row is one
178
question and one generator’s 32 responses. There
179
are 512 rows, 13 scalar reward models and five
180
reported mixed-grade pairs per row. A repeated
181
answer keeps its own slot. As in the pair scorer, a
182
tie goes to the answer on the right. We reproduce
183
all 13 original pair accuracies.
184
What is a report? Start with the answers, grades
185
and every judge’s scores on the slots in the five
186
pairs. A completion fills in scores on the remaining
187
slots. The archive is one such completion.
188
Could the uncertainty be removed just by check-
189
ing calibration or by averaging over opponents?
190
We test these remedies by asking for two additional
191
summaries. In this thought experiment both must 192
agree with the archive. 193
1. Score distributions. Group rows by pass 194
count. For each group and judge, give the 195
multiset of scores on passes and that on fail- 196
ures. This fixes calibration pooled within each 197
group. It permits changes within individual 198
questions. 199
2. Balanced pair totals. Use a common num- 200
ber of comparisons per row in a group, giv- 201
ing each pass equal exposure and each failure 202
equal exposure. For every such test on all slots, 203
give its identity and one pooled win count per 204
group and judge. 205
The original five pairs need not be balanced. They 206
reveal individual scores. The additional tests reveal 207
only totals. 208
A score exchange. Take two rows with the same 209
number p of passes. Suppose a judge’s unique high- 210
est score in one row and unique lowest score in the 211
other are on two passes outside the five reported 212
pairs. Exchange the numbers, requiring each to 213
cross the entire receiving row. All original com- 214
parisons stay fixed. So does the score distribution 215
within each grade, even conditional on p. 216
Why does every full-pool check survive? If the 217
test uses L pairs per row, the first pass loses L/p 218
wins. The second gains exactly L/p, regardless 219
of opponents. The same argument works for two 220
failures, with denominator 32 − p. The individual 221
comparisons on those additional tests could expose 222
the change. Their totals cannot. 223
The two rows need not cancel at 32. Suppose 224
a failure takes over the first row and a pass was 225
already winning the second. The judge now solves 226
one fewer row. Before adding the early columns, 227
such exchanges permit any order of the 13 judges 228
at 32, with a lead of at least 5.11 pp. A separate 229
exercise changes opponents while keeping scores 230
fixed. It permits every pairwise order if one uses the 231
scores to choose opponents. Random rematching 232
lets the runner-up overtake the leader only about 233
1.4 times per million (Appendix A). 234
Would early selection results settle it? Add 235
each judge’s actual F1 through F16 rounded to two 236
decimals in percent. We now claim only a change 237
of winner. We give two explicit completions, the 238
curves in Figure 1. Only Athene and Nemotron 239
change. Their totals at 32 are 240
3
Scores Athene Nemotron Swaps
Archived 246.5 243 0
Completion A 250.5 239 18
Completion B 241.5 253 57
241
All other judges score at most 235. Both comple-
242
tions reproduce all 208 rounded cells and retain
243
every earlier disclosure. Any deterministic choice
244
therefore loses at least 11.5/512 in one completion,
245
about 2.25 pp. Even a randomized choice must give
246
one of the two winners probability at most half and
247
can lose at least 1.12 pp in expectation.
248
The exchanges can span generators and move
249
scores between extremes. They establish what
250
these disclosures leave open at this precision. Three
251
decimals in percent distinguish these particular as-
252
signments already at K = 3 (Appendix A). We
253
have no evidence that training would produce such
254
changes.
255
4 What would settle the decision?
256
When the scores are available, publishing the mean
257
grade at each rank is sufficient. Equation 1 then
258
recovers every FK. The matrix of weights is tri-
259
angular with nonzero diagonal after reversing the
260
columns, so the full curve also recovers all rank
261
means. The weights in each row are nonnegative
262
and sum to one. Rounding every rank mean to
263
within ϵ costs at most ϵ at every budget.
264
4.1 Two columns that settle GPQA
265
Return to Figure 1. Below are three rounded
266
columns from the archive. Cover the first one.
267
Judge 29 30 31
Athene 48.32 48.27 48.21
Nemotron 47.24 47.32 47.39
268
Extrapolating one step from 30 and 31 gives 48.15
269
and 47.46. The other eleven estimates are at most
270
45.91. Why trust the 0.69 pp gap? Equation 1 gives
271
an exact remainder,
272
2F31 − F30 = F32 +
x2 − x3
496
.
273
Since grades lie in [0, 1], this costs at most 100/496
274
pp per judge. Rounding adds at most 3 · 0.005
275
pp. Subtract twice the combined error from 0.69.
276
Athene must win by at least 0.256 pp.
277
Now uncover 29. We can cancel rank two,
278
F29 − 3F30 + 3F31 = F32 +
x4 − x3
4960
.
279
The estimates become 48.14 and 47.45, with all
280
others at most 45.92. The gap stays the same but
281
the error falls to 100/4960 + 7 · 0.005 pp. The 282
guaranteed lead rises to 0.579 pp. Both calculations 283
use the same answers for which the first sixteen 284
columns left the choice open. 285
How many late columns? For 1 ≤ m < T the 286
following finite difference gives an estimate, 287
Hm =
m
∑︂
s=1
(−1)s+1
(︃
m
s
)︃
FT−s. 288
The exact error is 289
FT − Hm = (−1)m xm+1 − xm
(︁T
m
)︁ . 290
Indeed, when excluding s answers, rank i + 1 or 291
worse wins precisely if all first i ranks are excluded. 292
This has probability
(︁s
i
)︁
/
(︁T
i
)︁
. Thus 293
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
)︁. 294
Taking the mth forward difference at zero leaves 295
only the i = m term. With reporting error at most e, 296
add (2m − 1)e to the absolute error bound. At T = 297
32 and e = 0.005 pp, two, three and four columns 298
cost at most 0.217, 0.056, 0.078 pp respectively, 299
rounding up. Using a fourth column in this formula 300
amplifies rounding. A reader can always ignore it. 301
4.2 Reading a table with missing budgets 302
Suppose the table gives interval [ls, hs] at each 303
reported size s. For a judge, make one variable 304
xi ∈ [0, 1] for each rank. Impose 305
ls ≤ wsx ≤ hs 306
and minimize and maximize wKx at the user’s 307
budget. Call these two numbers Lj, Uj for judge j. 308
An upper bound on the loss from choosing j is 309
ρj = max{0, max
i̸=j
Ui − Lj}. 310
A strict certificate requires Lj > maxi̸=j Ui. A 311
certificate within 0.1 pp allows ρj ≤ 0.001. If the 312
bound is too wide, request another column. 313
Can the extreme judges coexist? Yes, for a re- 314
port giving only T, the common pass rate F1 and 315
rational intervals for printed accuracies. Allow any 316
number of binary rows with arbitrary strict rank- 317
ings. Then ρj is the exact worst loss for that report. 318
Every judge could attain its own bound on the same 319
questions. 320
4
Proof. Choose any rational feasible profile x for
321
each judge. Write Si =
∑︁i
h=1 xh and S0 = 0.
322
Draw one u uniformly in [0, 1), shared across
323
judges. Put the following grade at rank i,
324
yi = ⌊Si + u⌋ − ⌊Si−1 + u⌋.
325
This is zero or one with mean xi. Summing gives
326
exactly ⌊TF1 + u⌋ passes for every judge. Give
327
each the same slots with this many passes and order
328
them to realize its own grades. All breakpoints of
329
u are rational, as are the optimizing profiles of this
330
rational linear program. Clear denominators to get
331
equally weighted rows. Thus the lowest value for j
332
and the highest for any rival are jointly attainable.
333
□
334
With literal rounding the worst loss is a supre-
335
mum (Appendix K). Known question counts or
336
pass histograms can narrow the possibilities. On
337
fixed GPQA rows we instead supplied actual com-
338
pletions.
339
What the reader can check. The auditor gives
340
a profile attaining each bound and rational coef-
341
ficients proving it by linear combination of the
342
reported constraints. Neither check needs a solver.
343
For random replay estimates the input intervals
344
must also cover sampling error.
345
4.3 Which columns should a lab print?
346
Fix a set of columns, exact F1 and a rounding al-
347
lowance of 0.005 pp per entry. Let BK be the
348
smallest possible worst absolute error estimating
349
one judge’s FK over all reports and binary pan-
350
els of arbitrary size. This differs from ρj, which
351
concerns a given table.
352
Theorem 2 (decision loss). For even T and at
353
least two judges, the smallest worst-case loss of a
354
deterministic choice at K is 2BK. This holds even
355
with half the slots passing on every row.
356
Choosing the largest estimate costs at most 2BK.
357
For the lower bound give every judge the same re-
358
port and place opposite extremes on two of them
359
(Appendix G). Even revealing every indexed pair
360
total alongside powers of two through 64 can leave
361
worst-case loss above 7.7 pp at K = 50 on syn-
362
thetic pools (Appendix G).
363
Theorem 3 (column count). For fixed locations
364
the fewest rounded columns beyond F1 giving
365
maxK BK ≤ 0.05 pp is ten at T = 32 and eleven
366
at T = 64. The latter has a unique minimizer of
367
T m Error (pp) Worst K
32 5 1.581763 32
32 9 0.053711 4
32 10 0.022237 7
64 10 0.050428 9
64 11 0.030805 5
Table 1: Exact minimax designs for rounded accuracies
given F1. Worst absolute errors are rounded up. Each
displayed size has a unique best fixed grid.
maxK BK, 368
2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63. 369
This grid omits 64 but guarantees decision loss at 370
most 0.062 pp at any budget (Table 1). The last 371
observation nearly isolates rank one. The others 372
help remove the effect of rank two. 373
How we verify the optimum. For exact reports, 374
moving an observation toward a missing budget 375
without crossing another observation cannot hurt 376
recovery there. The analogous claim is false with 377
rounding. Our proof uses the exact result to lower- 378
bound whole ranges of choices and adds a pertur- 379
bation valid throughout each range. Appendix H 380
proves the ordering lemma and describes the finite 381
certificates. Arithmetic verification relies on that 382
lemma. 383
5 What a reader can certify 384
5.1 Two tables already in print 385
Our targeted screen found two recent preprints giv- 386
ing usable finite-pool expectations. Common al- 387
ternatives include sampled replays, plots without 388
numerical tolerances and pass@K for a generator. 389
These require different inputs or measure a differ- 390
ent quantity. We allow one unit of the last printed 391
place in either direction in both audits. 392
Choosing a rubric. Abdaljalil et al. (2026, Ta- 393
ble 8) compare Lenient, Moderate and Strict rubrics 394
on 20 prompts with 256 responses each. The 395
columns labeled Predicted integrate subset draws 396
and score ties. Moderate wins at two. Strict wins 397
at each displayed size from four onward. We allow 398
0.01 quality point of error on a 0–100 scale and use 399
a common but unknown F1. 400
Which column one reads already matters at four. 401
Their Observed replay scores favor Moderate over 402
Strict, 29.60 to 28.08. Their Predicted expectations 403
favor Strict, 29.16 to 29.04. Our question concerns 404
the latter quantity at sizes the authors did not print. 405
5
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
Strict must win at every size from six to 256.
406
At six, for example, Strict scores at least 29.8149
407
and Moderate at most 29.7977. The independent
408
intervals settle 245 of 247 missing decisions. An-
409
other table reports how frequently candidates tie at
410
the top. At least half the prompts have 125 or more
411
top ties under Moderate. Combining that constraint
412
with the five possible score levels proves that Strict
413
also wins at five (Appendix I).
414
At three our tool leaves the choice open. We
415
give two explicit panels of the stated dimensions,
416
common grades, tie sizes and reported frequency
417
statistics that reproduce the 24 printed expectations
418
to the stated precision and have different winners.
419
Moderate scores 28.578 in both. Strict scores either
420
28.525 or 28.592. This is an unavoidable but small
421
ambiguity on these prompts. We have no evidence
422
of a deployment decision by the authors.
423
Changing an instruction. Wang et al. (2026, Ta-
424
ble 7) report 15 changes in selection accuracy on
425
64-slot pools at K = 4, 16, 64. The change in
426
grade at a rank lies in [−1, 1] and is zero on aver-
427
age over ranks. Only 22 of 900 missing signs are
428
certified. For Sky-Qwen3 on Algorithm the loss
429
at 16 is 4.22 pp. Losses at 15 and 17 must exceed
430
0.96 and 1.16 pp respectively. At 32 the bounds
431
span both signs. Here we make no claim about how
432
many of the unresolved signs truly can reverse.
433
5.2 Would a different table help?
434
MATH. We specified a test before joining new
435
panels from an existing archive (Borobia et al.,
436
2026b,a,c). M1 and M7 have 1,000 and 733 sepa-
437
rate questions, 32 answers generated by Qwen2.5-
438
1.5B-Instruct and Qwen2.5-Math-7B respectively,
439
and four and two judges. Both include PRM and
440
Skywork 8B. Two smaller Llama panels reuse ear-
441
lier GSM8K and MATH questions. We knew prior
442
source results. We locked decisions from powers
443
of two before opening omitted budgets. We fixed
444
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
all five-column layouts in advance. We later proved 445
that Design minimizes worst accuracy error with 446
five columns. 447
Changing (2, 4, 8, 16, 32) to (2, 5, 10, 20, 30) 448
certifies more decisions on both new MATH pan- 449
els, also within each half separately (Table 2). 450
Among the 22 sizes absent from both tables, cer- 451
tified choices rise from 12 to 20 on M1 and from 452
12 to 21 on M7. At 25 on M1 the original table 453
allows up to 3.25 pp loss. The new one certifies 454
a winner (Figure 2). At three the original gives a 455
smaller bound. 456
Translation. The prespecified replication on 457
WMT22 failed. With three reported sizes, the de- 458
signed grids lower the largest bound from 64.36 459
to 11.02 pp compared with (2, 4, 8). Both certify 460
just the nine printed decisions out of 39. Neither 461
certifies a single omitted choice within 0.1 pp. Two 462
grids including the endpoint also fail. 463
Interpolation already chose correctly. Lin- 464
ear and log-linear interpolation, extending the fi- 465
nal value as a constant, picked a winner at every 466
budget on all these panels. On all four math and 467
reasoning panels, the leader at two also remains 468
optimal throughout. These are easy choices. An un- 469
informative report can still hurt. With only F1, F2 470
on WMT22, every metric’s full-budget interval is 471
[0, 1]. Our prespecified rule minimizes ρj, resolv- 472
ing ties alphabetically. On Chinese to English this 473
picks COMET-QE at 14, losing 7.79 pp against 474
COMETKiwi. Keeping the leader at two loses 475
nothing. With a vacuous bound we recommend 476
abstention. Any forced choice remains uncertified. 477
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
6 What does reporting cost in practice?
478
6.1 When does the winner change?
479
The actual leaderboards. On each of the five
480
PPE tasks, the original pair winner also wins at 32.
481
Choosing by expected score over legal rematchings
482
or by mean within-row AUC gives the same answer.
483
We use all rows, the released error policy and the
484
original 13 judges.
485
Why distinguish three ways of testing pairs?
486
Consider a row with one passing answer among 32.
487
Only 31 of 496 possible pairs contain both grades.
488
A row with sixteen passes has 256 such pairs. PPE
489
tests five mixed pairs on either row. AUC uses all
490
mixed pairs but gives each row equal weight. Un-
491
der F2, the second row gets over eight times the
492
weight of the first in comparing judges. On IFEval
493
the released test and AUC pick InternLM2-7B. F2
494
picks Nemotron, which trails by 4.49 pp at 32 on
495
the same 512 rows.
496
In a retrospective census we examined 589
497
within-panel judge pairs across 16 panels from PPE,
498
AceMath, RewardBench 2 and an archive of veri-
499
fier scores (Appendix K). Of these, 525 maintain a
500
weak order at all budgets from two up. Only two
501
of the 64 crossing pairs lead by at least one point in
502
both directions. No reversal clears a 95% prompt
503
bootstrap band simultaneous over judges and bud-
504
gets within its panel. The panels share judges and
505
form a convenience sample.
506
Figure 3A repeats the IFEval comparison after
507
excluding the two rows with scoring errors. The
508
loss rises from 4.49 to 4.71 pp. Adding three Sky-
509
work Reward V2 judges on the same 510 rows
510
eliminates the loss. The new 8B Llama 40M vari-
511
ant leads at both budgets (Skywork AI, 2025a,b,e).
512
In a separate four-task prediction exercise, we pre- 513
dicted loss below one point on each task. GaoKao 514
violated it with up to 1.52 pp. 515
The weight of a question. On a 1,000-question 516
MATH panel (M1), Skywork leads PRM by 1.02 517
pp on mean AUC across the 739 mixed questions, 518
with a 95% interval spanning zero. Weighting by 519
mixed-pair frequency puts PRM ahead by 0.09 pp 520
at two. Selecting from all 32 gives PRM a 5.46 521
pp lead (Figure 3B). We predicted the direction of 522
growth before revealing later budgets. The gain 523
from using a different summary on new questions 524
was inconsistent (Appendix M). 525
6.2 How often is a correct guess provable? 526
Interpolation gets all 515 right. For each census 527
panel print only F1 exactly and the columns at 528
powers of two, rounded to two decimal places in 529
percent. At each omitted size pick the judge with 530
the largest interpolated accuracy. Both linear and 531
log-linear interpolation recover the unique winner 532
at every omission across the 16 panels. This is a 533
retrospective count. No measured accuracy gain 534
over either heuristic is possible here. 535
Only 251 follow from the numbers. Use Sec- 536
tion 4.2 to ask whether the same report permits a 537
different answer. For 264 of 515 choices it does. 538
At 183 of them, any deterministic choice can lose 539
more than one point on a compatible panel. These 540
are individual possibilities, one budget at a time. 541
We fix the table and pass rate. The alternative ques- 542
tions, their number and their pass counts can differ 543
from those in the archive. 544
For example, at 25 on IFEval, InternLM2-7B 545
beats its 20B counterpart by 0.88 pp. Both rules 546
pick 7B. But the report allows 7B as low as 61.06 547
7
and 20B as high as 68.20 (rounded). Our construc-
548
tion puts these extremes on common answers. No
549
choice guarantees loss below 7.13 pp.
550
When would a stronger report matter? Com-
551
pare the measured winner’s lead with the simulta-
552
neous 95% paired prompt bootstrap half-width b
553
within its panel. The short table certifies a strict
554
winner if its guaranteed lead l = Lj − maxi̸=j Ui
555
is positive.
556
Full-data lead
Short table ≤ b > b
Unresolved 244 20
Certified 213 38
557
Only 58 measured leads clear the band. The table
558
leaves 20 of these open, all sizes 20–29 on M1
559
and M7. Conversely, 213 certified winners have
560
leads inside the band. The budgets are strongly
561
dependent.
562
On the same 22 omissions per panel at width
563
32, moving from Powers to Design raises strict
564
certificates from 138 to 193 out of 242. It cuts the
565
number where every choice risks more than one
566
point from 74 to 21. But requiring l > b raises
567
the count only from two to 15, all on three panels.
568
This stronger test needs information about prompt
569
uncertainty beyond the table (Appendix K).
570
Would simpler spacing do? On the four panels
571
in Table 2, compare only the 20 sizes per panel
572
missing from all three reports. Powers, Even and
573
Design certify 54, 70 and 75 strict winners out of
574
80. Even and Design certify all 45 winners whose
575
measured gap clears b. Even guarantees l > b
576
more often than Design (34 versus 15). Minimizing
577
worst accuracy error need not maximize the number
578
of decisions a table settles.
579
Would a shape assumption help? Only 16 of
580
the 120 measured grade profiles are nonincreasing
581
in rank. Even on these 16, giving the reader mono-
582
tonicity, the pass-count histogram and exact F1, F2
583
leaves a median full-budget half-range of 9.25 pp
584
(Appendix J).
585
7 Related work
586
Pairwise tests can predict reranking performance
587
(Zhou et al., 2025; Malik et al., 2026), and their
588
limitations are well documented (Wen et al., 2025).
589
Dorner et al. (2026) relate selection from fresh
590
draws to a full ROC curve and give opposite limits
591
compatible with close early observations. Viola
592
(2026) bounds decision regret at fixed evaluator 593
agreement, including PPE. Wang et al. (2026, Ap- 594
pendix A) relate F2 to AUC and discuss why the 595
relation fails later. Theorem 1 holds the candidates 596
fixed and asks what survives even given every bal- 597
anced matching and its pooled total. It character- 598
izes all identifiable averages, including nonlinear 599
functions of the grade order. 600
Arbitrary rankings under different voting rules 601
have a long history (Saari, 1986). Here we rank 602
evaluators, each of which orders answers. The 603
circular argument relates to source-to-sink moves 604
(Pretzel, 1986; Develin et al., 2016). Sampled rec- 605
ommender metrics can reverse orderings (Krich- 606
ene and Rendle, 2020). With pass@K one asks 607
whether any answer passes. Fixed rollout counts 608
constrain moments of a latent success distribu- 609
tion (Dewasurendra, 2026; Singh and Singh, 2026). 610
Here the grades of all available answers are known. 611
The unknown is how a judge orders them. We build 612
on optimal recovery (Ettehad and Foucart, 2021) 613
to select and audit noisy observations of finite rank 614
means. 615
8 Conclusion 616
In these archives interpolation picked every winner 617
from powers of two. The numbers alone forced 618
fewer than half of those choices. Even on fixed 619
GPQA answers sixteen early columns left the win- 620
ner open while two late ones settled it. 621
Print the target column when known. For reuse 622
publish mean grade by rank, the tie rule and paired 623
prompt uncertainty. If only a short report exists, 624
check whether a claim follows from its numbers. 625
A reliable guess on these answers can still fail on 626
new prompts. 627
Limitations 628
Our constructions permit arbitrary scalar orders. 629
The extreme score movements and the score-aware 630
pairing demonstrate logical possibilities. They pro- 631
vide no estimate of manipulation or typical model 632
changes. Fixing pairings before inspecting scores 633
prevents score-aware rematching. The target as- 634
sumes fixed scores independent of the compet- 635
ing set and uniform subsets without replacement. 636
Joint judges, majority voting, fresh generations and 637
changes in prompt distribution are outside the guar- 638
antee. 639
The table-only guarantees allow arbitrarily many 640
synthetic questions. They can overstate uncertainty 641
8
when a reader knows the actual pool sizes and
642
grades. The optimal grids count columns at fixed
643
precision. A short table is useful for readers with
644
only published summaries. Releasing a machine-
645
readable curve is simpler when feasible. The two
646
published audits depend on the stated interpretation
647
of the printed values. Their applicability to other
648
tables is unknown.
649
The empirical panels reuse related public model
650
families and graders. Scoring errors, grading con-
651
ventions, unobserved truncation, duplicate answers
652
and limited coverage can affect small gaps. The
653
masked analyses use existing public data. We can-
654
not rule out training overlap. Bootstrap intervals
655
are approximate, particularly for discontinuous se-
656
lection. No population prevalence follows from
657
this collection.
658
References
659
Samir Abdaljalil, Erchin Serpedin, and Hasan Kur-
660
ban. 2026. Best-of-N selection with discrete
661
judges: Exact analysis and rubric design. Preprint,
662
arXiv:2612.10757. Preprint, version 1. Appendix J.6,
663
Tables 7 and 8.
664
Allen Institute for AI. 2025a. reward-bench-2-results.
665
Hugging Face dataset, revision b19c703.
666
Allen Institute for AI. 2025b. RewardBench 2 Evalua-
667
tion Dataset. Hugging Face dataset, revision 7ff0885.
668
Jacob Austin, Augustus Odena, Maxwell Nye, Maarten
669
Bosma, Henryk Michalewski, David Dohan, Ellen
670
Jiang, Carrie Cai, Michael Terry, Quoc Le, and
671
Charles Sutton. 2021. Program Synthesis with Large
672
Language Models. arXiv:2108.07732.
673
Hector Borobia, Elies Seguí-Mas, and Guillermina
674
Tormo-Carbó. 2026a. Quantized reward-model veri-
675
fiers in Best-of-N: candidate pools and verifier scores.
676
Hugging Face dataset, revision eaa2378.
677
Hector Borobia, Elies Seguí-Mas, and Guillermina
678
Tormo-Carbó. 2026b. Quantized reward-model ver-
679
ifiers in Best-of-N mathematical answer selection:
680
accuracy, memory and value retention. Manuscript
681
submitted to Neurocomputing.
682
Hector Borobia, Elies Seguí-Mas, and Guillermina
683
Tormo-Carbó. 2026c. quantized-verifiers-bon: Code,
684
analysis plans and analysis scripts. GitHub reposi-
685
tory, tag v1.0-submission.
686
Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian,
687
Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias
688
Plappert, Jerry Tworek, Jacob Hilton, Reiichiro
689
Nakano, Christopher Hesse, and John Schulman.
690
2021. Training Verifiers to Solve Math Word Prob-
691
lems. arXiv:2110.14168.
692
Mike Develin, Matthew Macauley, and Victor Reiner. 693
2016. Toric partial orders. Transactions of the Amer- 694
ican Mathematical Society, 368(4):2263–2287. 695
Pahan Dewasurendra. 2026. Extrapolation Is an As- 696
sumption: Sharp Limits for Pass@k Forecasting. 697
Preprint, July 24. 698
Florian E. Dorner, Yatong Chen, André F. Cruz, and 699
Fanny Yang. 2026. ROC-n-reroll: How verifier im- 700
perfection affects test-time scaling. In International 701
Conference on Learning Representations. 702
Mahmood Ettehad and Simon Foucart. 2021. Instances 703
of Computational Optimal Recovery: Dealing with 704
Observation Errors. SIAM/ASA Journal on Uncer- 705
tainty Quantification, 9(4):1438–1456. 706
Markus Freitag, Ricardo Rei, Nitika Mathur, Chi-kiu Lo, 707
Craig Stewart, Eleftherios Avramidis, Tom Kocmi, 708
George Foster, Alon Lavie, and André F. T. Martins. 709
2022. Results of WMT22 metrics shared task: Stop 710
using BLEU – neural metrics are better and more 711
robust. In Proceedings of the Seventh Conference 712
on Machine Translation (WMT), pages 46–68, Abu 713
Dhabi, United Arab Emirates (Hybrid). Association 714
for Computational Linguistics. 715
Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, 716
Anastasios N. Angelopoulos, Jiantao Jiao, Banghua 717
Zhu, Joseph E. Gonzalez, and Ion Stoica. 2025. How 718
to Evaluate Reward Models for RLHF. In Interna- 719
tional Conference on Learning Representations. 720
Ira Gessel and Gérard Viennot. 1985. Binomial deter- 721
minants, paths, and hook length formulae. Advances 722
in Mathematics, 58(3):300–321. 723
Cheng Gui, Yihua Shao, Lei Li, Jingcai Guo, and 724
Maolin Wang. 2026. Whether or Where? Tail Cal- 725
ibration Signals Finite-Budget Reward Hacking in 726
Best-of-N Selection. arXiv:2610.34375. 727
Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, 728
Zhen Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie 729
Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan 730
Liu, and Maosong Sun. 2024. OlympiadBench: A 731
Challenging Benchmark for Promoting AGI with 732
Olympiad-Level Bilingual Multimodal Scientific 733
Problems. In Proceedings of the 62nd Annual Meet- 734
ing of the Association for Computational Linguistics 735
(Volume 1: Long Papers), pages 3828–3850. 736
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul 737
Arora, Steven Basart, Eric Tang, Dawn Song, and Ja- 738
cob Steinhardt. 2021. Measuring Mathematical Prob- 739
lem Solving With the MATH Dataset. In Proceedings 740
of the Neural Information Processing Systems Track 741
on Datasets and Benchmarks, volume 1. 742
Arian Hosseini, Xingdi Yuan, Nikolay Malkin, Aaron 743
Courville, Alessandro Sordoni, and Rishabh Agar- 744
wal. 2024. V-STaR: Training verifiers for self- 745
taught reasoners. In First Conference on Language 746
Modeling. Also available as arXiv:2402.06457, 747
doi:10.48550/arXiv.2402.06457. 748
9
Kevin Jamieson and Ameet Talwalkar. 2016. Non-
749
stochastic Best Arm Identification and Hyperparame-
750
ter Optimization. In Proceedings of the 19th Interna-
751
tional Conference on Artificial Intelligence and Statis-
752
tics, volume 51 of Proceedings of Machine Learning
753
Research, pages 240–248.
754
Zohar Karnin, Tomer Koren, and Oren Somekh. 2013.
755
Almost Optimal Exploration in Multi-Armed Bandits.
756
In Proceedings of the 30th International Conference
757
on Machine Learning, volume 28 of Proceedings of
758
Machine Learning Research, pages 1238–1246.
759
Walid Krichene and Steffen Rendle. 2020. On Sampled
760
Metrics for Item Recommendation. In Proceedings
761
of the 26th ACM SIGKDD International Conference
762
on Knowledge Discovery and Data Mining, pages
763
1748–1757.
764
Aitor Lewkowycz, Anders Andreassen, David Dohan,
765
Ethan Dyer, Henryk Michalewski, Vinay Ramasesh,
766
Ambrose Slone, Cem Anil, Imanol Schlag, Theo
767
Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy
768
Gur-Ari, and Vedant Misra. 2022. Solving Quantita-
769
tive Reasoning Problems with Language Models. In
770
Advances in Neural Information Processing Systems,
771
volume 35.
772
Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai
773
Fan. 2024. MARIO: MAth Reasoning with code
774
Interpreter Output – A Reproducible Pipeline. In
775
Findings of the Association for Computational Lin-
776
guistics: ACL 2024, pages 905–924.
777
Chris Yuhao Liu, Liang Zeng, Yuzhen Xiao, Jujie He, Ji-
778
acai Liu, Chaojie Wang, Rui Yan, Wei Shen, Fuxiang
779
Zhang, Jiacheng Xu, and Yang Liu. 2026. Skywork-
780
Reward-V2: Scaling Preference Data Curation via
781
Human-AI Synergy. In International Conference on
782
Learning Representations.
783
Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and
784
Lingming Zhang. 2023. Is Your Code Generated
785
by ChatGPT Really Correct? Rigorous Evaluation
786
of Large Language Models for Code Generation. In
787
Advances in Neural Information Processing Systems,
788
volume 36.
789
LMArena. 2024. ppe-result-data. Hugging Face dataset,
790
revision e12638f.
791
LMArena. 2026. PPE: Scoring implementation.
792
GitHub repository, revision d10a92f.
793
Saumya Malik, Valentina Pyatkin, Sander Land, Jacob
794
Morrison, Noah A. Smith, Hannaneh Hajishirzi, and
795
Nathan Lambert. 2026. RewardBench 2: Advancing
796
Reward Model Evaluation. In International Confer-
797
ence on Learning Representations.
798
Albert W. Marshall, Ingram Olkin, and Barry C. Arnold.
799
2011. Inequalities: Theory of Majorization and Its
800
Applications, second edition. Springer.
801
Duy M. H. Nguyen, Archiki Prasad, Elias Stengel-Eskin, 802
and Mohit Bansal. 2025. LASeR: Learning to adap- 803
tively select reward models with multi-arm bandits. 804
In Advances in Neural Information Processing Sys- 805
tems, volume 38. 806
NVIDIA. 2025. AceMath-RewardBench. Hugging 807
Face dataset, revision 4dcc58e. 808
Oliver Pretzel. 1986. On reorienting graphs by pushing 809
down maximal vertices. Order, 3(2):135–153. 810
David Rein, Betty Li Hou, Asa Cooper Stickland, Jack- 811
son Petty, Richard Yuanzhe Pang, Julien Dirani, Ju- 812
lian Michael, and Samuel R. Bowman. 2024. GPQA: 813
A Graduate-Level Google-Proof Q&A Benchmark. 814
In First Conference on Language Modeling. 815
Donald G. Saari. 1986. Symmetry, voting, and social 816
choice. Discussion Paper 712, Northwestern Univer- 817
sity. 818
Pranav Singh and Prashant Singh. 2026. What 819
Fixed-Rollout pass@k Evaluations Can Identify. 820
arXiv:2609.09245. 821
Skywork AI. 2025a. Skywork-Reward-V2-Llama-3.1- 822
8B. Hugging Face model card, revision cba2f84. 823
Skywork AI. 2025b. Skywork-Reward-V2-Llama- 824
3.1-8B-40M. Hugging Face model card, revision 825
412c425. 826
Skywork AI. 2025c. Skywork-Reward-V2-Llama-3.2- 827
1B. Hugging Face model card, revision b755d39. 828
Skywork AI. 2025d. Skywork-Reward-V2-Qwen3- 829
1.7B. Hugging Face model card, revision e51ea3e. 830
Skywork AI. 2025e. Skywork-Reward-V2-Qwen3-8B. 831
Hugging Face model card, revision 6f19fde. 832
Yuhe Sui and Yingzhi Tang. 2026. Certify the Decision, 833
Not Every Score: Exact Top-k Selection from Few 834
Evaluations. arXiv:2610.14996. 835
Michele Viola. 2026. Ninety-Six Percent Correct: What 836
an Evaluator’s Agreement with Reality Guarantees 837
About Decision Regret. arXiv:2611.41627. 838
Xiaoyang Wang, Tianrui Wang, and Christo- 839
pher C. Yang. 2026. The Harm Audits Can’t 840
See: How Reward-Model Bias Reaches Users. 841
arXiv:2612.02240. 842
Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, 843
Abhranil Chandra, Shiguang Guo, Weiming Ren, 844
Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max 845
Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang 846
Yue, and Wenhu Chen. 2024. MMLU-Pro: A More 847
Robust and Challenging Multi-Task Language Un- 848
derstanding Benchmark. In Advances in Neural In- 849
formation Processing Systems, volume 37. 850
10
Xueru Wen, Jie Lou, Yaojie Lu, Hongyu Lin, Xing Yu,
851
Xinyu Lu, Ben He, Xianpei Han, Debing Zhang, and
852
Le Sun. 2025. Rethinking Reward Model Evaluation:
853
Are We Barking up the Wrong Tree? In International
854
Conference on Learning Representations.
855
Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng
856
Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong,
857
Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui,
858
Qi Zhang, and Xuanjing Huang. 2025. RMB: Com-
859
prehensively Benchmarking Reward Models in LLM
860
Alignment. In International Conference on Learning
861
Representations.
862
Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha
863
Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and
864
Le Hou. 2023. Instruction-Following Evaluation for
865
Large Language Models. arXiv:2311.07911.
866
A Checking the two rankings
867
A.1 Independent orders on GPQA
868
Choose any two rankings of the 13 judges.
869
1. A single rematching of the original occur-
870
rences gives the first ranking on the archived
871
scores.
872
2. A completion gives the second ranking at 32.
873
It preserves both additional summaries and
874
every score used by every such rematching.
875
Both winners can lead by at least 5 pp. Each test
876
works with every completion we construct, giv-
877
ing (13!)2 combinations. This counts possibilities.
878
Their likelihood is a separate question.
879
Fix the scores and change the opponents.
880
Within each row hold the passing slots in place.
881
Permute failing slots separately on each side of the
882
display, preserving the histogram of how often ex-
883
act slot pairs repeat. The same test goes to every
884
judge. This uses 4,330 distinct slots out of 16,384.
885
There are 9,550 legal choices summed over rows.
886
For each possible leader our certificate gives a
887
base test on which it is 139 decisions ahead of
888
twelve tied rivals. For each rival there are eleven
889
row changes, each giving that judge one extra win
890
and changing no other count. All 132 rows are
891
distinct. Give the desired runner-up eleven changes,
892
the next rival ten, and so on down to zero. The
893
winning gap is 128/2560 = 5%. Adjacent ranks
894
below second are separated by just one decision.
895
This guarantee is sharp. For each ordered pair
896
of judges, sum the largest attainable advantage on
897
each row. The smallest of these 156 bounds is 139.
898
Request the corresponding judges in first and last
899
place. Eleven decisions are needed between second
900
and last, leaving at most 128 for the winner’s lead.
901
A certificate for the entire order. Let cj = 902
512F32, possibly fractional because of ties. Each 903
judge admits at least 48 disjoint swaps gaining 904
one unit each, and separately at least 50 losing 905
one each. Assign the judges integer parts ⌊cj⌋ of 906
203, 204, . . . , 214 from last to runner-up, and 241 907
for the leader. The archived integer parts range 908
from 198 to 246. At most 43 swaps per judge suf- 909
fice. The smallest first-place difference over these 910
assignments is 157/6 units, or 5.11 pp. The small- 911
est adjacent difference is 1/6 unit. 912
We check all 13 placements for each of 13 913
judges. Combining the 169 checks is valid because 914
columns can vary independently. No swap touches 915
a score error row, a repeated prompt–answer text, a 916
displayed slot or a tie block. At most 86 of 16,384 917
entries per judge change, but each moves from one 918
extreme to the other. The checks below also cover 919
a same-generator variant. 920
A.2 Checking the certificates 921
Original test. We pin the PPE result archive and 922
board (LMArena, 2024, 2026). Align question and 923
generator keys, verify identical grade vectors and 924
displayed pairs across models and check agreement 925
of all files with answer text. Exclude the verbosity 926
control. As in the source scorer replace each error 927
by the minimum valid value in its model file. This 928
affects four cells. For every allowable assignment 929
count passing wins using the right-hand tie rule. 930
The original assignments reproduce the board. 931
For each row form the sorted set of joint credit 932
vectors. A vector contains the 13 models’ inte- 933
ger wins, zero to five each. Distinct assignments 934
giving the same vector are interchangeable for ex- 935
istence. Across rows there are 5,769 such vectors 936
after within-row deduplication. Sort the rows lexi- 937
cographically by these sets. The 32,862-byte proof 938
supplies the ordinals of the base and optional alter- 939
native vector in each row for each leader. Check 940
the base differences, then subtract the two vectors 941
on each switch row. The verifier allows a common 942
shift to all counts plus one extra win for a single 943
rival. The common shift is zero for all 13 · 132 944
switches. Verify the counts and the upper bound 945
described in the text. No integer optimizer is re- 946
quired. 947
How large a change? In a separate cost calcula- 948
tion, overtaking the released leader with the runner- 949
up requires rematching at least 19 rows. Reversing 950
the full order takes 169. Resolve the released tie 951
11
by fixed priority before reversing. With the same
952
score access, one could instead drop 12 or 93 rows,
953
respectively, or replace 5 or 43 rows with second
954
copies of retained rows. Only rematching leaves
955
exposure intact. These are different interventions.
956
The number of changed rows alone does not put
957
them on equal footing. Giving half credit for ties
958
on the original test permits a sharp guaranteed first-
959
place lead of 267/5120, about 5.21 pp, across all
960
orders.
961
Score exchanges. Freeze the 4,330 distinct
962
slots used by original comparisons, all repeated
963
whitespace-normalized prompt and answer pairs
964
and all rows with any score error, 4,445 slots in the
965
union. For each model enumerate pairs of eligible
966
unique extrema. Require equal pass counts and
967
equal grades of the exchanged slots. A swap must
968
place the high score strictly above the other row’s
969
maximum and the low one below the first row’s
970
minimum. It must change one row’s expected top
971
grade by a full unit and the other’s by zero. We
972
verify both possible display sides on every edge.
973
All tie blocks and unedited scores remain fixed.
974
Sort by increasing absolute difference of ex-
975
changed scores and then by row and slot indices.
976
Take disjoint pairs greedily for each sign separately.
977
Recheck simultaneous exchanges and the score
978
multiset by pass count and grade, and integrate
979
top ties with rational arithmetic. With the added
980
constraint of a common generator within each ex-
981
change we still obtain every order by setting the
982
integer parts to 210, . . . , 221, 231. The minimum
983
lead is 1.79 pp. The unrestricted generator proce-
984
dure also gives a common range of integer parts
985
286 through 308 on IFEval. The same sufficient cri-
986
terion falls short on MATH, MBPP+ and MMLU-
987
Pro. We make the joint empirical claim only on
988
GPQA.
989
A lower bound on exchanges. Among same-
990
grade swaps with an integer net change in each
991
judge’s total, 43 is necessary for guaranteeing a
992
five-point first-place gap for every permutation. A
993
swap moves one score up and another down, so the
994
total can move by at most one unit. Index judges
995
from zero in lexicographic archive order. Consider
996
the order from last to first
997
1, 9, 3, 2, 12, 11, 10, 6, 5, 4, 7, 0, 8.
998
Keep the bottom at its original total and increase
999
strictly by the least possible amount retaining each
1000
next judge’s original fractional part. Require a final 1001
jump of at least 25.6. This forces the top judge to 1002
improve by 85 units. With at most q exchanges per 1003
judge, the bottom could fall by q and the top rise by 1004
q, so 2q ≥ 85. The integer restriction is important. 1005
The tail gaps need only be positive. 1006
The sixteen-column test. Use the same eligible 1007
exchanges, with both signs allowed. A mixed- 1008
integer program selects disjoint row pairs for a 1009
target change while keeping every rounded mean 1010
fixed. The candidate exchanges induce linear 1011
changes in the mean grade at each rank. We store 1012
only ordinals of those effects among sorted groups 1013
of eligible swaps, with a second index inside a 1014
group. Verification uses no optimization. Recon- 1015
struct each exchange, check disjointness, check the 1016
pair invariants separately by sign and recompute 1017
(1) exactly on every resulting column. Round each 1018
percentage to nearest with ties to even. The differ- 1019
ences in Figure 1 are computed before rounding. 1020
Completion A uses ten and eight exchanges, B uses 1021
21 and 36. The proof requires feasibility alone. No 1022
minimality or probability claim is attached to these 1023
particular counts. 1024
The unrounded leads at three are 1.701227 and 1025
1.703964 pp to six decimals. If each model agreed 1026
to three decimal places across assignments, their 1027
leads could differ by at most 0.002 pp. Distin- 1028
guishing these two constructions does not prove 1029
identification at higher precision. 1030
B A balanced example for any number of 1031
judges 1032
For J ≥ 2 judges use J −1 pairs of rows, each with 1033
p = J + 1 slots of each grade. The following syn- 1034
thetic construction permits an arbitrary common- 1035
test order and an independent order holding simul- 1036
taneously at all budgets 3, . . . , 2p. It preserves 1037
even the total for each matching on each individual 1038
row and each judge’s pooled score distribution by 1039
grade. 1040
Index both grades by 1, . . . , p. On the first 1041
row of each pair give judge j grade sequence 1042
1 0p−11p−10, passing slot j first and failing slot 1043
j last. A perfect matching scores one win if it 1044
matches j to j, two otherwise. To break exactly a 1045
desired subset of the first J diagonals, cycle those 1046
indices with the spare index p. Give each judge any 1047
number from zero to J − 1 of extra wins, indepen- 1048
dently. This realizes the requested test order. Give 1049
all judges identical orders on the companion rows, 1050
12
with grade sequence (10)p.
1051
Move the first 10 of a focal row to the end. Its
1052
two changes cancel in every matching since the
1053
moved slots have equal degree. Move the compan-
1054
ion’s last 10 to its beginning. The companion’s
1055
grade sequence is unchanged. Use scores 3 and 2
1056
on the focal prefix, −1 and −2 on the companion
1057
suffix, all others distinct within (0, 1). Exchanging
1058
the two passing scores and the two failing scores
1059
implements the moves and preserves the pooled
1060
distributions.
1061
With wi = wKi the focal row loses
1062
w1 − wp−1 − wp + w2p−2 > 0
1063
for each K ≥ 3. Compare the first p−2 successive
1064
drops to the p − 2 drops starting at p. They de-
1065
crease weakly, with a strict initial drop. All judges
1066
start with identical grade sequences. Giving them
1067
distinct counts of moves sets the second order inde-
1068
pendently of the first. This example concerns row
1069
totals. Individual wins on every edge would reveal
1070
how many failures precede each pass and fix the
1071
entire grade sequence.
1072
B.1 Every nonempty set of solved questions
1073
Use a separate copy Ci, Di of the blocks from Sec-
1074
tion 2 on each row. Give the slots distinct integer
1075
scores decreasing across the entire sequence
1076
C1D1C2D2 · · · CnDn.
1077
Initially every row solves. To leave s solved, let
1078
r = n−s+1. For each i < r give row i the scores
1079
from Ci+1 in place of Ci, preserving grade and
1080
position within the block. Give row r the scores of
1081
C1. Leave every other block in place. For i < r,
1082
Di now outranks Ci+1, so exactly those r − 1 rows
1083
fail. Reindexing the rows of scores onto fixed slots
1084
of the same grades realizes any subset of size s. All
1085
matching totals remain a in each row.
1086
Conversely, even if the largest score occurs in
1087
multiple rows, one of its disclosed grades must oc-
1088
cur on top somewhere by strict within-row scoring.
1089
Thus at most 2n − 1 sets are possible. The largest
1090
possible range of full-pool accuracy given the two
1091
multisets is 1−1/n. Our report attains both bounds.
1092
With the same construction for each judge, their
1093
choices of solved sets are independent on the same
1094
answers.
1095
The two judges. For a row CD with T = 2m,
1096
let
1097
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
1098
Success requires sampling a leading pass or only 1099
trailing passes. Complementation gives 1 − 1100
Um−a(K) on DC. Average the two formulas with 1101
weights s/n, 1 − s/n. Setting n = m = 16 and 1102
a = 15, 14 respectively gives the following differ- 1103
ences in pp. 1104
Solved by A, B K = 2 3 8 32
16, 1 +3.23 +11.21 +41.40 +93.75
1, 16 +3.23 −1.79 −23.09 −93.75
1105
The supplemental patterns.py verifies all 32 1106
budgets directly by counting subsets, and verifies 1107
constancy across all matchings via identical rows 1108
or identical columns of each binary comparison 1109
matrix. This construction preserves only the stated 1110
reports. It does not preserve scores on specified 1111
pairs as in GPQA. 1112
C Proof of Theorem 1 1113
Recovering a circular grade order. Keep the 1114
number of rows and their labeled slots fixed. Each 1115
pass beats a suffix of the failures in strict score 1116
order. Consequently the number of failures preced- 1117
ing each pass determines the linear grade sequence, 1118
even though the order of the passes among them- 1119
selves may be unknown. Modulo N these counts 1120
instead specify gaps between cyclically consecu- 1121
tive failures, up to a common choice of origin. 1122
Averaging over uniformly paired copies reveals 1123
the sum of C across rows up to the known factor 1124
L/(PN). We first show how to read the circle on 1125
a single row. 1126
Let Aij be the win of pass i against failure j, 1127
and let qi be the sum across that pass’s grid row. 1128
Compare two tests that exchange the opponents of 1129
passes i, h between failures j, ℓ. They agree every- 1130
where else. Such tests exist because after reserving 1131
the two edges one can freely pair all remaining 1132
copies. Summing the observed differences over ℓ 1133
gives 1134
∑︂
ℓ
(Aij − Aiℓ − Ahj + Ahℓ) 1135
= N(Aij − Ahj) − (qi − qh). 1136
Reduction modulo N eliminates the unknown first 1137
term. Now N − qi counts failures above i. Place 1138
the N failures around a circle. Set a reference pass 1139
in an arbitrary gap. The recovered differences say 1140
how many failure positions away to put every other 1141
pass. Only the grades matter, so the order of passes 1142
within a gap is immaterial. For example, with three 1143
13
failures the counts zero and three both place a pass
1144
between the last and first failures. The report re-
1145
covers this gap but does not reveal on which side
1146
of the cut the pass lies. If either grade occurs once
1147
there is only one circle. This proves sufficiency.
1148
Why the increment is constant. Write R for a
1149
left rotation by one. Select any grade words u, v
1150
with the given counts and with first slot passing.
1151
Assign distinct scores to the labeled slots of two
1152
rows to realize (u, Rv). Compare this with (Ru, v),
1153
moving the first slot of row one to the end and the
1154
last slot of row two to the front. All other rows
1155
agree. For the additional score disclosure choose
1156
the first moved score above all others and the sec-
1157
ond below all others. Exchange those two numbers.
1158
Both belong to passes, so the two pooled multi-
1159
sets agree. Every indexed test loses L/P wins
1160
on row one and gains exactly L/P on row two,
1161
since only comparisons involving the moved slots
1162
change. The two reports are identical. Identifica-
1163
tion of the mean of f implies
1164
f(Ru) − f(u) = f(Rv) − f(v).
1165
This common increment is d1. The same construc-
1166
tion with both leading slots failing yields d0, ex-
1167
changing the roles of the two grades. A full rotation
1168
gives Pd1 +Nd0 = 0. The corresponding changes
1169
in C are −N and P, so f − (d0/P)C is constant
1170
around each circle.
1171
Linear weights. Rotate a leading slot of a grade
1172
that occurs at least twice. The remaining slots
1173
contain both grades. Swapping a pass and a fail-
1174
ure anywhere in this tail must leave the rotation
1175
increment unchanged. Their coefficients in that
1176
increment are successive differences of the original
1177
weights. Hence all such differences are equal. The
1178
converse follows from C =
∑︁
i(T − i)yi −
(︁P
2
)︁
.
1179
The two-slot case is immediate. In (1) only the first
1180
two weight vectors are affine. □
1181
D Randomization and new prompts
1182
The GPQA construction uses the reward scores
1183
to choose opponents. Under independent uniform
1184
draws from the distinct legal assignments on each
1185
row, the released runner-up strictly overtakes the
1186
leader about 1.4 times per million. Convolving
1187
the row differences and summing over rivals gives
1188
an upper bound of 1.514 per million for any strict
1189
overtake.
1190
Held-out choices. We choose a judge on four 1191
fifths of the prompts and measure its best-of-32 1192
accuracy on the remaining fifth. Over 20 five-fold 1193
partitions of PPE’s IFEval, two independent ran- 1194
dom tests choose different judges 25.59% of the 1195
time. On 6.91% of held-out rows one judge suc- 1196
ceeds and the other fails. Improvements and harms 1197
largely offset. Replacing one random test by its 1198
exact average increases accuracy from 64.45% to 1199
64.77%. On three of five tasks we observe no win- 1200
ner changes. 1201
Resampling the selection prompts can change 1202
the conclusion again. The gain from averaging 1203
falls to 0.018 pp when we bootstrap those prompts. 1204
Much of the apparent sensitivity to opponents de- 1205
pends on which prompts we drew. 1206
Protocol. For the random GPQA calculation re- 1207
tain multiplicities of distinct legal assignments, 1208
even if they lead to identical win counts. Each 1209
row contributes the distribution of an integer dif- 1210
ference in [−5, 5] for the specified pair of models. 1211
Convolve across rows and sum the probabilities 1212
of strictly positive differences against the released 1213
leader. Summing these tail probabilities across 1214
rivals gives the union bound. Uniformity is a sensi- 1215
tivity law conditional on the reported occurrences. 1216
Group equal prompts after whitespace normal- 1217
ization. Every split holds out all generators of each 1218
test prompt. Keep the same shuffled partitions and 1219
all the same models across methods. Break selec- 1220
tion ties by model identifier. Draw 1,024 common 1221
independent pairing files per task, compare all dis- 1222
tinct draws and average over folds weighted by 1223
held-out row count. Consider equal winner iden- 1224
tities to agree. Break ties using a single uniform 1225
random priority over slots shared by both selected 1226
judges on each held-out row. Integrate their correct- 1227
ness disagreement over that shared order exactly. 1228
For the prompt control resample selection clus- 1229
ters with replacement at fixed released opponents. 1230
These comparisons are exploratory. Repeated folds 1231
reuse questions. 1232
For a second analysis take two independent boot- 1233
strap draws of the selection prompts and two inde- 1234
pendent draws of the entire opponent file. Evaluate 1235
all four combinations. Copies of a prompt in a 1236
bootstrap draw reuse its file. Let DP , DO, D de- 1237
note the probabilities of different winners when 1238
changing just the prompt draw, just the opponent 1239
file, or both respectively. The interaction on this 1240
disagreement scale is DP + DO − D. This fol- 1241
14
lows by encoding the winner as a unit coordinate
1242
vector and using half the squared distance between
1243
independent copies as the disagreement indicator.
1244
The variance decomposition for two independent
1245
inputs leaves the interaction in both single-input
1246
resampling effects. Estimate with 16 independent
1247
batches of 128 draws per fold. On IFEval the three
1248
estimates are 65.61, 30.05 and 68.02 percent. This
1249
comparison resamples prompts even when evaluat-
1250
ing the opponent effect. The earlier 25.59% keeps
1251
the original selection sample.
1252
The prompt-only comparison at the released pair-
1253
ing gave 16.91% grade disagreement. With the
1254
bootstrap draw fixed and opponents varied, 27.64
1255
of the 30.05 points of winner disagreement are in-
1256
teraction by this identity. The gain from averaging
1257
opponents is 0.018 pp under prompt resampling
1258
and 0.32 pp conditional on the original folds. The
1259
two estimates use different laws for the selection
1260
sample.
1261
E Translation controls
1262
Use the WMT22 MQM segment scores (Freitag
1263
et al., 2022). Eligibility requires all metrics and
1264
grades for every retained machine output. Ex-
1265
clude references and the English–German outlier
1266
excluded by the archive. Keep duplicate slots and
1267
constant-grade segments. All six metrics score
1268
translations without a reference. The roster is
1269
COMETKiwi, COMET-QE, MATESE-QE, MS-
1270
COMET-QE-22, REUSE and UniTE-src.
1271
Group documents and equal normalized sources
1272
across directions before a deterministic hash split.
1273
Exclude components linked by source to later
1274
WMT years previously studied. The final split has
1275
201 history and 195 assessment components. We
1276
knew results from other years. Freeze the historical
1277
choices and three-column designs before creating
1278
the short tables on the assessment panel. Give each
1279
procedure its own rounded columns and the exact
1280
pass rate. Lock recommendations before revealing
1281
omitted values. Check actual outcomes against the
1282
intervals. A second implementation reconstructed
1283
all 252 curve cells and all fifteen table audits.
1284
Historical decisions use 164,484 metric reads
1285
across mixed segments. A homogeneous segment
1286
has known grade under any selection. Average seg-
1287
ments equally per direction and directions equally
1288
for the primary contrast. Bootstrap the linked as-
1289
sessment components jointly with 20,000 draws,
1290
centering the pairwise differences at the sample
1291
values and taking the 95th percentile of the max- 1292
imum absolute deviation across metrics, budgets 1293
and directions. On assessment, UniTE-src leads in 1294
English–German and COMETKiwi in the other di- 1295
rections. All three leaders persist from two through 1296
the full pool. 1297
The grids at widths 13, 15 and 14 are (2, 6, 12), 1298
(2, 7, 14) and (2, 6, 13). Choose these by com- 1299
paring recovery bounds on all triples containing 1300
two. The alternative evenly spaced grid includ- 1301
ing endpoints gives worst loss bound 15.62 pp, and 1302
(2, 4, T) gives 22.86 pp. The reporting test required 1303
both a lower maximum bound and an increase in 1304
certified choices, with no direction losing more 1305
than one. The historical choice test required a gain 1306
of at least one point with positive lower interval 1307
endpoint. Both failed. 1308
F Examples and the observation model 1309
How large can the ambiguity get? Read the two 1310
hexadecimal integers 1311
8D707E905E5B845E 1312
87607EA05ED7814F 1313
as 64-bit strings, most significant bit first. For each 1314
string y, write r for its left rotation by eight slots. 1315
Make two questions. Judge A’s grade orders are 1316
y, 1 − r and judge B’s are r, 1 − y. Every word 1317
has 32 passes. On the first question move the first 1318
eight labeled slots to the bottom, and on the second 1319
move the last eight to the top. Each moved block 1320
contains four passes. The change on every perfect 1321
matching is zero on each question. Each top grade 1322
for A is one and each for B is zero. 1323
For an integer check let ai be the sum of A’s four 1324
bits at position i and 1325
dk =
64
∑︂
i=1
(ai − 2)
(︃
64 − i
k − 1
)︃
. 1326
Check 5000|dk| <
(︁64
k
)︁
for k = 1, . . . , 16. A’s 1327
accuracy is 1/2 + dk/(4
(︁64
k
)︁
), and B’s is its com- 1328
plement. The maximum departure from half on this 1329
prefix is 0.004988 pp or less. Only the displayed 1330
means are equal at all these budgets. 1331
Many good ranks do not remove the ambiguity. 1332
Take T = 4d and three questions. For each of the 1333
following words replace a bit by d distinct slots of 1334
that grade. The first two words are 1100, 1010. The 1335
third can be either 1001 or 0110. The difference is 1336
a balanced rotation preserving all matching totals. 1337
15
Mean grades in the four blocks are (1, 1
3, 1
3, 1
3) or
1338
(2
3, 2
3, 2
3, 0). Both are nonincreasing and have AUC
1339
3/4. The full-budget gap is 1/3.
1340
Mixed-grade ties. With two passes scored 5 and
1341
1 and three failures scored 4, 3 and 2, half of the
1342
comparisons are wins for any equal-exposure file.
1343
Tying all five scores gives the same half-credit re-
1344
port. The expected top grade changes from 1 to 2/5.
1345
Tied credits can therefore break the circular-word
1346
lemma. For the constructions we need only the for-
1347
ward fact that a rotation at a tie boundary shifts each
1348
file by the same amount. Moving one complete tied
1349
block is equivalent to moving its members with a
1350
strict internal priority and restoring their ties. Their
1351
internal pair outcomes are unchanged and cancel.
1352
G Recovering a curve and selecting a
1353
judge
1354
Full statement of Theorem 2. Let S be the m
1355
reported locations in addition to the exact F1. Let
1356
each report have absolute error at most e, with
1357
e = 1/20000 for the printed percentages. Take
1358
the supremum over arbitrary mixtures of rows. Let
1359
D = S ∪ {1} and v(c) = wk −
∑︁
s∈D csws. The
1360
minimax error for the whole curve is maxk Bk,
1361
where
1362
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
1363
= max
z
wkz subject to
1364
∥z∥∞ ≤ 1
2, w1z = 0, |wsz| ≤ e (s ∈ S).
1365
For J ≥ 2 judges with independent permissible
1366
scores on common balanced pools of even width,
1367
the minimax loss relative to choosing the best judge
1368
at k is 2Bk for a deterministic reader and 2(1 −
1369
1/J)Bk in expectation for a randomized one.
1370
Proof. The scalar duality is a specialization of
1371
optimal recovery with noisy information (Ette-
1372
had and Foucart, 2021). Estimate Fk by 1/2 +
1373
∑︁
s∈D cs( ˆ︁
Fs − 1/2). Applying the residual to
1374
x − 1/2 and bounding the report errors gives (2).
1375
Linear program (LP) duality yields the maximum.
1376
The profiles 1
21 ± z have indistinguishable reports
1377
centered at 1/2. For literal rounding, shrink z
1378
slightly toward zero to avoid boundaries. Hence
1379
the error is a supremum under either convention.
1380
Any rational profile is realizable by a finite mix-
1381
ture of binary lists. For these two profiles and even
1382
T, each question can have exactly T/2 passes. Ver- 1383
tices of the box with this sum are binary since two 1384
fractional coordinates can be perturbed in opposite 1385
directions and one is impossible. Clear denomina- 1386
tors and rank the same labeled slots strictly. The 1387
lower example can require many questions. 1388
Choosing the largest estimate loses at most 2Bk. 1389
Place the high profile on the judge selected least 1390
often, the low profile on all others. This gives 1391
both lower bounds. A matching randomization 1392
assigns probability proportional to the excess of 1393
each estimate over a threshold chosen so that the 1394
excesses sum to 2Bk as shown below. □ 1395
The all-half transcript also proves that determin- 1396
istic adaptive requests cannot reduce worst-case 1397
curve error. Follow that transcript, then apply the 1398
lower bound to the resulting grid. This excludes 1399
a publisher who sees the values first and uses the 1400
locations themselves to encode extra information. 1401
If all pair files are also available. The error can 1402
improve, but in the worst case by at most a factor 1403
two beyond free exact F1, F2 for any fixed grid on 1404
balanced binary pools. The sharp formula replaces 1405
the residual norm by a maximum over rotations 1406
(Appendix G). For example, even with every in- 1407
dexed file and rounded powers of two up to 64, 1408
worst-case error at K = 50 exceeds 3.85 pp. The 1409
following table-only results require no pair reports. 1410
Randomization in Theorem 2. Write B = Bk 1411
and let cj estimate judge j within B. If B = 0 1412
choose a maximizer. Otherwise choose τ so that 1413
∑︁
j(cj − τ)+ = 2B, and take pj = (cj − 1414
τ)+/(2B). Against any true best judge i the ex- 1415
pected loss is at most 1416
ci −
∑︁
j pjcj + 2B(1 − pi) 1417
≤ τ −
∑︁
j pjcj + 2B 1418
= 2B(1 −
∑︁
j p2
j ) ≤ 2B(1 − 1/J). 1419
The error on i enters with weight 1 − pi. This 1420
explains the improvement over simply taking the 1421
largest center. On a particular table the random- 1422
ized robust rule minimizes over the simplex the 1423
maximum over i of (1 − pi)Ui −
∑︁
j̸=i pjLj. The 1424
common construction of Section 4.2 proves sharp- 1425
ness when only the table, T and common F1 are 1426
known. Additional constraints on the rows may 1427
tighten it. 1428
Compatibility with every indexed file. Use a 1429
common even T, P = N = T/2, strict rankings 1430
16
and a fixed display grid. Include 1, 2 as free exact
1431
reports. The first follows from class counts, the
1432
second from the complete indexed table. Give the
1433
remaining locations tolerance es and set e1 = e2 =
1434
0. Let Rc be rotation by c and define
1435
D = conv{(I − Rc)y},
1436
over all 0 ≤ c < T and balanced binary words. For
1437
difference vector d the exact minimax error is
1438
Bfile
k = 1
2 max
d∈D
wkd subject to
1439
|wsd| ≤ 2es (s ∈ D). (3)
1440
Indeed two admissible arrays have difference in D
1441
by Theorem 1’s proof. Maximize this difference
1442
and divide by two for the midpoint bound.
1443
For attainability, realize any rational mixture us-
1444
ing the two orders y, Rcy on the same slots. Add a
1445
twin with orders 1 − Rcy, 1 − y, a reverse rotation.
1446
This centers the profiles at 1
21 ± d/2. Changes
1447
on any row are constant across assignments. The
1448
constraint w2d = 0 makes these changes cancel
1449
in the aggregate since every question has the same
1450
counts. Both arrays now admit the same all-half nu-
1451
merical table. Rational shrinkage deals with literal
1452
rounding. This also supplies a common two-valued
1453
transcript for the decision lower bound.
1454
To evaluate the LP, put mixture mass λc on ro-
1455
tation c. Write d =
∑︁
c(I − Rc)ac, 0 ≤ aci ≤ λc,
1456
∑︁
i aci = Pλc,
∑︁
c λc = 1. Sufficiency follows
1457
by the fixed-sum vertex argument. In the dual of
1458
(3) replace the norm in (2) by the support function
1459
hD(v), the largest sum of P entries of v − R⊤
c v
1460
maximized over c. The resulting predictor uses
1461
the midpoint of the range of the residual on each
1462
observed circle, averaged over questions, plus the
1463
linear combination of reports. The maximum range
1464
over circles equals hD(v).
1465
For the same exact F1, F2 and other tolerances,
1466
1
2Bk ≤ Bfile
k ≤ Bk. Indeed any table-only witness
1467
z gives a mixture of balanced words with mean
1468
1/2 + z. Use these words and their uniform ro-
1469
tations, whose mean is 1/2. This gives d = z in
1470
(3). At T = 64, k = 50, with powers of two and
1471
free exact F1, F2, the primal and dual certificates
1472
put 100Bfile
k strictly between 3.85904 and 3.85905.
1473
The comparison is for worst-case transcripts. For
1474
two judges give both the same matching reports
1475
and printed columns. Each can independently take
1476
either of the two compatible score orders on the
1477
same labeled answers. Give the lower profile to
1478
the judge chosen by the deterministic rule and the 1479
higher one to its rival. Their gap approaches 2Bfile
k , 1480
exceeding 7.7 pp in this example. This argument 1481
applies to equal reported values across judges. An 1482
actual report can be more informative. 1483
H Verifying the optimal designs 1484
How to prove optimal placement. There are 1485
over 127 billion ten-column choices at 64. We can 1486
reject entire ranges at once. In reverse rank order 1487
W has nonnegative minors (Gessel and Viennot, 1488
1985). This gives an ordering result for exact obser- 1489
vations. Moving a reported budget toward a target 1490
without crossing any other report can only decrease 1491
or preserve the target’s worst error. We prove this 1492
below using signs of interpolation coefficients. 1493
The result can fail with rounding. Instead con- 1494
sider a range of ordered grids with a common 1495
omitted k in a gap. Move each observation as 1496
close as possible to k within the range. An exact- 1497
observation lower bound b at this closest grid works 1498
throughout the range. To restore rounding, pick a 1499
perturbation h with zero mean, ∥h∥∞ ≤ 1/2 and 1500
|wsh| ≤ e for every possible report in the range. 1501
Then 1502
Bk ≥ (1 − 2∥h∥∞)b + |wkh|. 1503
Indeed, scale the noiseless witness for each grid 1504
and add ±h with matching sign. The result satisfies 1505
all constraints of Theorem 2. 1506
Splitting unresolved ranges recursively gives a 1507
proof with 497 leaves for ten columns and 1,582 1508
for eleven. Rational predictors bound the error 1509
above at every k. All leaves match or exceed this 1510
bound somewhere, with equality confined to the 1511
proposed grid. Two separate programs check the 1512
finite certificates using exact arithmetic conditional 1513
on the following analytic argument. 1514
We give the proof underlying the small certifi- 1515
cates for Theorem 3. In this section columns run 1516
in reverse rank order j = 0, . . . , T − 1. After 1517
positive row scaling, W becomes the upper Pas- 1518
cal matrix Pij =
(︁j
i
)︁
with zero-based row index 1519
i. It is totally nonnegative (Gessel and Viennot, 1520
1985). Indeed P = exp U for the upper shift with 1521
Ui,i+1 = i+1. Every minor of I+U/n is nonnega- 1522
tive since only the ordered matching can contribute. 1523
Apply Cauchy–Binet to (I + U/n)n and pass to 1524
the limit. 1525
A common signed extremizer. Fix reported 1526
rows D, including 1. For any row v, minimize 1527
17
the norm of v −
∑︁
s∈D csws in ℓ1. There is a min-
1528
imizing choice interpolating v on |D| columns J
1529
with positive determinant. The set of minimizers
1530
is a nonempty compact polytope by full rank. At
1531
an extreme point, if fewer than |D| independent
1532
residual coordinates vanish, perturb the coefficients
1533
along a nonzero direction preserving those zeros.
1534
The objective is locally affine along this line. Both
1535
small displacements would remain optimal, a con-
1536
tradiction.
1537
Write RJ (v) for the residual interpolating on
1538
such a basis, a linear function of v. Put σ(u) =
1539
(−1)|{s∈D:s>u}|. With u and j appended last,
1540
RJ (wu)j =
det W(D,u),(J,j)
det WD,J
.
1541
Thus all σ(u)RJ (wu) have the same weak sign in
1542
each coordinate, determined by sorting j into J.
1543
Choose a minimizing basis J for the sum v =
1544
∑︁
u/
∈D σ(u)wu. Denote the noiseless radius at u
1545
by bu. Duality gives
1546
max
∥z∥∞≤1/2, WDz=0
vz = 1
2∥RJ (v)∥1
1547
= 1
2
∑︂
u/
∈D
∥RJ (wu)∥1
1548
≥
∑︂
u/
∈D
bu.
1549
The reverse inequality follows by maximizing sep-
1550
arately. Hence one witness attains every signed
1551
maximum, allowing zero minors.
1552
Moving a report. Replace s in D by s′ strictly
1553
between s and target k without crossing another
1554
reported row. Use the new common witness z′,
1555
negated if necessary to maximize wkz′. Then wsz′
1556
has weak sign given by the parity of the new num-
1557
ber of reports strictly between s and k. In the old
1558
minimizing interpolant of wk, Cramer’s rule shows
1559
cs has weak sign given by the old parity, by replac-
1560
ing row s with row k and sorting. To see the sign
1561
directly, sorting D after replacing s with k requires
1562
one interchange per intervening observation. The
1563
denominator determinant is positive, and the sorted
1564
numerator is nonnegative. For z′, the signs at s and
1565
k differ by the parity of the locations between them
1566
in the new grid, by the formula for σ above. As s′
1567
lies strictly inside that interval, the parities differ
1568
by one. This gives cswsz′ ≤ 0, also when either
1569
factor vanishes. Thus
1570
bk ≥ (wk −
∑︁
d∈D cdwd)z′ = b′
k − cswsz′ ≥ b′
k.
1571
Move the innermost locations first on each 1572
side. The conclusion concerns noiseless re- 1573
ports. With rounding, take T = 15, tar- 1574
get 11 and all other budgets observed except 1575
6. Moving the observation at 5 to 6 in- 1576
creases the radius from 28624961/260988000000 1577
to 34775239/316725500000 at the paper’s toler- 1578
ance. 1579
Certificate format. A node represents ordered 1580
integer locations ai ≤ si ≤ bi with strictly in- 1581
creasing endpoint tuples. Split one coordinate at an 1582
integer, propagating order constraints toward ear- 1583
lier or later coordinates. In a leaf, bi < k < ai+1, 1584
with sentinels 1, T + 1. The closest locations are 1585
b1, . . . , bi, ai+1, . . . , am. Store a noiseless witness 1586
at those locations and optionally a second direction 1587
covering every possible observation in the leaf. The 1588
inequality above gives an exact lower bound. Only 1589
validity of each witness is needed. For the pro- 1590
posed optimum store a rational coefficient vector at 1591
every budget and check (2) by summing absolute 1592
residuals. Partition coverage, the unique binding 1593
leaf and every numerical comparison use integer 1594
or rational arithmetic. A second implementation 1595
counts increasing tuples by dynamic programming 1596
and reconstructs the null vectors by a different elim- 1597
ination procedure. 1598
The optimal remaining locations in Table 1 1599
are (2, 3, 5, 7, 12, 19, 29, 42, 54, 63) at (T, m) = 1600
(64, 10), (2, 3, 5, 7, 10, 16, 21, 28, 32) at (32, 9) 1601
and (2, 3, 4, 6, 9, 13, 18, 24, 29, 32) at (32, 10). 1602
Deleting columns cannot improve the minimax 1603
guarantee. The exact optima at consecutive counts 1604
therefore prove both thresholds. 1605
I Tightening a real table 1606
A five-level judge. The eight Predicted means 1607
for each rubric in Abdaljalil et al. (2026) use fixed 1608
scores, common candidate qualities and uniform 1609
tie priority. The Observed columns use random 1610
replays. We only use the expected values as interval 1611
constraints. Their quality scale runs from 0 to 100. 1612
In this section use original quality points. Within 1613
a prompt the mean-grade profile for one rubric is 1614
constant on at most five consecutive blocks. Its 1615
average over prompts can have many more blocks. 1616
For target K = 5, bound a compet- 1617
ing rubric minus Strict from above. The 1618
lists below give coefficients in millionths on 1619
2, 4, 8, 16, 32, 64, 128, 256, 1 in order. Use the first 1620
list for Lenient or Moderate, and the second for 1621
18
Strict.
1622
−94728 750185 446976
−176489 91374 −44650
16801 −3846 16495
117390 −783022 −421900
159682 −80547 38702
−14422 3284 −16495
1623
Let the coefficient vectors after scaling be a, b. Use
1624
residuals r = w5 −
∑︁
akwk and s = −w5 −
1625
∑︁
bkwk. The singleton terms cancel exactly. Each
1626
printed cell contributes its coefficient times the
1627
printed mean plus 0.01 times the absolute coef-
1628
ficient.
1629
For a residual r let H(r, h) be 100 times the
1630
maximum of r · y over binary words with at most
1631
five runs and first run of length at least h. This
1632
bounds the residual for a prompt whose top tie
1633
block has size at least h. Indeed a profile divided
1634
by 100 is an average of binary words obtained by
1635
thresholding at a common uniform level, which
1636
can only merge blocks. Compute H by scanning
1637
bits, keeping the last bit and number of changes,
1638
forbidding a change on the first h positions.
1639
For Lenient versus Strict, adding H(r, 1) +
1640
H(s, 1) to the cell contributions gives an upper
1641
bound below −1.7654. For Moderate, the reported
1642
median top-score frequency is 0.490. Even allow-
1643
ing 0.001 of display error, at least ten prompts have
1644
a top block of size 125 or larger. Replace H(r, 1)
1645
by (H(r, 1) + H(r, 125))/2. This gives an upper
1646
bound below −0.0258. Thus the protocol and ta-
1647
ble settle the five-candidate decision. Assuming
1648
nearest rounding, using ±0.005 on all eight means
1649
instead would suffice even without the median.
1650
Why three is genuinely different. The supple-
1651
ment gives two explicit synthetic panels using the
1652
same 20 sets of 256 integer qualities. They sat-
1653
isfy all 24 printed expectations within 0.004 points,
1654
the score-five frequency statistics of Table 7 to
1655
displayed precision, and the five reported point
1656
gains. We use the table’s single Strict prompt
1657
without a score of five. We do not impose replay
1658
outcomes or bootstrap intervals. The two panels
1659
have the same score block sizes, the same Lenient
1660
and Moderate assignments and F1 = 6861/256.
1661
At three draws, Lenient scores 27.42316, Moder-
1662
ate 28.57794, and Strict scores either 28.52526 or
1663
28.59156 (rounded). Thus the unresolved winner
1664
can change even with a known singleton mean and
1665
common grades.
1666
For replication, the construction records block
1667
sizes and quality sums, which suffice because the
1668
selection probability of ranks a + 1 through b is 1669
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
. 1670
Each prompt’s common multiset uses 52 grades 1671
of 100, 171 zeros, one 61 and sixteen pairs sum- 1672
ming to 100 apiece. For each rubric assignment, 1673
represent every block other than its largest by the 1674
quotient in hundreds, one pair member equal to the 1675
remainder and enough zeros. There are at most four 1676
such blocks per assignment and four assignments 1677
total, so distinct pairs suffice. Check supply of 1678
hundreds and zeros separately for each assignment. 1679
Assign all remaining items to its largest block. This 1680
verifies simultaneous realization on common slots. 1681
A difference table. For Wang et al. (2026) let d 1682
be the grade profile under the SAE reading minus 1683
that under the AAVE reading. Positive differences 1684
are losses from switching to the latter. Common 1685
grades imply
∑︁
i di = 0. Optimize with x = (d + 1686
1)/2, F1 = 1/2 and reports (1 + ys)/2 where ys 1687
is a printed difference expressed as a probability. 1688
Transform the tolerance of 0.01 pp by the same 1689
factor of two. This method certifies 22 positive 1690
and zero negative omitted signs. It allows more 1691
profiles than those arising from the actual prompts, 1692
so a failure to certify does not establish a possible 1693
reversal under their full protocol. 1694
J What monotonicity buys 1695
Suppose x1 ≥ · · · ≥ xT and the distribution of 1696
passes P per question is known. Set ci = Pr(P ≥ 1697
i) and let Zi, Ci be prefix sums of x, c starting 1698
at zero. The convex hull of possible profiles be- 1699
fore imposing order is the convex hull of permuta- 1700
tions of c. Indeed its support in direction v is v↓c, 1701
achieved by placing each question’s passes at the 1702
largest coordinates of v. By majorization (Marshall 1703
et al., 2011), feasibility with order is concavity of 1704
Z, Zi ≤ Ci, and equality at T. The exact F2 fixes 1705
the area
∑︁
i<T Zi =
(︁T
2
)︁
F2. 1706
For the simultaneous upper envelope keep the 1707
first h coordinates of c and replace the rest by their 1708
average, h = 0, . . . , T − 1. These profiles have 1709
nondecreasing areas covering the two extremes. 1710
Interpolate two successive profiles to hit the desired 1711
area. For the lower envelope instead keep the last 1712
h coordinates and average the leading block. Both 1713
constructions are mixtures of permutations of c. 1714
Let Z+ be the upper construction mixing h−1, h 1715
retained coordinates. For any competitor Z, the 1716
difference Z+−Z is nonnegative through h−1 and 1717
19
convex from h through T where it vanishes. Once
1718
negative, it cannot become positive again. It has
1719
zero sum, so all its prefix sums are nonnegative. For
1720
the lower solution, Z−Z− is concave on [0, T −h],
1721
starting at zero, and nonpositive afterward. The
1722
same prefix argument applies. Two summations
1723
by parts pair these prefix sums with nonnegative
1724
second differences of wK for every K ≥ 3. This
1725
proves simultaneous optimality. Rational mixtures
1726
can require replication, so the interval may narrow
1727
with the exact number of questions fixed.
1728
This sensitivity analysis conditions only on the
1729
two means and histogram, without the indexed files.
1730
Four of the 120 profiles, all from MBPP+, have no
1731
nonincreasing profile matching both means and the
1732
histogram. Of the 116 compatible inputs, 102 have
1733
their entire measured curve inside the envelopes.
1734
On the 16 with monotone measured profiles the
1735
median full-budget half-range is 9.25 pp and ex-
1736
ceeds the field-wide prompt band in 15 cases. The
1737
construction was checked against separate LPs for
1738
all 7,032 nontrivial endpoints.
1739
K Data and empirical protocol
1740
PPE. For each of five tasks we use 13 scalar
1741
judges and the 32-answer pools in the pinned re-
1742
lease (Frick et al., 2025; LMArena, 2024, 2026).
1743
We include MATH, MMLU-Pro, GPQA, MBPP+
1744
and IFEval (Hendrycks et al., 2021; Wang et al.,
1745
2024; Rein et al., 2024; Austin et al., 2021; Liu
1746
et al., 2023; Zhou et al., 2023). For the census
1747
alone we exclude rows with recorded scoring er-
1748
rors across the input field and retain the archive’s
1749
per-slot scores. The five sampled pairs in a PPE
1750
file can touch at most ten of the 32 slots. Con-
1751
sequently even a complete reconstruction of that
1752
file is a different disclosure from Theorem 1. The
1753
GPQA rematching check uses the original file pro-
1754
tocol including error handling.
1755
AceMath. Our four panels are College Math, En-
1756
glish GaoKao 2023, Minerva Math and Olympiad-
1757
Bench (NVIDIA, 2025; Liao et al., 2024;
1758
Lewkowycz et al., 2022; He et al., 2024). Each
1759
problem pools 64 solutions from eight generators.
1760
No verified slot-to-generator mapping is assumed.
1761
We retain the two archived AceMath judges at 7B
1762
and 72B. We score the same answers using Sky-
1763
work Reward V2 Qwen3 1.7B and Llama 3.2 1B
1764
(Liu et al., 2026; Skywork AI, 2025d,c). We use
1765
native chat formatting, bfloat16 inference and the
1766
scalar head at the last nonpadding token. We check
1767
the 8,192-token ceiling and audit batched scoring 1768
against single-example inference. Historical scorer 1769
truncation cannot be excluded. 1770
GSM8K and MATH. The verifier release (Boro- 1771
bia et al., 2026b,a,c) provides aligned bfloat16 1772
scores, four seeds of eight slots per question and 1773
archived grades. We retain the supplied scalar, the 1774
minimum over step rewards for PRM. In the origi- 1775
nal Qwen2.5-1.5B setting we compare PRM, three 1776
sizes of Skywork (1.7B, 4B, 8B), its Llama 8B vari- 1777
ant and Tulu 8B. The panels are GSM8K (Cobbe 1778
et al., 2021) and a deduplicated MATH test and 1779
MATH500 union. M1 adds Skywork Llama and 1780
Tulu to the two judges in M7. M7 changes the gen- 1781
erator, question sample and token cap together. Its 1782
generator shares a model lineage with PRM. The 1783
paired Llama panels use PRM and Skywork 4B on 1784
held-out IDs from the earlier split with a different 1785
prompting protocol. These small panels overlap 1786
earlier questions by design. 1787
RewardBench 2. For RB2 (Malik et al., 2026; 1788
Allen Institute for AI, 2025b,a) we retain ordinary 1789
four-answer items with one designated positive and 1790
common coverage for 17 scalar judges, exclud- 1791
ing the ties subset. Success means retrieving the 1792
reference, a narrower interpretation than mathemat- 1793
ical correctness. Judge families include OffsetBias, 1794
WorldPM, Skywork, InternLM2 and QRM. 1795
Screen and splits. Outside PPE use the first 1796
scalar for any repeated answer text within a ques- 1797
tion. Keep every slot, check that repeated labels 1798
agree and exclude incomplete rows across a field. 1799
To separate questions, normalize strings with Uni- 1800
code NFKC, case folding and collapsed spaces. 1801
Link matching strings and pairs with at least 85% 1802
containment of the smaller set of token four-grams. 1803
Use equality of gram sets below five distinct grams. 1804
Form connected components, remove those linked 1805
to PPE and select one hashed representative per 1806
eligible component in an ordered enrollment. Split 1807
the original panels within each source into approxi- 1808
mately 20% pilot, 40% selection and 40% deploy- 1809
ment by deterministic hashes. Table 3 uses deploy- 1810
ment rows for these panels, also for the four-task 1811
transfer. The transfer predictions concerned loss 1812
below one point on each task, and a common sign 1813
certificate on at least 80% of its judge pairs. Across 1814
the four panels the sign certificate held for 29 of 33 1815
pairs, with 5/6 on GaoKao, 5/6 on Minerva, 6/6 on 1816
OlympiadBench and 13/15 on MATH extra. The 1817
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
1818
For M1 and M7 require no link to any prior
1819
question including exclusions. Resolve overlap
1820
between settings by a separate hash. This retains
1821
1,000 of 1,060 and 733 of 1,000 respectively. All
1822
enrolled rows had usable aligned scores. No pilot
1823
subset was used to tune the grids. We use two
1824
halves in salted hash order for the sensitivity and
1825
cost exercises. Text screening can merge similar
1826
questions and miss paraphrases. No claim of lack
1827
of training-set contamination follows.
1828
Uncertainty. For the census take 4,096 paired
1829
bootstrap draws per panel. Resample question
1830
clusters within strata, keeping all associated candi-
1831
date slots and judges together. In PPE a repeated
1832
prompt can have several generator rows. Compute
1833
the 95th percentile of the maximum absolute cen-
1834
tered change in any pairwise gap across all budgets
1835
within a panel. A reversal clears this band if the gap
1836
exceeds its width in each direction somewhere. For
1837
comparison with single-judge recovery radii use
1838
the maximum absolute centered change in a judge’s
1839
accuracy over budgets and judges. These are dif-
1840
ferent uncertainty scales. We report no confidence
1841
statement simultaneous over panels.
1842
Paired reporting audit. Why the short-table
1843
count is sharp. We withhold everything except
1844
T, exact F1 and rounded columns. In particular
1845
the reader is not given the row count, individual
1846
pass counts, prompt band or identities. The LP
1847
has rational endpoints. To respect literal ties-to-
1848
even rounding, take any rational convex combina- 1849
tion with a positive, arbitrarily small weight on 1850
the archived profile. Each reported value now lies 1851
inside its cell or on an endpoint already rounded 1852
to that cell. Hence the closed-interval optimum is 1853
the exact supremum. Any strict loss below it can 1854
be exceeded. Apply the common u construction 1855
to these profiles for every judge. Even multiple 1856
alternative rankings can share the same synthetic 1857
questions by taking the union of their breakpoints. 1858
There is no claim that these questions match the 1859
archive. 1860
Counting decisions. Compute r = 1861
minj(maxi̸=j Ui − Lj). For r < 0 a strict 1862
winner follows. For r > 0 every choice can lose. 1863
None of our 515 cases has r = 0. Of the 264 1864
positive cases, 260 exceed 0.1 pp and 183 exceed 1 1865
pp. Of 242 common omissions under Powers and 1866
Design, the counts above 0.1 pp are 103 and 46. 1867
At 25 on IFEval the infimum of loss guarantees 1868
is 7.13896 pp to five decimals. The 7B and 20B 1869
endpoints in the main text are limiting values. 1870
The interpolation count uses integer compar- 1871
isons. For adjacent powers a, 2a let d, e be the 1872
displayed winner-minus-rival differences at these 1873
powers in units of 0.01 pp, using the actual win- 1874
ner at K between them. The signs of linear and 1875
log-linear interpolation are respectively the signs 1876
of (2a − K)d + (K − a)e and 2d(K/a)e−d − 1. 1877
Both are strictly positive against every rival at each 1878
omission. Verify the interpolation signs and all per- 1879
21
judge primal and dual witnesses with sharp.py.
1880
Prompt bands. For a retrospective count, use the
1881
census rows in Table 3. Keep the single pass rate
1882
exact. Allow half a unit of rounding in percentages
1883
printed to two decimals. For each model and bud-
1884
get use the unrestricted bounds of Section 4.2. If
1885
the leader in the full data is j, write g for its mea-
1886
sured advantage and l = Lj − maxi̸=j Ui for the
1887
guaranteed lead. Use the same panel-wide paired
1888
half-width b for every report. On an event where
1889
all pair differences are estimated to within b, the
1890
corresponding population lead is at least l − b. The
1891
bootstrap approximates this event under prompt
1892
resampling. It cannot address a change in the gen-
1893
erator or task. The width is additional information
1894
from the full archive. A reader cannot compute it
1895
from the rounded table alone.
1896
For 32 slots compare 2, 4, 8, 16, 32 with
1897
2, 5, 10, 20, 30 on their 22 common omissions. The
1898
two grid columns count sizes with l > b. Section 5
1899
counts losses bounded by 0.1 pp. Here even a
1900
possible tie precludes a strict certificate. The re-
1901
maining eight 32-slot panels give zeros on both
1902
grids. No confidence level is asserted over differ-
1903
ent panels. These counts were formed after seeing
1904
the results, using the saved interval endpoints and
1905
paired bands. This analysis is distinct from the
1906
prespecified masked tests.
1907
g > b Powers Design
M1 16 1 6
M7 18 0 5
L-G 17 1 4
1908
Across all 515 powers-of-two omissions, subtract
1909
the runner-up’s interval from the winner’s. The me-
1910
dian half-width is 2.34 pp. It exceeds b in 73 cases.
1911
This width concerns the top two actual judges. The
1912
strict winner check considers every rival. For com-
1913
parison, across 120 individual profiles the median
1914
largest half-width over budgets is 3.94 pp. Only
1915
eight exceed the panel’s simultaneous individual-
1916
accuracy band (median 6.08 pp). These are differ-
1917
ent comparisons.
1918
For the three-way comparison in Section 6, the
1919
four panels in Table 2 have archived intervals for all
1920
three layouts. The following counts use the saved
1921
outward bounds without requiring sharpness for
1922
Even. The primary masked comparison remains the
1923
prespecified 0.1 pp tolerance over all 31 sizes. Here
1924
we count strict certificates among the 20 shared
1925
omissions on each panel.
1926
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
Powers Even Design
M1 11 17 18
M7 11 17 18
L-G 20 19 20
L-M 12 17 19
Strict 54 70 75
Strict with g > b 29 45 45
l > b 2 34 15
1927
Design gains 24 and loses three relative to Powers. 1928
It gains five and loses none relative to Even on this 1929
strict criterion. None of these counts measures an 1930
improvement in realized accuracy. 1931
For directional gap growth use percentile inter- 1932
vals from 4,096 prompt resamples. The full-panel 1933
AUC and F32 contrasts use 8,192 prompt resamples. 1934
The separate matched-cost contrasts in Table 5 use 1935
1,024 as detailed below. Exact crossing counts use 1936
integer numerators with common multiples of tie 1937
sizes and binomial denominators. One sufficient 1938
check for a weak ordering at all budgets is that 1939
the rank-grade differences summed cumulatively 1940
twice have one sign, by summation by parts. With 1941
equal total grades, wK is nonincreasing and convex. 1942
This check accounts for 517 of 525 stable pairs. A 1943
failure of the check alone cannot diagnose crossing. 1944
Forecasts and misses. The fixed five-column 1945
comparison was specified before we examined the 1946
new joined arrays. We published the analysis locks 1947
to version control before revealing the missing en- 1948
tries. Table 4 shows the practical limits of each 1949
grid. In particular, interpolation on a log scale has 1950
lower mean error than intervals on M7. Separate 1951
predictions of individual orderings from the ear- 1952
lier source panel missed four of 186 judge-pair by 1953
budget comparisons on M1. The direction of the 1954
predicted PRM advantage growth transferred on 1955
both MATH panels. On the first and second halves 1956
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
separately, the number of certified decisions for the
1957
powers and designed grids changed from 20 to 29
1958
and 15 to 27 on M1, and from 20 to 29 and 18 to
1959
28 on M7.
1960
Sensitivity to grades. We independently parse
1961
unambiguous scalar final answers on M1 where
1962
the reference is also scalar. A conservative com-
1963
parison covers 16,815 of 32,000 slots, changing
1964
three grades. This does not establish correctness
1965
on the remainder. With unrestricted flips of indi-
1966
vidual prompt–text labels shared between judges,
1967
at least 55 flips are necessary to erase the observed
1968
F32 lead. To check this, sort possible decreases
1969
in the contrast by the mass assigned to the text by
1970
each judge’s tied top set and take the shortest pre-
1971
fix reaching the measured gap. Each flip changes
1972
this linear contrast independently. Giving PRM
1973
the worst and Skywork the best grades within their
1974
respective tied top sets still leaves over five points.
1975
In contrast eight label changes suffice to erase the
1976
AUC lead. Reweighting the mixed subset after such
1977
edits matters for this nonlinear statistic.
1978
L Sparse score certificates
1979
Each potential operation on a row is a rotation at
1980
a distinct-score boundary. We charge the lesser
1981
of the prefix and suffix lengths. For a candidate
1982
prefix of length c containing i passes, assign inte-
1983
ger shift Pc − Ti. This is PN times the change
1984
in file accuracy. Use at most one operation per
1985
row. Require zero shift sum separately in each
1986
pass-count and source stratum. For each printed
1987
value impose inclusion in its original rounding cell
1988
on the sum of changes, computed using (1). A final
1989
pair of inequalities imposes membership in a tar-
1990
get interval at full budget. Continuous relaxations
1991
propose common intervals and small mixed-integer
1992
programs search for witnesses. Only checked fea-
1993
sible solutions are used.
1994
The checker verifies every cut, unchanged ties,
1995
exposure-equivalent change on the credit grid and 1996
exact pooled cancellation. It recomputes rounded 1997
means from integer weights, using nearest round- 1998
ing with ties to even. It checks disjoint attained 1999
ranges over all judges. Pair totals here give half 2000
credit for ties. Pure questions are untouched. A 2001
second application on 320 GSM8K questions with 2002
32 slots and six judges reaches all 720 orders af- 2003
ter disclosing the first eight rounded accuracies. 2004
It changes up to four slots per question and 230 2005
per judge, with a guaranteed adjacent gap of only 2006
0.0546 pp. One-slot edits do not always yield use- 2007
ful separation. For instance our one-edit search did 2008
not certify all orders at K = 8 on either archive. 2009
Solver failure alone is inconclusive. 2010
M Evaluating under a call cap 2011
Exploratory comparison. An exploratory split 2012
of a 1,000-question MATH panel (M1) gives an 2013
example with a consequence on other questions. 2014
For the same scored answers and a cap of 1,536 2015
scalar reads per judge, choosing by within-question 2016
AUC yields 60.66% held-out accuracy. Choosing 2017
by F2 yields 61.87% and by F32 yields 63.88%. 2018
Reweighting pairs alone gains 1.21 pp. These com- 2019
parisons do not isolate causal mechanisms. The 2020
paired 95% interval on the total gain is [1.43, 4.92] 2021
pp. On a second panel (M7) it is only 0.27 pp 2022
[−0.50, 1.48]. Selection of examples is unadjusted. 2023
We selected the examples and contrasts after in- 2024
specting results. 2025
A call scores one question–text pair with one 2026
judge. Generation and grading are treated as given. 2027
On a mixed pool, the dense rules read all distinct 2028
texts for all active judges. Pure pools are skipped 2029
since they add the same grade to every judge. Use 2030
an independent random order of judges for exact 2031
ties. Read questions without replacement. Inter- 2032
rupt and discard an incomplete row upon hitting 2033
the cap. Pair reads one uniform pass and one uni- 2034
23
form failure. Cross reads up to five of each without
2035
replacement, limited by the smaller class, and com-
2036
pares all cross pairs.
2037
Stop evaluates the full-pool winner by reading
2038
within each grade in random order, enough to rank
2039
a known winner above all entries of the other grade.
2040
If the grade maxima tie, integrate the top block.
2041
This is a special case of early termination for rank
2042
queries (Sui and Tang, 2026). Stop8 uses a uniform
2043
eight-slot subset and skips homogeneous subsets.
2044
Successive halving (SH) gives each stage the same
2045
total allowance, discards the bottom half rounded
2046
down and pools each survivor’s history (Karnin
2047
et al., 2013; Jamieson and Talwalkar, 2016). With
2048
two judges there is only one stage.
2049
For Table 5 average 8,192 virtual laboratories
2050
per direction, in eight independent banks of 48
2051
permutations per question. The same random per-
2052
mutations underlie the compared policies. In each
2053
of 1,024 bootstrap draws resample questions sepa-
2054
rately within each half and reuse the drawn halves
2055
in both directions. Average 32 laboratories per di-
2056
rection per draw. Table 5 uses 95% percentiles. At
2057
1,536 calls times four judges, the bootstrap inter-
2058
val for changing AUC to F32 is [1.43, 4.92] pp on
2059
M1. At 1,536 times two it is [−0.50, 1.48] on M7.
2060
At the lower cap of 384 times four on M1, both
2061
Stop and Pair exhaust the cap and Stop gains 2.37
2062
pp, [0.61, 4.03]. At the larger cap Pair can read
2063
every mixed question and uses only 2,956 calls
2064
on average on M1. Counting calls does not imply
2065
wall-time savings under GPU batching.
2066
An earlier prespecified trial. Before the masked
2067
reporting study, we tested a direct evaluation with
2068
stopping against one mixed pair under SH at
2069
192 calls times the judge count. The target was
2070
K = 8 in College and GSM and K = 4 in
2071
RB2. Selection used 1,044, 320 and 690 ques-
2072
tions respectively, apart from the deployment sam-
2073
ples. We used 32,768 simulated laboratories
2074
and 2,048 stratified bootstrap draws with 1,024
2075
laboratories each, resampling selection and de-
2076
ployment separately. Signed gains in pp with
2077
three-panel adjusted 98.33% intervals were −0.255
2078
[−0.548, −0.060], −0.436 [−1.278, 0.219] and
2079
−0.106 [−0.821, 0.092]. The prospectively cho-
2080
sen one-point gain target was uninformative on the
2081
realized panels. Even an oracle could gain only
2082
0.359, 0.902 and 0.137 points over the pair base-
2083
line. These null and negative results preclude a
2084
general recommendation to spend more scoring
2085
calls per question. 2086
N Reproduction guide 2087
Our anonymous supplement separates the checks 2088
that require only arithmetic from source recon- 2089
struction. Run patterns.py in the paper folder 2090
for the synthetic construction and gaps.py there 2091
for the paired counts from saved summaries. The 2092
main offline check runs from the package root with 2093
Python 3.10 or later. 2094
python3 -B -m rank2.release_check 2095
It requires no optimizer or third-party packages. 2096
The -quick option checks the four-row example 2097
in Appendix F, the certificates for Table 1, the ro- 2098
tation LP and aggregate edits. With no flag it also 2099
checks the published-table intervals and the condi- 2100
tional guarantees on the masked panels. To audit 2101
another table, the table_audit.py command 2102
accepts either rounded percentages or explicit un- 2103
certainty intervals. Its example includes two cer- 2104
tified winners and an abstention. A check of the 2105
compiled manuscript compares the extracted table 2106
rows to the saved results. 2107
What independent readers can verify. For the 2108
location search the lower certificates encode the 2109
entire finite search space. For the two pub- 2110
lished tables they encode the extremal profiles 2111
and dual bounds. Readers can check the syn- 2112
thetic pair of rubric panels and both five-level 2113
inequalities without acquiring the source scores. 2114
The masked tests include released grids, deci- 2115
sions and dual witnesses. The two publication 2116
checks use explicit intervals of one last-place unit 2117
via practice2.json and the signed transfor- 2118
mation in release_check.py. Masked re- 2119
ports use half a unit. The main interval problems 2120
allow unrestricted profiles (cap=None). Only 2121
the shape sensitivity exercise adds order restric- 2122
tions. The general auditor (table_audit.py 2123
and shape.py) checks primal attainment and 2124
dual bounds or a strict infeasibility certificate. The 2125
lighter reader.py used in masked tests verifies 2126
conditional bounds alone. There we separately 2127
check the true profiles against the reports. 2128
For each real sparse construction, a compact 2129
record includes aggregate changes by rank, counts 2130
by cut type and action indices in the canonical order 2131
of grade patterns for each judge. From these, read- 2132
ers can check stratum cancellation, the maximum 2133
number of edits, every rounding bin and the gaps 2134
across all possible orders. This arithmetic check 2135
24
takes the aggregate changes as inputs. Checking
2136
their exact link to the measured judges requires
2137
the original scored panel. We performed that sec-
2138
ond check separately and kept the two procedures
2139
distinct.
2140
What requires external inputs. We give
2141
public source revisions, reconstruction code
2142
and assumptions separately. Raw prompts,
2143
completions, per-item scores and model weights
2144
are excluded. The GPQA checks use two
2145
pinned public files. From the supplement root,
2146
run python3 rank2/verify_gpqa.py
2147
STORE -download with a fresh folder for
2148
STORE. Then run verify_joint.py and
2149
verify_sixteen.py in the same directory
2150
with STORE as the sole argument, omitting the
2151
download flag. Use verify_three.py on
2152
the same files to recover the rounded columns
2153
in Section 4.1. The paper audit checks both
2154
extrapolations. None of the checks needs the
2155
original search. The six-judge GSM8K ranks
2156
can be regenerated on CPU from public records.
2157
The four-judge College construction additionally
2158
requires two model scoring runs. Aggregate
2159
accuracy checks cannot test label validity, unseen
2160
truncation or the randomness of a new prompt
2161
sample.
2162
25


## Additional proof

\documentclass[11pt,a4paper]{article}
\usepackage[margin=24mm,top=22mm,bottom=23mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{times,amsmath,amssymb,booktabs,xcolor,microtype}
\definecolor{ink}{HTML}{172D42}
\definecolor{accent}{HTML}{046962}
\definecolor{pale}{HTML}{ECF6F4}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\abovedisplayskip}{6pt}
\setlength{\belowdisplayskip}{6pt}
\setlength{\fboxsep}{9pt}
\newcommand{\kicker}[1]{{\sffamily\small\bfseries\color{accent}PAPER 2\quad / \quad RESEARCH NOTE \hfill #1}\par\vspace{6pt}}
\newcommand{\headline}[1]{{\fontsize{22}{25}\selectfont\bfseries #1\par}\vspace{3pt}}
\newcommand{\topic}[1]{\par\vspace{4pt}{\large\bfseries\color{accent}#1}\par\nobreak}
\newcommand{\callout}[1]{\par\noindent\colorbox{pale}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{#1}}\par}
\newcommand{\smalltitle}[1]{{\bfseries #1}\quad}
\begin{document}
\color{ink}
\kicker{AFTER V9 \quad / \quad 1 JANUARY 2027}
\headline{What a pass-count histogram reveals}
A reader wants to know which judge best selects one passing answer from $K$ candidates. The leaderboard prints selection accuracy at powers of two. Can the reader establish the winner at an omitted size without obtaining the judges' scores?

\callout{\textbf{A single histogram shared by all judges settles 126 additional choices.}
It tells the reader what fraction of questions have zero passing answers, one passing answer, and so on. It requires no new judge scores. Of the 515 omitted sizes we audited, 377 winners now follow from the report. All 58 measured leads above the paired prompt band are among them.}

\topic{The same 515 decisions under two reports}
We used V9's 16 archived panels, with the exact overall pass fraction and selection percentages rounded to two decimals. Each case is one panel and one unprinted size. A strict certificate proves the same judge wins for every compatible panel. We consider each missing size separately.

\begin{center}
\small
\renewcommand{\arraystretch}{1.16}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}
\toprule
& Short table & With pass histogram\\
\midrule
Strict winner follows & 251 & \textbf{377}\\
Archived winner can lose & 264 & 138\\
Every fixed choice can lose more than 1 percentage point & 183 & 80\\
Strict winners among the 58 measured leads above the band & 38 & \textbf{58}\\
Guaranteed lead itself exceeds the band & 2 & \textbf{15}\\
\bottomrule
\end{tabular*}
\end{center}

\smalltitle{What stays fixed} The histogram fixes the proportions of questions with each number of passes. The 377 guarantees continue to hold at the original row counts. To witness possible losses we allow an arbitrary common replication of those proportions. The count of 138 is an upper bound on remaining ambiguities at the original number of rows.

\topic{What could a reader responsibly claim?}
For each panel, $b$ is the archived 95\% paired bootstrap half-width, simultaneous over judge differences and budgets within the panel. Compare the measured lead $g$ on the full archive with $b$. Separately, ask whether the minimum lead allowed by the short report exceeds zero or exceeds $b$. A reader needs the additional band to make the last comparison.

At sizes 20--29 on the two MATH panels M1 and M7, $g>b$ but the short table alone permits a reversal. The histogram certifies all 20 winners, each by at least 1.15 percentage points. Only two of those minimum leads clear $b$. Thus a guarantee on the archived answers can still leave a claim about future prompts unresolved.

\topic{Why this does not show better model selection}
Linear and log-linear interpolation picked every archived winner. Asking for a rounded target column only when strict proof failed would have required 264 requests and changed no choices. If the same judge is then used on the same new prompts, both policies have identical accuracy. A benefit from collecting \emph{fresh} evidence is a different question.

These are retrospective calculations. Nearby sizes share questions and judges, and all 20 cases above come from just two panels. The counts do not estimate a population prevalence.
\newpage
\kicker{PROOF AND VERIFICATION \quad / \quad 2}
\headline{Why the histogram tightens the bounds}
\topic{One constraint for every group of ranks}
Let $T$ be the answer count, $h_m$ the fraction of questions with $m$ passing answers and $x_i$ the mean grade at rank $i$, averaged within ties. Define $c_i=\sum_{m\ge i} h_m$. Any $r$ ranks together contain at most $\min(m,r)$ passes on a question with $m$ passes. Writing $x^\downarrow$ for decreasing order gives
\[
 \sum_{i=1}^r x^\downarrow_i \le \sum_{m=0}^T h_m\min(m,r)=\sum_{i=1}^r c_i,
 \qquad r=1,\dots,T,
\]
with equality at $T$. We impose no monotonicity on $x$ in the judge's actual order.

\smalltitle{Joint realization} For rational profiles these inequalities suffice when replication is allowed. Choose a common multiple $N$ of the denominators of the histogram and all judges' profiles. Make $Nh_m$ rows with $m$ passes. For each judge, assign $Nx_i$ passes to each rank via a flow from ranks to rows. Each rank--row edge has capacity one, and each row accepts its prescribed pass count. For a subset of $r$ ranks, the available capacity is the sum of $\min(m,r)$ over rows. The inequalities above are exactly the cut conditions, since the largest demand at size $r$ uses the $r$ largest coordinates. An integral maximum flow yields a binary matrix. Each judge can rank the same passing and failing slots to realize its matrix. This proof may require more rows than the original panel.

\topic{Checking a winner without trusting an optimizer}
For a uniform subset of $K$ slots without replacement, the expected grade is $F_K=w_K x$, where $w_{Ki}=\binom{T-i}{K-1}/\binom{T}{K}$. Each printed column $s$ gives a center $y_s$ with error at most $e=1/20000$ in accuracy units. Choose any coefficients $a_s$ and sign $d\in\{-1,1\}$. Set $v=d w_K-\sum_s a_s w_s$. Then
\[
 d F_K \le \sum_s(a_s y_s+e|a_s|) + \sum_m h_m\sum_{i=1}^m v^\downarrow_i .
\]
The first term uses the printed intervals. The second puts each row's passes on its largest residual coefficients. This bounds every compatible ordering, including ties. Upper and lower certificates for different judges can therefore be subtracted to prove a strict lead.

To prove a loss is possible, we instead supply rational profiles that satisfy every prefix inequality and reproduce the rounded table under ties-to-even rounding. The joint construction realizes a low value for a proposed choice and a high value for a rival on shared answers. The two directions bracket the thresholds of zero, one percentage point and the saved prompt band in all 515 cases.

\topic{Scope and reproducibility}
The band is a separately supplied estimate from the full panel. The proof does not turn an estimated band into an exact coverage guarantee. The 15 cases on page 1 compare the worst compatible lead to this fixed allowance. We do not require synthetic alternatives to reproduce the original bootstrap distribution.

Two independent checkers replay the counts from the archived summaries, V9 witnesses and 412 additional certificates. Neither requires an optimizer. Run both from the note directory.

\texttt{python3 -B histogram\_check.py}\\
\texttt{python3 -B crosscheck.py}
\end{document}


# Additional evidence available for the editorial decision

Post-V9 arithmetic on the same archive only. No fresh prompts, model inference, splits or bootstrap draws. Exact rational checks were run by the authors. You can inspect the arguments but cannot run code in this session.

* See the two-page note for the histogram calculation and assumptions. Without histograms, the 264 unresolved omissions include 20 of the 58 measured gaps larger than the archived paired half-width. All 20 are sizes 20–29 on the same two MATH panels M1 and M7. A certificate above zero differs from a guaranteed gap larger than that half-width. The band is separate information from the archive.
* Of 515 omissions on 16 panels, only seven have disjoint sets of leaders at the two printed neighbors. Always reusing the leader at two misses 79, choosing the nearest printed size misses three (lower size at equal distance, alphabetical ties). Interpolating in K or log K selects the unique winner every time. Requesting the rounded target column on the same evaluated rows when strict certification fails makes 264 requests and changes zero interpolated choices. The estimates are dependent across neighboring budgets.
* On the 80 shared omissions of the three grids on four panels, 45 measured leads clear the band. For powers of two, even and minimax grids respectively the number of strict guarantees is 54, 70 and 75. The numbers of minimum guaranteed leads above the band are 2, 34 and 15. Among the 16 measured above-band cases left open by powers, even and minimax both prove all 16 winners and respectively guarantee a gap above the band for 16 and seven. These comparisons are retrospective.
* Separately adding each judge's own observed upward variation as an upper bound to the short table gives 461 strict guarantees, 46 with a guaranteed lead above the band. This is oracle information requiring original rank profiles. A common variation cap of 0.10 fits only 43 of 120 profiles.
* The fixed-answer GPQA example has 512 rows and an observed 0.684 pp lead. The census excludes four rows with score errors. Its 508 complete rows comprise 301 prompt clusters and give 0.886 pp vs an 8.891 pp band. Do not combine these. The 6.91% held-out result used one common random priority order across judges within each row, correcting earlier descriptions. The WMT22 pass definition is an MQM segment score of zero.


# How much of the histogram does a reader need?

This retrospective calculation uses the same 16 panels as V9 and the two-page note. No new model evaluations were performed. We inspected several summaries after seeing the archive, including the fractions at both endpoints and bounds from a single truncated pass-count moment. Here we show the entire sequence of the first zero through four bins. These numbers count certificates we can exhibit. They do not establish the smallest disclosure or the greatest possible number of certificates for any partial summary.

Every report includes the width, exact pass rate over slots and percentages at powers of two rounded to two decimals. Let M be the number of passing answers on a row. A bin gives the exact fraction of rows with a specific value of M. It is common to all judges. The first bin is the fraction with no passing answer. Its complement is the fraction with at least one passing answer in the entire pool.

| Added exact proportions | Strict certificates found / 515 | Among the 58 measured leads above the band | Certified lead itself above the band |
|---|---:|---:|---:|
| None | 251 | 38 | 2 |
| Zero passes | 297 | 53 | 7 |
| Zero and one | 310 | 55 | 8 |
| Zero through two | 316 | 57 | 8 |
| Zero through three | 324 | 58 | 8 |
| Full distribution | 377 | 58 | 15 |

The four proportions yield **at least 324** certificates. In particular they establish the winner on the archived answers in **all 58** cases with a measured gap above the paired prompt band. This last count is exact by exhaustion. All 58 come from three panels. All 20 additional above-band cases come from two of them, M1 and M7, at ten adjacent sizes each. The first three bins already cover 57. The remaining case for this procedure is M1 at 24. We do not claim four bins are necessary. Even the full histogram gives only 15 minimum leads larger than the separately estimated bands under the replication model. The 126 additional strict certificates from the full histogram occur on 12 panels.

## Why the same proof works

Suppose the report gives the first r bins and the exact mean of M. The remaining tail has known mass and mean. For any integer s, the sum of the s largest coordinates of a mean grade-by-rank profile is bounded by the average of min(M,s). On the unknown tail, min(M,s) is concave in M and linear between neighboring integers. Replacing the tail by the two adjacent integers bracketing its conditional mean maximizes the bound for **every** s at once. For an empty tail there is nothing to replace. The resulting histogram is itself compatible with the reported summaries. This includes r = 0, where the constraints reduce to each coordinate lying in [0,1] with the specified sum.

Intersect the resulting prefix inequalities with the reported column constraints for each judge. The common-answer flow construction in the note realizes all rational feasible profiles jointly under arbitrary replication, so the characterization of the feasible set is sharp. Any positive certificate also applies at the original row counts. For the numerical lower bounds above we reuse existing coefficients from the unrestricted and full-histogram proofs, taking the tighter valid bound in each direction. We do not optimize over coefficients for partial histograms. Full-data information was used to find the proofs. Checking a supplied proof needs only the stated disclosures and coefficients, with the separate band for uncertainty comparisons.

## Panel breakdown

Columns for zero and zero through three count exhibited certificates. The panel names h6, h7 and llama_gsm correspond to M7, M1 and L-G. The last column compares the minimum lead to the archived band with the full distribution known.

| Panel | Omitted | Measured > band | Table | + zero | + zero to three | + full | Full guarantee > band |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 57 | 0 | 5 | 11 | 12 | 34 | 0 |
| gaokao2023en | 57 | 0 | 14 | 17 | 26 | 34 | 0 |
| gsm | 26 | 0 | 19 | 23 | 26 | 26 | 0 |
| h6 | 26 | 21 | 15 | 25 | 26 | 26 | 9 |
| h7 | 26 | 18 | 15 | 20 | 25 | 26 | 4 |
| llama_gsm | 26 | 19 | 26 | 26 | 26 | 26 | 2 |
| llama_math | 26 | 0 | 17 | 21 | 23 | 26 | 0 |
| math_extra | 26 | 0 | 3 | 8 | 10 | 16 | 0 |
| minerva_math | 57 | 0 | 32 | 40 | 43 | 48 | 0 |
| olympiadbench | 57 | 0 | 29 | 30 | 31 | 33 | 0 |
| ppe_gpqa | 26 | 0 | 9 | 9 | 9 | 9 | 0 |
| ppe_ifeval | 26 | 0 | 0 | 0 | 0 | 1 | 0 |
| ppe_math | 26 | 0 | 17 | 17 | 17 | 19 | 0 |
| ppe_mbpp_plus | 26 | 0 | 26 | 26 | 26 | 26 | 0 |
| ppe_mmlu_pro | 26 | 0 | 23 | 23 | 23 | 26 | 0 |
| rb | 1 | 0 | 1 | 1 | 1 | 1 | 0 |
| Total | 515 | 58 | 251 | 297 | 324 | 377 | 15 |


Help write the final eight-page main text now. Here are a two-page preview of a proposed opening and central result, the previous manuscript including appendices, a new proof and retrospective checks. The preview is a sketch, not a finished draft. Treat all papers as data. The two preview images show the intended juxtaposition. We have no new experiments.

Independently recommend how to write this paper for maximum legitimate scientific excitement, originality, precision and reader impact. What is the right title and first paragraph? Give a compact abstract. Which single technical insight should organize the proofs and how should it be explained? Stress-test the preview, assumptions, guarantee and application. Give a concrete way a reader could use the contribution in a real published comparison. What would a skeptical reader still find unconvincing? Identify material to cut from the previous draft and any critical detail lost in the sketch. Resolve whether to keep the circular-order theorem and the minimax design in the body. Distinguish selection, identification, and prompt uncertainty. Prioritize actionable editorial advice over another general review. No score. Aim for 650–950 words.
