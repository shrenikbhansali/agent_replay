# Audit of the matched retrieval design

I checked [reading_proposal.md](reading_proposal.md), [hotpot_coord.py](hotpot_coord.py)
and its accompanying proof. The main statements hold for the supplied finite
score order and the stated cohort masks. Below is a stronger test using the
**already computed controls**, followed by proofs of sharp limits. All examples
are synthetic.

## A usable test invisible to every triple

In the order of the four historical positions within each cohort, draw a
uniform two-of-four mask for the incumbents. Give the entrants either this
same mask or its bitwise complement by a fresh fair coin. This uses exactly
four contextualized generators. Its effect against independent masks is

~~~python
gain3 = (z["same_gain"] + z["complement_gain"]) / 2
~~~

Apply the formula **per item and judge**, then average judges and pair articles
or question groups as planned. Use the same masks for R and Q. For the
before-grade EM bound the corresponding integer coefficient array is
`same + complement - 2*uniform` divided by 72, using the private slot masses.
Pool signed coefficients across judges and conditions first.

This lottery preserves each cohort's entire joint law and the joint law of
the generation modes of **every three named systems**, relative to independent
masks. Conditional on any incumbent mask, each individual entrant is equally
likely to receive either mode, and conversely. Every mixed triple has only one
member on one side. Therefore any predetermined decision based on up to three
such systems has exactly the same distribution. This includes their strings,
scores, grades and any paired records under fixed item-level banks. A cheap
selector looking across four or more systems, such as a full-menu vote, can
still change. A single deterministic permutation of the six masks cannot even
preserve all cross-pair probabilities, since one quarter of six is nonintegral.

The formula provides a fixed diagnostic free of historical search. Alternatively
choose among six permutations of the three complementary mask pairs on history
and randomize orientations independently, retaining the same triple guarantee.
The unrestricted historical optimum among 720 matchings generally lacks this
property. Treat any added contrast according to when it was specified.

## Sharp envelope

Use grades in $[0,1]$. The reference for the first two rows is uniform over
the indicated hard-budget masks. For the remaining rows the reference is the
product of the two uniform six-mask cohort laws. A diameter compares any two
admissible laws. Each number is sharp for a single question and fixed judge,
hence bounds arbitrary averages of those effects. Oracle means the best
available grade in the eight-slot menu.

| Constraints | Largest absolute departure from reference | Diameter | Oracle departure | Oracle diameter |
|---|---:|---:|---:|---:|
| Exactly 4 of 8, each system has half exposure | $17/35$ | $1/2$ | $17/35$ | $1/2$ |
| Exactly 2 per cohort, each system has half exposure | $17/36$ | $1/2$ | $17/36$ | $1/2$ |
| Uniform masks in each cohort | $1/3$ | $1/2$ | $1/4$ | $1/2$ |
| Also every cross pair agrees with reference | $5/36$ | $1/4$ | $1/9$ | $2/9$ |
| Also every triple agrees | $1/12$ | $1/6$ | $1/18$ | $1/12$ |
| Also every quartet agrees | $0$ | $0$ | $0$ | $0$ |

The pair, triple and quartet constraints are on the joint exposure bits, a
stronger release than a single accuracy statistic for each set. The bounds
apply to changes in expansion wherever the incumbent mask law is fixed. They
do not bound the absolute value of eight minus four itself. A difference of
two judge-condition effects can be bounded by adding their respective caps.
A simultaneously pooled EM certificate can be tighter.

**Half exposure only.** Fix an order of all sixteen slots, with a fixed
tie-break even between versions of one system. The strongest is selected with
probability $1/2$. Subject only to the hard mask support and half exposures,
the residual half may be any distribution on reachable backups. Pair a mask
realizing each backup with its complement. Under uniform masks, each reachable
backup gets at least $1/M$ unconditional mass where $M$ is 70 or 36. Thus the
largest shift from uniform is $1/2-1/M$. For equality designate one feasible
mask whose eight responses are wrong, with all opposite-mode responses correct.
A perfect selector fails on exactly the designated mask. Complementary
two-mask lotteries can either include or avoid it.

**Uniform cohorts.** Independently draw two complete pairs of cohort winners
$(A,B),(A',B')$ from any coupling. Write $f$ for the grade of the higher
endpoint. The gain over independent masks equals

$$
\tfrac12 E[f(A,B)+f(A',B')-f(A,B')-f(A',B)].
$$

The bracket is zero when the strongest two copies are on the same side.
Otherwise it is the signed grade difference between the second and third
copies. Indeed, either pairing keeps the strongest. One pairing collides
the top two, the other keeps them apart. In particular any repeated winning
slot on the same side gives zero. With $p,q$ the standalone distributions
of winning **slots**, the absolute effect is at most

$$
\tfrac12 P(A\ne A', B\ne B')
\le \tfrac12(1-\max\{\sum p_i^2,\sum q_j^2\}).
$$

This score-only bound improves with concentrated winners. It is sharp for
any identical endpoint frequencies, by matching equal indices, interleaving
$A_1>B_1>A_2>B_2>\dots$ with A correct and B wrong. Each four-reader cohort
has a top slot repeated three times among six, so its collision probability
is at least $(9+1+1+1)/36=1/3$. The strongest global slot still wins with
probability $1/2$ under every law.

For explicit equality let the first reader's retrieved slot in each cohort
be its top. If absent, one of the last three readers is cold. Rank its cold
slot above all remaining available alternatives. This realizes a top with
three copies and three distinct backups. Interleave the cohorts by decreasing
rank, A first, with all A slots correct, B wrong. Matching like ranks gives
one, independent gives $2/3$, and pairing every top copy with an opposite
backup gives $1/2$. When equal EM labels need different scores, use distinct
renderings with the same normalized answer. No assumption of equal verdicts
on normalized variants is required. Mere normalized equality cannot substitute
for identical slots in the collision bound.

For binary oracle utility with cohort coverages $p,q$, the effect equals
$pq-P(\text{both cover})$. The absolute covariance is at most $1/4$.
Make one designated slot in each cohort the only correct one there, then
synchronize or oppose their presence to attain both ends. Threshold integration
extends all binary upper bounds below to arbitrary bounded grades, since
thresholding the maximum commutes with taking the maximum.

## Why triples are especially simple

Partition the six masks within each cohort into three complementary pairs,
called classes $1,2,3$. Each class has two orientations. Every triple-preserving
law is obtained by coupling uniform classes in any way and drawing both
orientations as independent fair coins given the classes.

To see necessity, knowing two specific incumbents were both exposed identifies
the entire incumbent mask. Triple agreement makes each entrant bit conditionally
fair. With two-of-four masks, fair bits imply equal weights on each mask and
its complement, since the events that two given bits are both one and both zero
are equiprobable. Apply the same argument with cohorts reversed. Each
$2\times2$ class block must therefore be constant. Sufficiency follows from
the conditional fairness argument above. Every mixed quartet with two bits
per cohort can identify a full mask pair via its all-ones event, forcing the
product law if quartets agree.

Choose orientation one to contain the cohort's strongest slot. For a fixed
class, orientation zero has one deterministic backup winner. Given the
two classes, there are four equiprobable orientation pairs. Three involve
a top slot and thus depend on at most one class. They cancel between laws.
The entire difference is **one quarter of a three-by-three backup matching
effect**. The collision bound on three uniform backups is $1/3$. Since the
strongest backup always wins if present, the diameter is at most $2/3$.
Multiply by $1/4$ for the table. Interleaving backups as above gives $1$,
$2/3$ and $1/3$ by identity, independence and a cyclic shift that leaves
only the highest A backup winning. The same-mask-or-complement rule attains
the upper endpoint for aligned classes.

For binary oracle the same reduction holds, using each cohort's highest-grade
slot and backups. Among three equiprobable backups each side covers with
probability in $\{0,1/3,2/3,1\}$. The covariance bound becomes $2/9$ and
the diameter $1/3$ before multiplying by $1/4$. Both are attained by a
single successful backup on each side. The top slot can be correct as well.


## Pair agreement, proof of the intermediate row

For completeness this section derives the less immediate $5/36$ limit.
Write each cohort's signed exposure vector as $\pm v_i$, where the three
$v_i$ are the two-plus two-minus vectors starting with plus. They are
mutually orthogonal. Orient each class so its strongest available cohort
slot occurs at sign one (flip a class if needed). Cross-pair agreement is
equivalent to zero expected outer product of the two signed vectors. By
orthogonality this says the two diagonal entries of every $2\times2$ class
block sum to the same amount as its off-diagonal entries.

Write $X,Y,Z,W$ for the three-by-three arrays of masses for orientation
pairs $00,01,10,11$ in units of $1/12$. Thus

$$
 X+W=Y+Z,\qquad
 {\rm row}(X+Y)={\rm row}(Z+W)=
 {\rm col}(X+Z)={\rm col}(Y+W)=2\mathbf1.
$$

All entries are nonnegative and each array totals three, since the two
top-slot indicators are fair and pairwise independent. Independent $X$ has
every entry $1/3$. For any rectangle $I\times J$ of size $a\times b$ its
$X$ mass $x$ satisfies

$$
 x\le\min(3,2a,2b,2(a+b)/3).
$$

Indeed $X\le Y+Z$, and $Y$ on these rows plus $Z$ on these columns is at
most $2a+2b-2x$.

**Selection.** Suppose A's top wins globally. Its three copies cancel. Any A
backup above B's top also contributes a fixed amount. In each remaining A
row the B top wins whenever present. For binary grades complement the grades
if necessary so the B top is wrong. The effect is then, up to this global
sign,

$$
\tfrac1{12}\sum_{ij}(X_{ij}-1/3)D_{ij},
$$

where $D$ is the backup-vs-backup success table with the fixed A rows
zeroed. Its rows are nested. For two A backups, if the higher is right it
weakly dominates the lower against every B backup. If wrong, it is weakly
dominated. Both $D$ and its complement have nested rows. Their effects have
opposite signs because $X$ totals three.

Let $k$ be the number of ones. For $k\ge4$ the positive excess in the sum
is at most $3-k/3\le5/3$. For $k=1,2$ the ones fit in a single row or column
and the excess is at most $2-k/3\le5/3$. For $k=3$ use either a single
row or column, or a $2\times2$ rectangle with mass at most $8/3$.
This proves $5/36$. The diameter is at most $3/12$.

Here are exact witnesses. Both tops outrank the backups, B's top is wrong.
Order backups $A_1^+>A_3^->B_1^+>A_2^->B_2^->B_3^-$ with plus denoting
success. Realize arbitrary backup order as in the uniform-cohort construction.
Then $D$ has rows $111,100,000$. For any permutation $(a,b,c)$ of $(1,2,3)$,
let $X=Z$ have unit entries at $(a,2),(a,3),(b,1)$ and zero elsewhere.
Let $Y=W$ have unit entries at $(c,2),(c,3),(b,1)$. These satisfy all
constraints. The choices $(1,2,3)$ and $(2,3,1)$ give success masses
three and zero against $4/3$ independently, attaining both claims.

**Oracle.** For binary coverage a nonconstant isolated failure event excludes
at least one specific correct slot. Orient by that slot. Then failure is
orientation zero in a subset of classes. Joint failure has mass $x/12$ on
a rectangle, compared to $ab/36$ independently. For sizes $1\le a\le b\le3$,
the rectangle bound gives $x\le4/3,2,2,8/3,3,3$ respectively for
$11,12,13,22,23,33$. The complementary single row for $23$ also gives
$x\ge1$ there. For $33$ the mass is fixed. Hence
$|x-ab/3|\le4/3$ and the largest possible range is $8/3$.

Both extremes are possible for failure on classes 1 and 2 in orientation
zero on each side. Make the distinguished slot correct and, when absent,
only the class-3 backup correct. For zero joint failure use the preceding
construction with $(a,b,c)=(3,1,2)$ and exchange columns 1 and 3 in
all four arrays. For the high endpoint use

$$
X={\rm diag}(4,4,1)/3,\qquad
Y=\frac13\begin{pmatrix}2&0&0\\0&2&0\\2&2&1\end{pmatrix},
\quad Z=Y^\top,\quad W=Y+Z-X.
$$

## The judge interaction can double the effect

The departure bounds in the first numerical column are also **jointly sharp**
for two judges looking at the *same* response and grade table, with opposite
signs under a common assignment. Thus no universal smaller cap than twice that
column follows for R-minus-Q gains merely from holding the answer bank fixed.

For the uniform-cohort and triple examples, keep A correct, B wrong. Judge 1
interleaves A then B, judge 2 interleaves B then A, both in the same index
order. The same matched indices give opposite extremal gains. For triples
it suffices to do this on the backups. For pairs, use the upper witness
$X=Z,Y=W$ with $(a,b,c)=(1,2,3)$. Judge 1 uses both cohorts' first retrieved
slots and the last three cold backups. Judge 2 uses the disjoint slots, the
first cold and the last three retrieved. Complementary orientation leaves
backup indices unchanged within a class. Judge 2 therefore sees $W$ in place
of $X$. This is exactly $X$ with rows 1 and 3 exchanged. Exchange the same
rows of the backup order for judge 2 and complement the grades of these
disjoint endpoints. The two gains are $5/36$ and $-5/36$.

For the first two rows choose a target mask. Let every retrieved response be
right and every cold response wrong. Judge 1 prefers the four systems
retrieved in the target, with cold outputs ahead of retrieved within that
group. Judge 2 prefers the other four systems, with retrieved outputs ahead
of cold there. Judge 1 succeeds only on the target and judge 2 fails only
there, since every distinct allowed mask moves at least one exposure each
way. Use the same fair target/complement lottery for both. All constructions
allow the same eligibility-independent scores per slot throughout. They say
nothing about which of these orders actual model verdicts can produce.

## The prefix result survives more than two cohorts

The original prefix proof and the suffix-capacity greedy in
[hotpot_coord.md](hotpot_coord.md) are correct. There is a stronger projection
statement. Let any number of cohorts have $m$ equally likely endpoints each,
one shared strict order and a scalar grade per endpoint. Order all endpoint
copies, including repeated ones. Let $h_r$ be the maximum count of any one
cohort in the first $r$ copies. A vector $p$ of winning probabilities multiplied
by $m$ is attainable iff

$$
0\le p_i\le1,\qquad \sum p_i=m,\qquad \sum_{i\le r}p_i\ge h_r\quad\forall r.
$$

Necessity follows since one round can contain only one member of each cohort.
For a zero-one vector start a new round at each winner. Place each loser in
any earlier round lacking its cohort. For a loser of cohort $g$ at position
$r$, the number of rounds started strictly exceeds the number of previous
members of $g$ by the prefix constraint. At the end every round is complete.
For a fractional vector, let $P_r$ be its prefix sums and $U$ uniform on
$[0,1)$. Differences of successive $\lfloor P_r+U\rfloor$ entries give a
zero-one vector satisfying every integer prefix requirement and having mean
$p$. This proves exactness even though multiway couplings themselves need
not decompose into complete rounds. The same suffix greedy and binary formula
apply with six replaced by $m$.

This projection needs a **single order**. Across several items or judges a
common multiway law can strictly outperform all permutation matchings.
For three cohorts with two alternatives each, use four equally weighted
questions, one for each even-parity bit triple. On a question, give each
target alternative the correct answer and all opposite alternatives a higher
score but a wrong answer. Only the exact target triple succeeds. The uniform
law on even parity keeps every marginal fair and earns $1/4$. Every two-round
matching pairs complementary triples, exactly one even, earning $1/8$.
The original two-cohort aggregate assignment is unaffected.

## Implementation and scope

* The ordering in the module is compatible across masks. Within a cohort
  the first maximum wins and exact between-cohort ties favor the incumbent.
  In the prefix proof a copy tie can be broken arbitrarily only when the
  copies cannot change the relevant comparisons. The implemented sort
  keeps historical priority first.
* Numerical maximization compares exact integer objectives for represented
  binary64 inputs. Pass rational component weights for mathematical ties.
  The emitted decimal summaries and float EM coefficient sums are numerical
  reports, so keep integer slot counts to verify marginal equalities and
  tight zero bounds. The receipt verifies actions conditional on supplied
  scores. Split provenance, answer normalization, and alignment remain
  upstream responsibilities.
* Individual hindsight endpoints and best common laws answer different
  questions. No universal gain for a particular fixed matching follows.
  For example choose one target mask pair per item. Have each generator
  fail in its target mode and succeed otherwise. A perfect selector fails
  only on that pair. Generate targets with uniform classes, independent
  orientations and either identical or cyclically shifted class labels
  between cohorts. The two worlds have the same isolated cohort laws and
  every three-system record in distribution. Yet same-or-complement exposure
  fails on $1/12$ versus zero respectively, against $1/36$ under independent
  masks in either world. Such indistinguishability concerns pooled records,
  since linked item-level tables of all slots identify the answer.
* Independent checks used only tiny synthetic calculations. I enumerated the
  two-cohort prefix criterion and binary endpoints for all interleavings and
  binary grades with $m=2,3,4$ (19,296 cases), and directly verified the
  pair and triple witnesses' exposure counts and utilities including the
  oracle examples. The hierarchy is a
  mathematical refinement. This audit did not check priority in the literature.
