# Exact certificates for retrieval exposure constraints

Eight systems each have two fixed responses on a question. Assign exactly two
of the first four and two of the last four the retrieved mode. The reference
law draws the two cohort masks independently and uniformly. Require every set
of at most $d$ named systems to have its reference **joint** exposure law.
For $d\ge2$ this already forces uniformity within each cohort, since its two
exposed names identify its entire mask.

A pointwise judge induces one strict order on all 16 slots, including any
fixed tie breaks. Each slot has a fixed grade in $[0,1]$. The selector takes
the highest-ranked eligible response. The oracle takes the highest grade.
A departure is the largest absolute change from the reference law. A diameter
is the largest difference between two admissible laws for the **same** grade
table and judge. The interaction is the largest absolute change in the
difference of two judges on the same responses, grades and pair of laws,
one of which is the reference.

| Exposure order | Selector departure | Selector diameter | Oracle departure | Oracle diameter | Judge interaction |
|---|---:|---:|---:|---:|---:|
| Pairs | $5/36$ | $1/4$ | $1/9$ | $2/9$ | $5/18$ |
| Triples | $1/12$ | $1/6$ | $1/18$ | $1/12$ | $1/6$ |
| Quartets | $0$ | $0$ | $0$ | $0$ | $0$ |

These are worst cases attained on one question. They also bound averages
with nonnegative weights summing to one. Every four-reader decision made
within a single cohort is unchanged in distribution. Thus eight-reader
payoff differences are also differences in the payoff from expansion.

## Reproduce with Python 3.10 or later

The verifier and tests use only the standard library. They accept no
model outputs or external datasets. From the directory with these files run

~~~sh
python3 -B reading_cert.py
python3 -B test_reading_cert.py -v
python3 -B reading_cert.py --emit | python3 -B reading_cert.py --verify -
~~~

The first command constructs and checks the proof. The last runs generation
and verification in separate processes. To preserve the roughly 12 kB proof
object, redirect the **--emit** output to a JSON file and pass its name after
**--verify**. The verifier checks supplied witnesses
without invoking either witness generator. All objective comparisons use
integers and rational fractions. The upper proof covers **arbitrary real
probabilities**, although integer counts suffice for the examples.

## Why a small finite proof suffices

Fix the two laws and score order. For the selector, threshold each slot grade
at a common level $u$ and integrate over $u\in[0,1]$. This recovers every
payoff. The same argument works for oracle utility because thresholding
commutes with taking the maximum. It suffices to bound binary grades.

Within each cohort designate its highest slot and label its system first.
Complement the entire cohort's bits if needed to make this slot retrieved.
These operations preserve the constraint family and reference law. Of six
masks, three include this top slot and therefore have the same winner.
The remaining three provide three backup winners. They can be put in rank
order by relabeling the other three systems, since when the first system is
cold, exactly one other system is cold and its index labels the mask.
Repeated winners may occupy several consecutive positions.

Let A be the cohort whose top wins globally, and let $X$ be the nine cells
with both top slots absent. From each cell subtract the outcome from the same
A mask facing B's top. This row term has constant expectation under every
admissible law. The residual vanishes off $X$. In a row where A beats B's
top it vanishes everywhere. In every other row the subtracted grade is the
grade of B's top, so all nonzero entries have the same sign. After removing
this common sign, we need only bound a zero-one board on $X$.

The verifier examines all $\binom73=35$ interleavings of the two ranked
four-element lists with A first and all $2^8$ binary grade vectors. It checks
the reduction cell by cell. The board rows are nested. For any two A backups,
the higher one weakly dominates the lower if correct and is weakly dominated
if wrong. Permuting rows and columns gives exactly **20** distinct sorted
row-length triples. Breaking ties into copies or admitting extra grade
vectors only enlarges the upper-bound class.

For oracle failure each cohort with at least one correct slot must omit that
slot. Orient by it. The failing masks on that side are a subset of its three
backups. Joint failure is therefore a rectangle on $X$. If one cohort has
no correct slot, the payoff depends only on the other side and cannot vary.
The verifier enumerates all 256 grade patterns per cohort and checks the
**10** canonical rectangle shapes including the empty board.

## Checking an upper witness

Index the 36 columns by ordered mask pairs in the supplied order, first
cohort outermost. Both axes use **0011, 0101, 0110, 1100, 1010, 1001** so
complements align by class. For a lexicographic layout, reverse the last three
entries on each axis. For each subset of up to $d$ bits, include the indicator
that all those bits are one, also including the constant. The row span of
these vectors has dimension 20, 32 or 36 for $d=2,3,4$. Any vector in it
has exactly the same expectation under every admissible law. The verifier
uses integer elimination to establish membership.

For every canonical board $f$, the proof supplies two vectors of 36 integers
$L,H$. The verifier checks both row-span memberships and all pointwise
inequalities $L\le3f\le H$. Consequently every admissible expectation lies in

$$
\left[\frac{\sum L}{108},\frac{\sum H}{108}\right],
\qquad \text{with reference }\frac{\sum f}{36}.
$$

Take the maximum width and maximum distance from the reference over the
applicable shapes. A board's own interval may be loose. Matching lower
examples certify the global maxima.

For intuition, the pair majorants use rectangles. For each side the six
masks form three complementary pairs, each with orientation zero for a
backup and one for the top. Take a row subset and column subset of classes
covering a rectangle. Let $R,C$ mark the corresponding backup rows and
columns, respectively. On those class pairs let $B$ be $+1$ for matching
orientations and $-1$ otherwise, zero outside these classes. Then $R+C+B$
is nonnegative and equals three on the rectangle. The signed indicator of
an individual complementary pair within one cohort is a linear function of
its bits. For example, if positions $i,j$ are its exposed names, the
function $x_i+x_j-1$ distinguishes that mask and its complement and is zero
elsewhere. Hence $B$ is observable at degree two. At degree three,
restricting a backup row to columns with the other top absent is observable
directly. At degree four every cell is observable.

## Checking the lower examples

The proof object includes explicit integer frequencies summing to 36,
sixteen binary grades and two strict orders of the same slots. Slot ID is
twice the zero-based system index plus its mode bit. Each cell has eight
eligible slots. The verifier reads the winner directly from these slots,
or takes the maximum grade for the separate oracle witness. It checks all
joint bit contingency tables through the stated degree, independently of
the upper proof. Here are the resulting payoffs in units of $1/36$.

| Order | Selector low, reference, high | Oracle low, reference, high |
|---|---:|---:|
| Pairs | 0, 4, 9 | 28, 32, 36 |
| Triples | 21, 24, 27 | 30, 32, 33 |
| Quartets | 24, 24, 24 | 32, 32, 32 |

In each selector example the second judge has the opposite extremal gain
on the same high law, attaining the triangle-inequality bound for the
interaction. For triples the high law simply chooses the same mask or the
complementary mask in the other cohort by a fair coin. No member of either
cohort changes its marginal response distribution. The effect comes from
the comparisons available across the two cohorts.
