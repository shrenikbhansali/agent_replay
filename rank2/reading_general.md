# Exact coupling bounds for two cohorts with complementary exposure patterns

This extends [the four-system audit](reading_audit.md). The main addition is an exact formula for **each binary menu under pair agreement** and a sharp bound over all such menus. It uses two minima of a sorted row-length vector. The three-class result gives $5/36$ for the largest change from independent cohort draws. For $m$ classes the limit is $13/64$. Pair agreement here means equality with the specified hard-budget reference for the joint exposure bits of every pair of named systems.

## Setup and scope

In each cohort let the allowed masks consist of $m$ complementary pairs. Their signed representations are $\pm v_i$, $i=1,\ldots,m$, with entries $\pm1$. Assume the $m$ representatives are linearly independent **in each cohort**. Require the marginal law of each whole cohort mask to be uniform on its $2m$ masks. Reference draws are independent **between cohorts**. Dependence among bits within a cohort is generally necessary. For a hard half budget take each $v_i$ balanced. That balance is compatible with the construction below but unnecessary for the proof.

One fixed question, answer bank, scalar score order and tie priority apply to all assignments. Each system provides one slot indexed by its assigned bit. Each slot has a grade in $[0,1]$. Selection returns the grade of the highest-scoring available slot. Oracle returns the highest available grade. We optimize over joint laws of the two masks. Since the incumbent-only law is fixed, all differences also describe changes in the benefit of adding the second cohort. They are **neither** the level nor an upper bound on the level of that benefit.

Let $s_*=\lceil3m/2\rceil$, $h=\lfloor3m/2\rfloor$, and define

$$
K(6p+r)=3p^2+2p+pr+c_r,\qquad (c_0,\ldots,c_5)=(0,1,1,2,3,4).
$$

For $m\ge2$ the following are uniform sharp bounds. A departure is absolute difference from the reference. A diameter compares two admissible laws. Sharpness takes a supremum over banks and eligible mask families. **A particular mask family can have a smaller bound**, for instance when distinct backup winners cannot be realized.

| Additional agreement | Selection departure | Selection diameter | Oracle departure | Oracle diameter |
|---|---:|---:|---:|---:|
| None | $(3m-1)/(8m)$ | $1/2$ | $1/4$ | $1/2$ |
| Pairs | $1/4-K(s_*)/(4m^2)$ | $1/4$ | $\lfloor h^2/4\rfloor/(4m^2)$ | $h/(6m)$ |
| Triples | $(m-1)/(8m)$ | $(m-1)/(4m)$ | $\lfloor m^2/4\rfloor/(4m^2)$ | $\lfloor m/2\rfloor/(4m)$ |
| Quartets | $0$ | $0$ | $0$ | $0$ |

For $m=1$ pair and stronger agreement force independence. The first row remains valid. Every upper bound for binary grades extends to bounded grades by integrating over common grade thresholds. The exact per-menu formula below uses binary grades. For fractional grades its thresholdwise use gives a bound, since different thresholds might prefer different couplings.

The full two-of-four mask family has $m=3$ and orthogonal representatives. For larger cohorts the full half-exposure family generally violates the rank assumption. For example the ten classes of three-of-six lie in a five-dimensional space. **Do not extrapolate to those full families.** A designed support satisfying all hypotheses for each $m$ is given below.

## 1. What the low-order information fixes

Orient each class so that bit 1 of its orientation denotes presence of that cohort's strongest slot. In this paragraph the orientation bits are auxiliary labels for the two masks of a class. At orientation 0 the winner is a fixed backup indexed by class. Use $X,Y,Z,W$ for the joint mass matrices at orientation pairs $00,01,10,11$, multiplied by $4m$. They have $m$ rows and $m$ columns.

Pair agreement is equivalent to

$$
X+W=Y+Z.
$$

Indeed, cross-cohort second moments of the signed exposure bits vanish iff $V_A(X-Y-Z+W)V_B^\top=0$, where each $V$ has the oriented representatives as columns. Multiply by left and right inverses. All within-cohort moments already agree. The marginal constraints require row sums of $X+Y$ and $Z+W$ and column sums of $X+Z$ and $Y+W$ all equal to 2. In particular, all four matrices total $m$. If $x,c$ denote row and column sums of $X$, then $Y$ has margins $(2-x,c)$, $Z$ has margins $(x,2-c)$ and $W$ has margins $(2-x,2-c)$.

Triple agreement forces $X=Y=Z=W$. Take products of two bits in A and one in B using signed coding. The two-bit feature matrix now has columns $v_i\otimes v_i$, which are independent by applying tensor products of a left inverse. Repeated coordinates are allowed because the signed bit squared is constant, giving an already fixed lower moment. These equations give $X+Z=Y+W$. Reverse cohorts for $X+Y=Z+W$. Together with pair agreement this proves the claim. Conversely the four equal matrices give independent fair orientations conditional on both classes, which implies all the required moments. Every common matrix is doubly stochastic. A pair of signed bits on both sides, using the two tensor feature matrices, then identifies the class coupling as well, so quartet agreement forces reference. Matching all moments up to order $t$ is equivalent to matching all corresponding joint bit distributions by expansion of the indicator of each bit pattern.

## 2. An exact pair projection

For a candidate matrix $X$ of total $m$, the following criterion is necessary and sufficient. Write $X=a+b$ for nonnegative matrices satisfying

$$
\sum_j(2a_{ij}+b_{ij})\le 2,\qquad
\sum_i(a_{ij}+2b_{ij})\le 2. \tag{1}
$$

Necessity follows by splitting $X\le Y+Z$ cellwise with $a\le Y$, $b\le Z$. For sufficiency fill $Y$ starting from $a$ to margins $(2-x,c)$ and $Z$ starting from $b$ to margins $(x,2-c)$. The residuals are nonnegative by (1) and $a,b\le X$. The residual row and column totals agree for each fill, so their normalized outer product works when the total is positive. Now $W=Y+Z-X\ge0$ has the required margins.

Equivalently, with $x_i,c_j\le2$, all rectangles must satisfy
$X(I,J)\le\sum_{i\in I}(2-x_i)+\sum_{j\in J}(2-c_j)$. This is ordinary capacitated flow. Send each cell's mass to its row or column with the displayed capacities. For any collection of cells with incident rows $I$ and columns $J$, the full rectangle has at least that much demand and the same neighbors. Thus the rectangle tests suffice by max flow and min cut.

Let $D$ be any set of cells. Maximize $t=\sum_D(a_{ij}+b_{ij})$ under (1) **only on $D$**, dropping the prescribed total. Denote the optimum by $t_D$. Then the exact maximum $X(D)$ is $T(D)=\min(m,t_D)$. If $t_D\ge m$, rescale the maximizing charges to total $m$. Otherwise the residual row and column capacities each sum to at least $2(m-t_D)$. Add $m-t_D$ more units of $a$ by an outer product proportional to those residual capacities. Each row is charged twice and each column once, within the residuals. No added mass can touch $D$, since that would contradict optimality on $D$. This proves the extension and gives the sharp minimum $m-T(D^c)$ by complementation.

## 3. Why the required shapes are simple

Relabel cohorts if needed so A's top beats B's. Complement all binary grades temporarily if B's top is correct. The following calculation therefore has B's top wrong.

A's top and any A backup beating B's top give a fixed contribution

$$
c_0=\tfrac12 y_{A,\mathrm{top}}+
  \tfrac1{2m}\sum_{i:\,A_i>B_{\mathrm{top}}} y_{A,i}.
$$

Set the corresponding backup rows to zero. In other rows put a one at $(i,j)$ iff the better of backups $A_i,B_j$ is correct. This is $D$. The utility is $c_0+X(D)/(4m)$. Indeed, with B's top present the remaining rows cannot score. With both tops absent the meeting is exactly the corresponding cell of $X$. If grades were complemented, subtract this formula from one and reverse the interval ends.

The success rows of $D$ are nested. Give each slot a distinct positive strength respecting the total score order, and negate it when the grade is zero. A meeting is successful exactly when its two signed strengths sum to a positive number. Sorting rows and columns by their signed strengths and placing the zeroed rows last gives a Ferrers shape (a left-justified array of nonincreasing row lengths). Its complement is another such shape after reversing both orders. Conversely every Ferrers shape is possible with distinct backups by interleaving successful A backups and unsuccessful B backups in the indicated order, placing both tops above all backups.

For sorted row lengths $h_0,\ldots,h_{m-1}$ put $h_m=0$. Define

$$
A=\min_{0\le i\le m}(2i+h_i),\qquad
B=\min_{0\le j\le m}(j+2h_j).
$$

**Exact formula.** The selection interval, before undoing any grade flip, is

$$
c_0+\frac{1}{4m}[m-T(D^c),T(D)],\qquad
T(D)=\min\{m,\,2(A+B)/3\}. \tag{2}
$$

The product value for $X(D)$ is $|D|/m$. Randomization between endpoint laws attains every intermediate utility.

**Proof.** The dual to the restricted maximization in (1) minimizes $2\sum u_i+2\sum v_j$ over nonnegative row and column prices with $2u_i+v_j\ge1$, $u_i+2v_j\ge1$ for every cell in $D$. Prices above one can be clipped. Every vertex of this clipped polytope uses only $0,1/3,1$. To see why, the least partner price for $s\in[0,1]$ is $g(s)=\max(1-2s,(1-s)/2)$, a decreasing piecewise linear involution. In the graph of tight edge constraints, if any price is outside the three displayed values, its connected component alternates between $s$ and $g(s)$ on the two sides. Vary $s$ slightly in both directions. All tight constraints remain tight, the box remains satisfied and the slack inequalities stay slack. The original point is the midpoint of two different feasible prices. The same argument applies to an isolated nonboundary price.

Because neighborhoods are nested, larger row prices can be placed first without increasing cost or violating a constraint. Suppose the first $i$ rows have price 1, the next $j-i$ have price $1/3$ and all later rows price zero. Minimum column prices are 1 on the first $h_j$ columns, $1/3$ through $h_i$ and zero thereafter. The objective is $2(2i+h_i+j+2h_j)/3$. The two minimizing indices obey $i\le j$. Otherwise $2(i-j)\le h_j-h_i$ from the first minimum, but $2(h_j-h_i)\le i-j$ from the second. Strong LP duality gives (2).

## 4. Sharp envelope for the selector

Use zero-based cell coordinates $(i,j)$. For its $A,B$ as above, $D$ contains

$$
D_{A,B}=\{(i,j):2i+j<A\ \text{or}\ i+2j<B\}.
$$

Both $A,B$ lie between zero and $m$. Among pairs with $A+B=s$, the smallest such shape has $A=\lceil s/2\rceil$, $B=\lfloor s/2\rfloor$. For proof take $A>B$ and compare the two increments to $D_{A-1,B}$. The first increment, increasing $A-1$ to $A$, counts solutions $2i+j=A-1$, $i+2j\ge B$. The second, increasing $B$ to $B+1$, counts $i+2j=B$, $2i+j\ge A-1$. The first permits nonnegative integer $i$ up to $\min((A-1)/2,(2A-2-B)/3)$ and the second permits $j$ up to $\min(B/2,(2B-A+1)/3)$. The first upper limit is at least the second. Symmetry finishes the balancing argument.

The size of this balanced shape is $K(s)$ above. Starting at zero, the increments $K(s+1)-K(s)$ are $1+\lfloor d/3\rfloor$ for $s=2d$ and $1+\lfloor(d-1)/3\rfloor$ for $s=2d+1$, by counting the newly allowed boundary cells. Summing in groups of six gives the formula.

The excess in $X(D)$ over the product value is thus at most

$$
\min(m,2s/3)-K(s)/m .
$$

This is maximized at $s_*$. Beyond it only the cost $K$ can increase. Earlier full steps gain $2/3$ and cost at most $(1+m/4)/m\le2/3$ for $m\ge3$ (directly $1/2$ or less for $m=2$). For odd $m$ the final step gains $1/3$ and its cost is $p/m$ for $m=4p+1$ or $(p+1)/m$ for $m=4p+3$, both at most $1/3$. Apply the same reasoning to the complement for the opposite departure.

**Attainment.** Use the balanced shape $D_{A,B}$ with $s=s_*$. Its actual two minima are at least $A,B$, hence (2) gives $T(D)=m$. An optimizing coupling can be built by solving the small LP (1) on this shape, scaling and filling as above. For a direct construction, split the sorted shape into the following disjoint active rows and columns. The formulas below give the masses of $X$ before the factor $1/(4m)$.

### Explicit construction without optimization

Represent a row or column group by its zero-based indices. For $m=4p+r$, put $a=\lceil s_*/2\rceil$, $b=\lfloor s_*/2\rfloor$. For each $i=0,\ldots,p-1$ put unit mass in row $i$ at columns $a-1-2i,a-2-2i$. Charge these two units to their columns (the variable $b_{ij}$ in (1)). Also put unit mass in column $i$ at rows $b-1-2i,b-2-2i$ and charge them to their rows. All such cells satisfy the defining inequalities of the shape. The early rows and columns each use capacity 2 and the late rows and columns touched by these assignments each use capacity 2. The central rectangle starts at $(p,p)$ and has zero extent if $r=0$.

The central unused rectangle, after shifting its origin to $(p,p)$, contains the same defining shape with parameters $a-3p,b-3p$. Its rows before the late rows number $b-3p$, and columns before the late columns number $a-3p$. Add the following mass there, using local coordinates. The resulting total is $4p+r$.

| $r$ | Central parameters | Remaining assignment |
|---|---|---|
| 0 | $(0,0)$ | Empty |
| 1 | $(1,1)$ | One unit at $(0,0)$ charged to the row |
| 2 | $(2,1)$ | One unit at each of $(0,0),(0,1)$ charged to the columns |
| 3 | $(3,2)$ | One unit at each of $(0,1),(0,2)$ charged to the columns and one at $(1,0)$ charged to the row |

To attain zero on $D$, rotate the constructed mass and charges by $180^\circ$. The shape and its rotation are disjoint for $m\ge2$. A cell satisfying the first inequality before and after rotation would imply $3(m-1)\le 2A-2$, impossible since $A\le m$. The second inequality works the same way. For opposite inequalities the sum of the left sides is at least $2(m-1)$, while the right sides allow at most $s_*-2<2(m-1)$. Thus the same menu attains both the departure and diameter bounds. This yields $1/4-K(s_*)/(4m^2)$ and $1/4$ after restoring probability units. Since $K(s_*)=3m^2/16+O(m)$ the first constant tends to $13/64$.

## 5. Pair agreement for oracle coverage

A nonconstant binary cohort failure event requires absence of a designated correct slot. Orient by that slot. Failure occurs on some subset of backup classes. The joint failure event is a rectangle of size $a\times b$ inside $X$. For a constant cohort event the departure vanishes. Applying (2) to a rectangle and its complement gives the sharp interval

$$
L=\max(0,2a+2b-3m),\qquad U=\min(m,2a,2b,2(a+b)/3).
$$

For instance the rectangle minima are $\min(b,2a),\min(2b,a)$ and its rotated complement has minima $\min(m,2(m-a)+m-b),\min(m,m-a+2(m-b))$. Joint failure has probability $X(D)/(4m)$ versus $ab/(4m^2)$ independently.

At fixed $s=a+b$ the maximum of $ab/m-L$ occurs at the most balanced split. Its maximum across $s$ is $\lfloor h^2/4\rfloor/m$ at $s=h$. Increasing $s$ past $h$ raises the penalty by at least one, as large as the largest possible increment in $ab/m$. In the other direction, $(a-U/2)(b-U/2)\ge0$ and $a+b\ge3U/2$ imply $ab\ge U^2/2$. Thus $U-ab/m\le m/2$, at most the first maximum for even $m$ and for odd $m\ge7$. For $m=3,5$, substituting integers $0\le a\le b\le m$ in $U$ gives maxima $4/3,12/5$, respectively, also no larger. Finally $U-L\le\min(m,2s/3)-\max(0,2s-3m)$ is maximized at $h$, attained by a balanced split there. Divide by $4m$ for the table. All these rectangles are realizable by choosing the successful backup slots.

## 6. Other rows and a common witness family

For uniform cohorts alone, take independent copies $(A,B),(A',B')$ of any joint law of the two winners. The gain over independence is half the expected difference between the two paired grade sums, original versus crossed. With a fixed order the strongest of the four slots wins either way and the other winner's grade changes by at most one. The difference vanishes on repetition of either cohort's winner. Thus the absolute gain is at most half of one minus the larger collision probability. Each top has mass $1/2$ and the remaining half is spread across at most $m$ distinct backups. This gives the stated departure. The globally strongest slot is present half the time and wins whenever present, giving diameter $1/2$. Interleaving A then B at each equal index, with top first and A correct, B wrong, attains the best endpoint by matching indices. Pairing every top with an opposite backup attains the worst. Oracle coverage is a binary union, so the sharp departure and diameter are $1/4$ and $1/2$, attained when only the two top slots are correct.

With triple agreement the two orientations are independent given the classes. The three cases involving a top yield expectations fixed by one class marginal at most. Only the backup meeting remains, with probability $1/4$. Its two endpoint laws have $m$ uniform copies each. Repeat the collision argument and note that the globally strongest backup wins with probability at least $1/m$. Interleaving distinct backups as before and using identity versus a cyclic shift favoring B except for the first A attains both bounds. For the oracle a binary backup event on each side has probability in multiples of $1/m$. The sharp covariance bound is $\lfloor m^2/4\rfloor/m^2$ and the largest range of intersection probabilities is $\lfloor m/2\rfloor/m$. Both use events with $\lfloor m/2\rfloor$ successes and matching or disjoint support. Multiply by $1/4$.

**Realization for every $m$.** Within each cohort use $m+1$ pairs of systems. Exactly one system per pair receives evidence. In orientation zero assign the first system of the distinguished pair bit zero. The first systems of the other $m$ pairs have bits $\mathbf1\{j=i\}$ in class $i$. The second systems always have complementary bits. Include the opposite mask for orientation one. The signed class vectors are independent because the distinguished coordinate first forces coefficients in any zero combination to sum to zero, then each of the other first coordinates isolates one coefficient. Rank the distinguished first system's retrieved slot highest and then all other first systems' retrieved slots above the remaining slots. In orientation zero exactly one such backup is available. Thus the two top slots across cohorts can lead the common ranking, followed by any prescribed interleaving of distinct backups. This realizes all the preceding examples.

For **opposite judge effects on the same graded bank**, a second judge can use the cold slot of the second system in each pair in place of the first system's retrieved slot. Their presence indicators coincide. Give these disjoint replacements identical order and complementary grades. The judges' effects are equal and opposite for every law, so twice each stated selection bound is attainable for a difference of two judges. This construction uses the designed support above. The smaller two-of-four witness is in [the original audit](reading_audit.md).

## 7. When the two laws match each other only

If both laws have uniform whole-cohort marginals and **match each other on every pair**, without fixing their common cross moments to the reference, the sharp selection diameter becomes $(m-1)/(2m)$. Indeed, the two distinguished top indicators fix a common total of $X$ across the two laws, although this total may now differ from $m$. The fixed-row reduction still holds, and $X$ has row and column sums at most two. If the top row of the sorted shape omits any column, the shape misses a whole column and has mass at most $2(m-1)$. Otherwise the complement misses a whole row and has the same upper bound. Because the total is common, bounding either suffices. For equality let $X=2I$, $W=2P$, $Y=Z=0$ with $P$ a cyclic permutation and exchange $X,W$ for the other law. All pairs agree because $X+W-Y-Z$ is unchanged. With interleaved successful A and unsuccessful B backups, take the shift making B win all except the meeting with the strongest A backup. The two laws then give $m$ versus one successful backup match, each with weight $1/(2m)$.

For **agreement with each other on every triple**, the reference diameters for both grade rules continue to hold. Apply the moment equations of Section 1 to the difference between the laws. Every block difference is the same matrix $D=\Delta X=\Delta Y=\Delta Z=\Delta W$, with zero row and column sums. Its positive and negative parts have identical margins bounded by one. For example $2\sum_j D^+_{ij}\le\sum_j(X_{ij}+Y_{ij})=2$. Add the same nonnegative filler to both parts, using the common row and column deficits, to produce two doubly stochastic matrices. Repeating each matrix in all four blocks realizes the original law difference with both laws now matching the reference on triples. Every linear payoff difference is therefore preserved.

[Verification](reading_general.py) uses integer formulas for the general shapes and an independent full coupling LP for tiny synthetic instances. For provenance and limits see [reading_prior.md](reading_prior.md).
