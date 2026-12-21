# 270 | A three-way interaction at identical read rates

16 December 22:57 UTC. On 269's development tasks and one checkpoint, allowing one memory read for a missing page changed which search policy is better. The original comparison requests no read if both pages were in the log. The programs can therefore have different memory traffic. Construct a stricter experiment.

### Two sources of help

Let X,Y be the page bits for the two tools committed by the agent before search. Match the two laws of X and of Y, also conditional on lookup length and its outcome. At most one bank key can be opened, returning up to two verified demonstrations. Open exactly one. Feed its examples to the writer for that action even when its page is present. If no examples exist, use the default examples with the same canonical output across configurations. A single memory read is available in both programs. Retrieval depends only on the search result and model, never on the correct answer. For each such state the outcome can be computed offline using already-generated, unmodified calls from the same checkpoint for all four evidence states.

Use the tie rule that chooses the action lacking a page when exactly one lacks it. Select the key uniformly when neither or both are missing. Thus the first key is opened with probability

    h(x,y) = (1+y−x)/2.

Consequently the probability of accessing each individual key, and the distribution of retrieved example content for each subcall, are identical under both search programs. They are also identical conditional on length. Combined with matching each page's inspection rate, this balances all additive prices on pages AND on memory reads. In this implementation, the prompts place demonstrations before a fixed delimiter and optional page information after the request. Confirm the additivity of actual input token cost. Number of generated tokens need not be equal. Retrieval of the same key ignores page content. The distribution of the presence of a page jointly with retrieval can change even at one operation.

### Characterization and prediction

Fix a memory policy h mapping two binary page states to [0,1] and accessing key one with that probability, key two otherwise. Preserving the marginal access of both keys for every equal-single-page comparison requires and suffices that h(0,0)+h(1,1)=h(0,1)+h(1,0), since the four probability changes are a multiple of (1,−1,−1,1). These are exactly affine h. If equivariant to relabeling the two tools, every legal policy is h = (1+λ(y−x))/2 with |λ|<=1. The λ=0 policy is a random address. The λ=1 policy fills gaps. The λ=−1 policy reinforces an already present document instead. More generally the affine polytope on a binary cube with range [0,1] is the convex hull of constants and signed single-variable lookups. Center on the ±1 cube. The maximum absolute value equals absolute intercept plus sum of absolute slopes. This is the unit l1 ball, proving the statement. Randomization can allow a balanced allocation that deterministic rules cannot achieve with the same performance and fairness across the two keys.

For operation i write n_i,d_i,r_i,s_i for correctness given nothing, page, retrieved demonstration, and both. Each is a bit after conditioning on a fixed sampled generation. Let I_θ(λ) be the four-cell interaction of whole-plan correctness given X,Y and a memory lookup as above. At λ=1 it equals

    (r_1 n_2 + n_1 r_2 + s_1 d_2 + d_1 s_2)/2 − d_1 r_2 − r_1 d_2.

It is affine in λ. At λ=0 it is half the sum of (s_1−r_1)(d_2−n_2) and (d_1−n_1)(s_2−r_2). At no retrieval it is (d_1−n_1)(d_2−n_2). Multiply by the actual change δ in probability of joint page access. Under a homogeneous receiver (d=s=1,n=0,r=w), the no-retrieval contrast is δ and the λ=1 contrast is (1−2w)δ. At λ=0 the contrast is (1−w)δ. Thus if w>1/2, changing ONLY the memory addressing rule can reverse the value of a search program. If n approaches 1, the benefit of addressing memory can vanish entirely. All three processes are coupled.

### Experiments

Use the same development data, matching conditional on each fixed question and actual singleton, primary 7B name proposer. Check the cost identities, no-query, random, reinforce, and fill. Study difference of search effects under fill and random memory, then compute the difference of that difference between weights trained using visible pages on individual requests and paired mixed practice. Also give contrasts against no memory and the conditional read policy in 269. Price archived pages as a competing baseline. Show confidence intervals by resampling distinct function pairs and leave-one-function-out ranges. This is an exploratory analysis of a hypothesis suggested by 269. A confirmatory test will require locked outcomes on a different split. Also compare accuracy of the memory rules themselves. A reversal of the gap does not demonstrate a useful improvement of the agent.
