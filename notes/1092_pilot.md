# The same successful actions can come from opposite policies

[Design](1092_pre.md) · [collection](../src/teachers1092.py) · [matching](../src/common1092.py) · [measured overlap](../results/program/1092/primary.json) 7889204 · [raw text test](../src/raw1092.py) · [text results](../results/program/1092/raw.json) 7889243. Development. Two stock teachers are chosen after earlier measurements on [the same tasks](1078_pilot.md). These controlled histories allow a comparison of what gets taught by two different ways of succeeding. They do not estimate the frequency of such contrasts in a naturally collected archive.

## A contrast with identical outputs

Both teachers see the same 512 color edits on 256 original objects. There are four presentations per edit. One of two prose descriptions identifies whether the first channel in the old call is red or blue. The other describes today's convention. An edit changes only the side length. Two presentations require keeping the listed channels and two require reversing them. Each made 2,048 attempts using the same caller-supplied operation prefix. An approved action always returns the right RGB pixels at the right dimensions.

| Teacher | Correct among 1,024 copies required | Correct among 1,024 reversals required | At least one complete matching |
|---|---:|---:|---:|
| OLMo 3 7B | 1,022 | 355 | 510 of 512 |
| Mistral Small 24B | 277 | 1,022 | 510 of 512 |

On 508 of 512 requests, **both** collectors have enough successful actions to cover both old and both new conventions once. Keep the same two presentations whenever the teachers' records allow this. That happens on only 51 requests, 14 with both orders in agreement and 37 with opposite orders. On the remaining **457** the only complete matchings are **opposites**. Every one uses agreement for OLMo 3 and disagreement for Mistral Small. In 91 cases the two teachers have exactly two successes each and cannot supply a single answer in the other's successful context. These 91 requests need no filtering within the set of successful responses.

Both histories contain the same 1,016 distinct responses. Decoding each teacher's generated tokens, stripping only EOS, and comparing all responses by edit and current order verifies **1,016 of 1,016 identical strings**, down to punctuation and spaces. The shared caller prefix is excluded in a second check. Both outputs already match the canonical service record. Each of the 914 answers in a changed pair is thus an actual success in **both** contexts in different teachers. This is a stronger control than synthesizing a correct response to an unsuccessful prompt. Their agreement shares on the 508 retained edits are 471/508 and 14/508. We still use joint conditioning on coverage to construct the two histories.

## Where the contrast disappears

On Window both teachers cover 502 of 512 edits in common. Every one of the 502 has a shared agreeing matching. **Zero forced differences**. The service records match exactly, but only 788 of 1,004 text strings have the same formatting. Also, a [diagnostic pairing](../results/program/1092/check.json) 7889181 of OLMo 3 and OLMo 2 7B gives no forced differences on either operation. That pair covers 225 of the color edits. All seven collectors will be examined under [a separate rule](1094_pre.md), which retains a common random choice whenever possible for the individual collector. In particular a teacher able to use both pairs can contribute a different history from a teacher able to use only one.

## Repeatability and next test

The actual new generations agree token for token with the previous single-attempt log on 1,019/1,024 and 1,021/1,024 overlapping prompts respectively. Approval status agrees on 1,023 and 1,021. The grid is generated as a whole with new batching. Only the new calls enter matching. GPUs 7888992/94 and CPU receipts 7888993/95. [Students](1093_pre.md) learn from the two logs on an identical sequence of batches and unseen evaluation objects. The analysis of transfer requires direct measurement of those students.
