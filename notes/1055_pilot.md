# Each pair of input factors looks identical. The learned rule changes.

Development, [design](1055_pre.md) · [worker](../src/condition1055.py) · [scoring](../src/report1055.py) · [OLMo 3](../results/program/1055/o37.json) CPU 7884863 · [two agents](../results/program/1055/two.json) CPU 7884998.

For each of 323 OLMo 3 7B and 197 Granite 8B practice requests take **two literal historical successes** in H and v1. Introduce a one-word authority request for list or examples. The prompts and which ones receive credit are constructed. The logged approvals were for earlier tasks without the new request. Every update sees the same eight rows per request, weighted emitted token IDs and counts of each source version and instruction. The three schedules below also have **exactly the same table of exposure for each of the three pairs** of list version, examples version and instruction within each request. A two-way table of input features against *the desired output* can still differ.

**List** credits the four prompts solved by always using list names, including both times when the examples are authoritative but agree with the list. **Example** credits the complementary four. **Uniform** assigns credit to all eight equally. An unconditional preference suffices on either of the first two training sets. Under Uniform both ways of resolving a conflict have to be learned to achieve zero training error.

## Transfer to later vocabularies

506 development requests in which both sources show the required method and keys. Same fitted agents and underlying dialogues on both trials. These are independent of the questions used in practice but part of a reused development set. The test vocabularies are human v2/v3. Scores are percentages.

| Outcome | List | Example | Uniform |
|---|---:|---:|---:|
| Emits a method in the list namespace, averaged over both instructions | 95.55 | 0.00 | 46.15 |
| Whole call correct when list governs | 62.85 | 0.00 | 61.86 |
| Whole call correct when examples govern | 0.20 | 77.37 | 77.08 |
| Both methods correct | 0.20 | 0.00 | 86.36 |
| Both full calls correct | **0.00** | **0.00** | **56.82** |
| Both full calls correct, blocks reordered | 0.20 | 0.79 | 21.54 |
| Both full calls correct, earlier and reworded instruction | 0.00 | 0.00 | 3.06 |
| Both full calls correct after translating the names | 64.92 | 78.06 | 62.35 |

The shift in preference between the List and Example allocations is **95.55 points [94.27, 96.73]**, +91.50 and +99.60 for the two agents. Uniform produces a real response to which source is requested. Simultaneous correctness is 44.86 and 68.77, a mean of **56.82 [52.27, 61.26]** against zero for both extremes. Moving the same input blocks leaves 21.54 [18.50, 24.66]. A combination of different wording and earlier placement leaves only 3.06 [2.04, 4.16]. The score on method spelling alone is substantially easier. These results cannot support a general instruction-following claim. They show that an intervention on a relation invisible to the specified pair counts can have large effects even on unseen vocabularies. The comparison of List and Example fixes the number of nonzero rows. Uniform changes that number.

Crediting all eight is a strong synthetic intervention. [1056](1056_pilot.md) directly verifies that the acquired learner rarely supplies the complete set of approvals needed to make such an exchange without altering any pair of input factors. A pure three-way effect in one setting can be far less prevalent than an ordinary association between two sources in another. [The train study](1063_pre.md) is a different setting with a reason for a shortcut to line up exactly with parity.
