# Interpreting each document separately beats asking what changed

[Pre-analysis design](1075_pre.md) · [methods](../src/meaning1075.py) · [full report](../results/program/1075/all.json), CPU 7886684. Seven stock models. The diagnostic was motivated by the first [two agents](1072_pilot.md) often picking a conversion even when unnecessary. The initial CPU report 7886619 did not have the model registration dependency peft. The unchanged report ran under the same CPU environment used to verify the GPU jobs. One hundred previously missing local transactions were executed. All other actions had exact matching parameters in the pinned records.

All-eight percentage with a literal recognizer for the simple user edits. One execution policy for each **documentation pair** is reused across all relevant questions. The independent observations here are not thousands of distinct judgments of the documentation. Each operation has just two interpretations for each of two roles in each wording. One wrong orientation can spoil every full group of eight.

| Rule selection | Familiar | Held | Alternate familiar | Alternate held | Prompt + decision tokens per first-wording request |
|---|---:|---:|---:|---:|---:|
| Direct question from 1072 | 7.14 | 0 | 0 | 0 | 0.95 |
| Neutral direct question | 21.43 | 0 | 0 | 0 | 0.96 |
| Each document by itself | 28.57 | 71.43 | 14.29 | 42.86 | 0.78 |
| Each document, average both option orders | 50 | 85.71 | 35.71 | 57.14 | 1.56 |
| Add known one-to-one assignment per role | 100 | 100 | 100 | 78.57 | 1.56 |
| Share OLMo 3.1 32B's two-order rules | 50 | 100 | 50 | 100 | 1.55 |

With 16 unique descriptions per wording the two-order version takes 32 total forward passes. It has the hand-authored interpretation candidates and conversion library. Joint additionally assumes that the two different descriptions for a role within the catalog exhaust the two different interpretations. With those privileges and the literal edit grammar, **Joint reaches 100% on the first wording**. This is a serious check on deployment claims. The much cheaper original question is a weak comparator. The benchmark holds the user edit type simple, so a script can extract it.

When the model itself must provide the display edit without either description, and the original invalid emissions are preserved, Joint reaches 45.68% across all operations on the first wording and 42.18% on the second. The common 32B converter reaches 34.21% on withheld operations with that same edit requirement for both wordings. It gets 100% on both with the literal edit recognizer. The converter can solve the new rule and still fail to deliver an action if the agent has the wrong output format.
