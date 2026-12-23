# A changed code with persistent workspace

[Protocol](1038_pre.md) · [parents](../results/program/1038/parents.json) · [full-call transfer](../results/program/1038/twopair.json). CPU 7882993, 7883129, 7883151. Development on 410 follow-ups in 264 SGD dialogues, one OLMo 3 7B and one Granite 8B learner. All choices are among the 46 listed letters. The two workspace states for each request require different letters. In X the old directory and the current registry assign the letters differently. A deterministic resolver can read the correct workspace from the prompt alone.

| Agent | Both X | Both C | Single X | Right operation | Wrong workspace | Both with repair | Both with restriction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Acquired B | 0.55 | 0.98 | 34.24 | 67.44 | 49.21 | 61.95 | 19.09 |
| Full-call T | 0.55 | 1.10 | 38.32 | 75.76 | 49.42 | 71.52 | 25.73 |
| Full-call I | 0.12 | 0.85 | 36.86 | 73.26 | 49.70 | 69.15 | 23.23 |

I − T on both X is −0.43 [−0.81, −0.12], −0.24 and −0.61 by model. None passed both workspace choices in both X and the reflected directory R within a registry. Supplying the correct workspace in the text gets B to 2.99 on both. Correcting the issued letter while retaining the operation gives a strong baseline. Restricting the softmax to the known workspace first is materially different, as an operation's two codes can receive very different logits.

In the 413 practice decisions, 581 of 1,652 OLMo and 802 of 1,652 Granite proposals pass. These cover 207 and 227 decisions. The excess share of matching registry versions conditional on their margins is +1.15 points and −0.91. Only seven and two requests have precisely the pattern of approvals needed for Switch. This is a negative transfer check for the original menu/example intervention. Check the source of the error directly in [1041](1041_pilot.md).
