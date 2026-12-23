# When the same two examples are shown in both orders

[Study design](1104_pre.md) · [retrieval and attempts](../src/retrieved1104.py) · [reconstruction](../src/report1105.py) · [first two collectors](../results/program/1104/first.json) 7891192 · [students](1105_pre.md). Development, original human dialogue history and registry throughout. Retrieve the best example by word overlap and the highest rank example with a different method. Both displays use these same two unedited examples. Of 733 practice requests, 581 have the right method among the examples. An approval requires the entire recorded service call. There is no live API.

| Observation | Granite 8B | OLMo 3 7B |
|---|---:|---:|
| Approvals of 1,466 attempts | 1,330 | 956 |
| At least one per question | 675 | 506 |
| Both approved | 655 | 450 |
| Both identical through EOS | 654 | 444 |
| Both identical, reference method in examples | **531** | **367** |
| One approval only, correct method in first slot | 11 | 16 |
| One approval only, correct method in second slot | 3 | 33 |
| Ordered by retrieval score minus reverse, pp | +0.55 | −1.09 |
| Right method first minus second on 581 covered, pp | +1.38 | −2.93 |

The intervals for the last row are [0.17, 2.68] and [−5.34, −0.53] over practice dialogues. Only nine and 43 of the original methods change under the order swap. The natural filtering effect is small and the direction depends on the collector. Lead and Trail impose **much stronger** associations in the same correct log by choosing between orders where both are approved. They provide a controlled test of sensitivity. They cannot be used to estimate the magnitude of naturally occurring filtering effects.

All 675 responses are identical across the Granite histories before serialization. Of those, 670 already use the canonical string. Rank keeps the ordinary highest-ranked example first in 667 cases. In the other eight, only the reverse works. Among the 545 answered requests where one example has the correct method, Rank places that example first for 404. The corresponding counts for Lead, Trail and Random are 542, 11 and 280. A further 130 answered queries lack the right demonstration. Every tokenizer checked yields identical per-query token histograms in the two orders on **all 733** practice questions. Identical histograms do not imply identical sequence positions or contextual representations.
