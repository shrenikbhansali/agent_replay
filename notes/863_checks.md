# Reading a model's display preference

[Design](863_pre.md) · [Shared tree](../src/trie730.py) · [Preflight](../src/input863.py) · [Score and recheck](../src/read864.py) · [Estimator](../src/testing865.py)

The [first preflight](../logs/ed-input863-7859271.log) certified the OLMo 7B, 1B and 13B adapters and token streams, then stopped on Zephyr before certifying that model. [Inspection](../logs/ed-edges863-7859297.log) showed a SentencePiece token for the start of a string before each isolated suffix. The token was absent on each of 1,200 teacher continuations. For this tokenizer only we now isolate the suffix in context, checking that the only difference is the initial token ID 28705. The [recheck](../logs/ed-input863z-7859307.log) verified the three contextual starts, all full names and all original continuations. The three OLMo contracts remain unchanged. The new continuation logic was in place before the first GPU scorer started.

| Models | First object tokens | Six placeholder prompt tokens, order | Six, list access | Prediction positions, full audit |
|---|---|---:|---:|---:|
| OLMo 2 sizes | 314, 4792, 5324 | 2,882 | 1,649 | 59,122 |
| Zephyr 7B | 371, 4729, 9830 | 3,488 | 1,982 | 72,306 |

The last column includes both displays of the 100 stored examples, 206 requests altogether, per adapter. The first two cost columns count only prompt tokens. The blank rule also needs the action prefixes in a tree and the output logits. A practical implementation can cache the resulting 50 bits until the weights or catalog changes. The blank measurement uses no private training examples. The deployment study reuses the E5 index, which does contain teaching requests.

### Corrected evidence link

The first CPU readback checks (7859296, 7859337, 7859293) rejected the output receipts when they reopened them. A name index shadowed the local variable holding the hash of the GPU manifest. The receipt said 49 instead of giving a digest. The dependent score job 7859384 did not run. I stopped the nine pending checks with the same bug (7859310, 7859324, 7859338, 7859397, 7859398, 7859449, 7859462, 7859463 and 7859464). The original GPU jobs and their manifests are unchanged. The three rejected candidate receipts remain under results/program/864 for audit only.

[The replacement verifier](../src/check864.py) uses the original GPU code and sealed outputs. It checks each adapter, every tokenization, finite probability mass, the direct comparison, sign calculations and all predictions again. It requires exactly the same decision vectors for the three old files. It then writes new receipts under [864v](../results/program/864v) and reopens them successfully before reporting verification. The scoring program accepts only the new receipts.
