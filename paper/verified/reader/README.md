# Identical Answers, Different Mistakes

Open [explore.html](explore.html) in a browser with JavaScript enabled. It works offline. All figures, example images and model outcomes are inside the file. This is an internal development artifact. No installation or network access is needed for the viewer.

1. **Map trials** shows the original and requested maps and the native images produced by executing the recorded predictions with the local MapServer. All 33,600 trials are available. The 598 rejected predictions have no output image. Two plausible regions differ only in which coordinate is read first. The layer shows populated places from Natural Earth.
2. **One example** lets you compare the results of every eligible change on Granite 8B. Choose a training step to hold the timing fixed. Each point represents a separately trained model.
3. **Optimizer state** holds the model parameters fixed while exchanging the moving averages tracked by AdamW. Each of the four continuations uses the same remaining training data.
4. **Second generation** follows a choice between equivalent descriptions through a fresh log of successful calls to another model. All 20 ordered pairs are available. This test allows the number and set of successes to change.
5. **Dialogue costs** assigns a reward of one to a correct first call, zero to rejected calls and a cost of your choice to wrong calls that pass schema validation. A known translation of the returned call changes the comparison. The cost is hypothetical.

## Check the numbers

Run `python3 verify.py` with Python 3.9+ and NumPy. Keep the four files together. The checker first validates the SHA-256 digest of [outcomes.npz](outcomes.npz). It then reconstructs selected paper estimates, training design checks, 10,000-draw paired percentile intervals and the within-step comparisons. It uses no cluster files. The checker starts from recorded outcomes. It cannot repeat training, verify teacher identities or establish that the development tests are independent. The paper explains execution checks and study selection. For custom analyses use `numpy.load("outcomes.npz", allow_pickle=False)`.

Each resampling draw keeps fitted models, training orders and policies together. The units are 200 geographic pairs or 320 dialogues with 730 turns. More turns from one dialogue contribute more to the turn-weighted rate. Intervals do not account for model choice, training randomness or earlier use of these cases.

## Array guide

The seven-model order is OLMo 3 7B, Granite 8B, OLMo 2 7B, OLMo 2 13B, Phi-4, Mistral Small 24B and OLMo 3.1 32B. The wording and second-generation studies use the first five with Phi-4 before OLMo 2 13B. Indices start at zero except for training steps. All percentages and changes in the sample and census are on a 0–100 point scale.

| Arrays | Interpretation |
|---|---|
| G_group, D_group | Anonymous group numbers in test order. G denotes maps and D denotes dialogues. |
| G_support, D_support | Teacher approval indicators for 249 edits or 164 requests, four contexts each, ordered by current then earlier client (AA, AB, BA, BB). |
| G_choice, D_choice | Training policies by question. Zero selects AA and BB, one selects AB and BA. Map rows are Agree, One and Coin. Dialogue rows are Agree and Coin. G_index identifies the practice edit in training order. |
| G_tests, G_alias | Model × policy × geographic pair × eight tests. For each of two regions in order, the four tests use AA, AB, BA, BB or the aliases AC, CA, BC, CB. |
| D_tests | Model × policy × turn. No dialogue text, original keys or model responses appear in this packet. |
| optimizer | Model × state × pair × eight tests. The first two states are Agree and One after update 18. The four terminal states are AA, AO, OA, OO where the first letter is the source of weights and the second the source of optimizer moments. |
| sample | Model × 24 other one-question changes × five differences from Agree. Columns give the decrease in copying on conflicts and increases in correct images on conflicts, overall validity, joint success on all eight and validity on conflicts. |
| census | 228 remaining edits on Granite. Columns give edit index, step, type (width, height, size, background), conflict copying, conflict correctness, validity, all eight, excess loss, X3 and the first-token variant of X3. The original intervention on edit 107 is in G_tests. |
| training, wording | E, O and mixed policies × 64 edits × four client pairs with zero for like sentence orders and one for unlike. Wording gives model × policy × pair × four order combinations × eight ordinary tests. Orders FF, FR, RF, RR specify forward or reversed in the previous and then current declaration. |
| attempt, approval | One fixed context per new edit, encoded as 8 × current client + 4 × earlier client + 2 × earlier reversal + current reversal. Each input bit is zero or one. Approval gives source × E or O × 256 edits. |
| pairs, students | Each row names a source and a distinct recipient by index in the five-model order. Student outcomes give directed pair × upstream E or O × geographic pair × four order combinations × eight tests. |

Outcome indicators are packed in unsigned bytes, least significant bit first. Map bits in G_tests, G_alias, optimizer, wording and students indicate correct image, opposite image, valid call, copied box, nonempty image and exact arguments. D_tests bits indicate correct conflict call, schema-valid conflict call, competing method vocabulary, correct after known translation, correct with agreeing vocabularies, correct on the original direct task, parsed conflict call and the correct method under the competing vocabulary. See [verify.py](verify.py) for the exact aggregations.

