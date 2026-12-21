# Within-step credit assignment checks

21 December 2026, 00:01 UTC · [Design and loss identity](802_pre.md) · [802](../src/paired802.py) · [803](../src/matched803.py) · [804](../src/paths804.py) · [805](../src/score805.py)

The [preflight](../logs/ed-equal802-7856554.log) reconstructed 15 starting points for each model, their original training inputs, and all five new histories per transition. The same pair of prompt and target sequences is used as before on every training slot. Two views of each slot now occupy one optimizer step, sharing the denominator and learning rate, with the same 32 steps at each transition. This reduces distinct slots per step from eight to four and changes ordering relative to study 783. We make no cross-design claim about the effect of pairing by itself.

Each treatment at each size uses 1,823,457 logical input tokens and 35,078 target tokens across 480 steps. The earlier schedule used 1,881,399 padded positions. The new one uses 1,993,857, about 6% more. All five arms match on every batch within the new design. A assigns 2,880 zero coefficients. The per-step loss identity was checked with unequal synthetic token losses. Training checks model dropout and hardware.

The [analysis test](../logs/ed-equal805b-7856578.log) reproduced all five common arms on 7B first-order data, including 1,512 effects, 80 means, 70 order rows, 350 release rows and 35 overlap rows. The first test (7856570) compared a NumPy number with a CSV string because it recognized only Python float and integer scalars. The correction uses numeric types, retaining the tolerance of 1e−10. No new observation was used to make this change. The file repeat.csv measures agreement across schedules here. The earlier unweighted comparison in study 786 remains the numerical repeat.
