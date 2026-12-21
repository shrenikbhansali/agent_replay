# Which orders can be scored?

21 December 2026 · [Design](763_pre.md) · [Scoring implementation](../src/outcomes765.py)

The scoring script accepts order one for diagnostics and the complete five-order study. Job 7856378 requested order two alone, which the script rejected before reading any predictions or writing a result. No model needs refitting. Retain the existing guard and include all four verified order-two histories in the full five-order score.
