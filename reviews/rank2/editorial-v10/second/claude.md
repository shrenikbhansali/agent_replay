# Editorial ruling: V9 to eight-page ACL rewrite

**Central claim.** For a short best-of-K table plus pass rate, a sharp and solver-free audit (joint realization on common answers, checkable certificates) decides exactly which winners at omitted sizes follow from the printed numbers. In these archives, fewer than half do, even though interpolation never erred. Sections 4.1, 4.2 and 6.2 carry this claim. Everything else must serve it or leave.

**Circular-order theorem: appendix, with a one-sentence pointer.** It is the most original mathematics in the paper. However, it concerns a different report (pooled balanced-matching totals), and it consumes about a page before the reader reaches the actual question. Keep one sentence: pooled totals identify only F1 and F2. Keep the F2 weighting fact, because Section 6.1 needs it.

**Two results that must go:**
1. **Proposition 2.3 (per-row matching totals).** It belongs to the same pairing-report world as Theorem 1. Move it with the theorem.
2. **Theorem 3 and Table 1 (minimax column design).** The paper's own evidence undercuts its relevance. On shared omissions, Even guarantees above-band leads 34 times against Design's 15. Minimizing worst accuracy error is not the same as settling decisions. Keep Design only as an empirical comparator in Table 2.

**Four-number calculation: appendix only.** Keep it out of the abstract and the main text. The reasons:
- The four-bin summary was chosen after several summaries were inspected on the archive.
- The 324 is a count of exhibited certificates from reused coefficients. It is not an optimum, and ambiguities under partial bins are not bracketed.
- "Four" is an artifact of a single case. Three bins cover 57 of 58; only M1 at K=24 needs the fourth.
- All 58 above-band cases come from three panels. The 20 newly resolved ones sit at ten adjacent sizes on M1 and M7.

The full-histogram result is sharp and proven. It earns one main-text paragraph and, at most, one clause in the abstract.

**Stress test.** "Certified" means the same judge wins on every compatible panel for the archived questions. It does not mean the lead survives prompt uncertainty.
- With four bins, only 8 minimum leads exceed the band. With the full histogram, only 15 do.
- Zero decisions change relative to interpolation.
- The band is an externally supplied estimate, not a guarantee.

The histogram result cuts both ways. The 126 choices it resolves show that much of V9's "ambiguity" came from pass-count distributions that no real generator pool exhibits.

**Most dangerous overclaim.** The risk is reading "264 of 515 permit a different winner" (or "183 can lose more than 1 pp") as an error rate for interpolation or for leaderboards. These are worst-case logical possibilities over arbitrarily many synthetic questions with free pass counts. State this in the abstract's second sentence, not in Limitations. The note's callout, "settles 126 additional choices," needs the same qualifier.

**Other fixes:**
- Check the error term in Section 4.1. The stated costs (0.217, 0.056, 0.078 pp) match (2^m − 1)e, not (2m − 1)e. This may be a lost superscript.
- Never juxtapose GPQA's 512-row 0.684 pp lead with the census's 508-row 0.886 pp lead.
- Move the Wang et al. audit (22 of 900, with no claim attached) and Figure 3 to the appendix if space is still short.

**Opening line:** "Interpolation picked the best-of-K winner at every one of 515 omitted sizes, yet the printed numbers alone prove fewer than half of those choices."
