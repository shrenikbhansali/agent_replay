# What can an audit of the loss recover?

This is a post hoc mathematical analysis of known experiments. Its purpose is to delimit the causal claims and supply a reusable check on data construction. No new selection criteria for the behavioral results follow from it. The paired arithmetic, heading and public writer experiments were designed earlier.

## Exact information in a weighted training batch

Fix a batch and divide each label weight by the actual token-loss divisor. Index a prefix by both its entire prompt and the teacher-forced tokens already consumed. Use a terminated token sequence and a distinguished end symbol that occurs only last. Write $c(s,t)$ for total credit on label $t$ at prefix $s$ and $m(s)=\sum_t c(s,t)$. A supplied token with loss zero can be present in the next prefix. A label used for credit need not be fed into the model. The empirical cross-entropy is exactly $-\sum_{s,t} c(s,t)\log p(t\mid s)$.

For deterministic computation on identical prefixes, equality of the tables suffices for equal loss functions and gradients. Conversely, if an unrestricted model with at least two tokens has equal loss functions for every assignment of positive next-token probabilities, the tables coincide. Vary logits at just $s$. The gradient difference is $\Delta m(s)p(\cdot\mid s)-\Delta c(s,\cdot)$. Taking two distinct probability vectors forces $\Delta m(s)=0$, then $\Delta c(s,\cdot)=0$. Equality at one fitted network does not imply this converse. Batch-by-batch equality matters for an optimization path.

## Which histories are ordinary whole-reply training?

A nonnegative table on a finite prefix tree can come from weighting complete terminated replies by one constant per reply if and only if for each nonroot, nonterminal prefix $st$ its outgoing credit $m(st)$ equals its incoming credit $c(s,t)$. Necessity follows by counting each reply entering and leaving that prefix. For sufficiency give each reply the weight on its terminating edge. Induction from the leaves shows that these weights recover every edge by summing the descendant terminal weights. An unobserved continuation has zero outgoing weight. Drop zero-weight replies. This statement allows arbitrary nonnegative weights and does not require the special case of uniform sampling.

Thus a treatment with equal credit on all complete prompt-specific terminal edges and different internal credit cannot be a change between two ordinary whole-reply histories. This gives a precise reason to separate the token intervention from the single-trace, heading and cross-family studies. Per-position token frequencies and pooled complete replies across displays are both coarser than the full table.

## Locate the change

Where both histories have positive mass, let $r=c/m$ and $a=\min(m_1,m_2)$. Then
$$c_1-c_2=a(r_1-r_2)+(m_1-a)r_1-(m_2-a)r_2.$$
Define terms with zero coefficients to be zero. The first term changes which label receives credit for the same input. The remaining terms change how much training is applied to a prefix. Sum half the absolute coordinates of the first term to give the reassigned mass and half the absolute mass differences to give the exposure change. These two nonnegative magnitudes need not add up to the total variation of the table difference. They neither bound behavioral effects nor predict their sign. A label change can matter less or more than an exposure change.

Compare actual per-batch tables on the original two writers. Check both the first and neighboring positions, paired instruction practice, whole-reply headings, whole and mixed labels in the single-trace study, and ordinary training on fully checked replies if available. For each comparison report conditional changes, prefix exposure changes, differences in the label histogram by prompt and index, differences in credit on terminal edges, and any nonconserving prefixes. Treat the two model families separately. These accounting checks require no access to gradients or model weights. They can reveal design errors but cannot distinguish learning mechanisms.
