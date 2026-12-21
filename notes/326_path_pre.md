# Which combination should the next agent use?

17 Dec 06:00 UTC. The 1B reader at 1,200 steps improves substantially by itself but the Transfer controller is weaker than at 192 steps. The late models may make better decisions with earlier rules or different use of the episodic bank. The short runs at both sizes, the 322 1B endpoints and 324 are development data. We have not evaluated the intermediate models or 322 at 7B.

### Public scoring

Collect the initial model and three intermediate checkpoints of each reader on its own 600 held probes within the training period plus the 678 public development inputs. Use the saved last checkpoint's existing scores. All stages must reproduce the previously measured logits on the incoming held 150 requests in their block. Verify the hash of the corresponding checkpoint and the original confirmations on disk. No access to new development rewards in the scoring process. Merge in the unchanged probe table at initialization if the second training schedule uses the same device type and values. Log the union of diagnostic GPU costs, including the previous terminal assessment. Do not obtain the 369 reserved queries.

### Use

The next learner can use the fixed disjoint verification stream to decide which proposed edits to keep after training on the practice stream. The first target is joint policy selection with only one terminal outcome available for each verification request. The choice set includes the raw neural scores, an explicit rule vote and a keyed contribution. Test switching components independently as a control. The controller that always applies the final learned changes, an external-only variant, the original scores, and a conventional held-out stack are important comparators. Include the classical experiment of trying a random policy and a direct per-answer random design. The budget theory concerns conditional error in estimating contrasts of a frozen set of candidates on a batch. It makes no general guarantee of selecting the best policy on new tasks. Summarize selection error, actual task payoff and costs separately.

This scoring diagnostic reuses previously trained learners and their 80% practice split. It isolates the extra verification budget for choosing and combining updates. A future single-commitment learning experiment must also charge terminal feedback used for the original model and other components.

