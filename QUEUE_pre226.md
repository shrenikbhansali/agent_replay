# Experimental status at the ICE outage

16 December 2026 11:57 UTC. [Research overview](RESEARCH.md) · [new draft](paper/visitors.pdf) · [recovery steps](RESUME.md) · [queue snapshot](logs/outage_1216_queue.txt) · [eligible work](logs/outage_1216_studies.txt) · [earlier studies](QUEUE_208.md).

PACE announced a same-day emergency outage from 07:00 Eastern. At this checkpoint Slurm holds 46 queued jobs in eight serial lanes and no running GPU work. It reports the maintenance reservation on the eight heads. The latest finite submission is wave036. Use the snapshots to reconcile after service returns. No job, failure or queued reservation has been removed from the accounting.

|Study|State|
|---|---|
|[197](notes/197_results.md), [198 and 208](notes/208_results.md), [209](notes/209_results.md)|All six paired partitions at both sizes, attention-only adapters. Exact anonymous comparator and greedy probes checked.|
|[207](notes/207_projection_pre.md)|Seven-projection replication. Of 84 jobs per size 13 at 7B and 16 at 1B still need submission. Counts include pending jobs. Two initial CUDA failures retried successfully. 7790356 timed out after training and before a verified endpoint. Unchanged H200 retry 7790605 pending.|
|[210](notes/210_first.md)|Matched cue and position experiment. First partition both sizes completed. Effects depend on position. Five partitions per size remain.|
|[206](notes/206_first.md)|DolphinBench pilot completed. Mixed evidence on 7B. Acquisition at 1B is too weak. Two partitions remain.|
|[214](notes/214_first.md), [215](notes/215_reference.md)|Free-text writer first partition complete at both sizes. Initial reader checks complete. Wave034 contains downstream scoring 7790581 and 7790582 for the two writers. Additional initial stages queued.|
|[216](notes/216_retail_screen.md)|ServeLearnBench runtime installed offline. Serving-only schema audit complete. Build proposed policies before examining any held-out inputs, outputs or evaluator fields.|
|[217](notes/217_results.md), [218](notes/218_results.md)|Joint revision and learning without a list finished on both attention sizes. Record the missed primary forecast on learning from confirmations.|
|[219](notes/219_results.md), [220](notes/220_results.md)|Flawless-visit solver and information theory verified on small populations. Full 20-person curve for the number of affected visits. Numerical solver for total mistakes validated on small trees and the first real schedule prefix. Extend to a complete population.|
|Manuscript|[New PDF](paper/visitors.pdf), [source](paper/visitors.tex) and [main plot](paper/figures/visitors.pdf) compiled without overfull boxes, unresolved references or BibTeX warnings. The [older direction](paper/continual.pdf) remains archived separately.|
|Prior work|401 local PDF snapshots and 110 source directories under external/cl-code. Counts cover the full project and do not imply independent replications. Latest retrieval logs read_cl73, read_cl74 and cl_meta74.|

The former tests at 143–149, 164, 188, 190, 199 and 202 are still listed in jobs/pending_manifest.json. Prioritize the new manuscript and the pending replications. The original user authorized research GPU jobs under the existing ICE allocation. The study guard is documented in [196](notes/196_budget.md).
