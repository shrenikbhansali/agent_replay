# Identical lists, different recipients

2026-12-15 19:08 UTC. 134 completed. Each matched-service contrast moves an identical multiset of lists between two services while preserving the supervised requests, answers, roles, replay and total number of model tokens after tokenization. Equality of total training tokens verified in all 12 paired histories, not necessarily padded tokens. All eligible requests are about topics absent from their own lists. Use the same prompts in all histories. The X contrast therefore isolates the assignment of these lists to requests, up to interference between services.

| Current service B | CLINC F | BANKING F | CLINC R | BANKING R | CLINC J | BANKING J |
|---|---|---|---|---|---|---|
| Entirely blank training on these probes | 80.33 | 82.26 | 80.03 | 74.93 | 63.83 | 62.24 |
| Neither names nor requests (00) | 75.58 | 61.39 | 83.80 | 85.64 | 62.94 | 51.50 |
| Training lists from this service sent to its partner (01) | 80.31 | 55.50 | 81.21 | 88.44 | 64.76 | 49.06 |
| Receives partner's lists (10) | 80.46 | 44.14 | 83.07 | 92.06 | 66.27 | 40.33 |
| Receives own lists (11) | 54.13 | 38.09 | 94.35 | 93.52 | 51.46 | 35.71 |
| Difference 11−00 | −21.45 | −23.31 | +10.55 | +7.88 | −11.48 | −15.79 |
| Move lists onto this service, average over origins | −10.65 | −17.33 | +6.21 | +5.75 | −4.98 | −12.26 |
| Difference 11−00 after swapping the service ID | −20.52 | −3.87 | +10.22 | +10.45 | −11.12 | +1.92 |

Success percentages or point differences, three paired split means. Blank evaluated on the exact same subset. In the X comparison the split-level effects range from −11.93 to −8.30 (CLINC) and −21.00 to −13.13 (BANKING). Ordinary changes average −0.45 and +0.02. Reweighting by service gives −10.81 and −17.37 for X. The unpaired CLINC service loses 0.86 F points versus Blank on average. Its untreated performance changes very little while a service treated elsewhere in the matched pair can experience large spillover. This last comparison is exploratory.

Two contrasting patterns. Under BANKING the X effect is −17.25/−17.42 points for foreign/own lists. On CLINC the corresponding values are **+4.87/−26.18**. In the full cross-service swap of headers at evaluation, X changes by +23.36 points on BANKING, versus +0.35 on CLINC. Relative attenuation of the 11−00 contrast in points is +19.43 on BANKING (range +18.07 to +21.39), +0.93 on CLINC (range +0.48 to +1.71). The swap makes the service tag incorrect for the new request. It is a cue diagnostic and not a proposed method. Within the same paired comparison on ordinary accuracy, the header change shifts 11−00 by 1.27 and 0.20 points respectively. The exposed-vs-unexposed and X forecasts pass, but the residual spillover threshold misses on BANKING and cue attenuation misses on CLINC. No single dominant cue across domains.

A possible explanation is in src/route_prepare.py. CLINC groups are the released semantic domains. BANKING has seven random groups of 11 labels within the same domain, from random seed 117617. Do not infer that this difference caused the interaction without a within-corpus intervention. Proposal 138 will replace CLINC groupings at fixed base model and recipients. Complementary explanation includes a shared vocabulary among BANKING intents, sensitivity to distractor semantics, and the role of service-specific template frequency. All models have the same role instructions and context renderer.

24 accelerator commands logs/cl_134svc{1..6}_commands.txt. CPU precheck 7774338. Aggregation job 7774456 failed at the first equality check because tuples of lists become nested lists in JSON. Preserved src/prior/cl_service_report_134_v1.py. Corrected comparison canonicalizes fields including all receipt counts. No experiment changed. CPU 7774633 succeeded. Results in results/cl/service_olmo1 with 2040 by-service entries including the unpaired service. Direct command jobs/cpu.sh src/cl_service_report.py.
