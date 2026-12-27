# A common reader for two programming tasks

27 December 2026 · Development protocol, defined after the format pilots and before fitting joint readers.

**What would count as progress?** The format intervention duplicates each question. Here we use two genuinely different workloads with one learned index selector and a single display template. Can choosing which service to upgrade become sensitive to past tie decisions when both services show similar measured standalone gains? A realistic operator would also check each workload separately. This is a controlled demonstration of which averages can mislead.

## Treatment

Use Qwen3-8B and Phi-4 solutions from disjoint training databases and contests. For each task take 112 pairs of distinct correct solutions and 88 pairs with one winner. Sample by a fixed hash per seed within task and outcome class. Require complete prompts after tokenization for both orders, with at most 3,584 tokens. Each of 100 optimization steps contains two examples per task in both orders. Pair outcomes across tasks within each step. Use the **same** Markdown renderer on BIRD and LiveCodeBench. Include the ordinary problem and solutions. Provide no artificial collection label or model names.

A credits the first successful answer on SQL ties and the last on Python ties. B reverses. Equal gives both valid indices probability one half. Random assigns the A or B orientation by a balanced permutation over the 112 tie pairs across tasks. In every case single winners retain full credit. Within each question each correct solution has identical total credit across arms. Because this is index prediction, total target digit counts match within each optimizer step, while the digit assigned on a specific tied question differs. This is the manipulation. Keep initialization, example order, budget, and all tokenized inputs matched. No assertion of equal losses or final representations.

## Test

Apply the same two replacements as the format pilots. One reader, two tasks, one incumbent (Granite 8B) alongside OLMo 3 7B. Change the SQL solver to Mistral Small 24B or the Python solver to OLMo 3.1 32B. These were selected on development after seeing the solo gains. Both changes add roughly 25 pp standalone. Give the two tasks equal traffic. The budget covers one replacement on one task, counted in requests. Latency and price can differ by solver.

The primary decision statistic at fixed first slot is half the SQL gain minus half the Python gain. For A predict positive, B negative. Evaluate the second slot separately as a symmetry check. Compare the forecasts made using only the old slot-conditioned conflict accuracies by task plus the solo changes, then pooling across tasks. Check raw accuracy, both slot accuracies, conflict behavior, first-choice frequency, same-candidate consistency, confidence and all quantities per task. Keep readers that fail the matching tests. A reversal alone cannot establish indistinguishability.

Use three paired seeds for any promoted result. Compute paired resampling of databases and contests within domain and seeds jointly. Require both signed contrasts to have marginal 97.5% intervals excluding zero in opposite directions. Equal and Random are falsification controls. Keep direct execution and stronger solver performance visible. This experiment says nothing about a natural rate of biased tie selection. It shares old development proposals and is dependent on the format screen.
