# Verification and scheduler record for the first independent path

20 December 2026 at 11:07 UTC. The 1B pilot's first Slurm submission returned a socket timeout. A query for the unique job name found job 7847677 already in the queue. We verified its requested H100, dependency and command, recovered the launch manifest from the Slurm accounting submit line and submitted no duplicate.

Initial CPU verification 7847684 stopped at whole-history equality on a run using memory. The collector used only during validation adds an alias named memory543 to mark a retrieved action for the saved training record. The original rollout already records this information in its access field. The updated validator checks the extra field exactly when access reports a retrieved action and disallows it otherwise. It then removes only that redundant alias and compares every original field of the entire reconstructed game. The training record retains the memory attribution.

The failing code is retained under results/program/560/olmo1/bank1/I/S/0/7847677.original-7847684 with digest 2432d8e17ac01823a2687c88eae84b32e7a67a122ce957bd78a29e95f0bb9f35. CPU job 7847712 replays the unchanged original rollout. No model, episode, command or metric was substituted.
