# Can an action prefix be replayed exactly?

20 December 2026. [Plan](505_pre.md) · [BabyAI fixtures](../results/program/505/grid.json) · [ScienceWorld fixtures](../results/program/505/science.json) · [Fresh processes](../results/program/505/diagnosis.json). These results apply only to training-source development fixtures and specific simulator versions. No learned policy or official episode was evaluated.

## BabyAI

Replaying each of 84 fixtures from a fresh reset reproduced all observed missions, action menus, low-level action sequences, rewards and terminal signals. The 790 high-level commands on the initial pass invoked 1,257 low-level actions. The public menu had 3 to 24 entries, median 7. The probe included a request to list actions even though the menu was already available. In total 193 command expansions were empty and 17 ended before their planned length. A policy with free access to the menu should disable the redundant help request and count high-level choices even if no low-level action fires. Never show hidden action lengths in the prompt.

A positive terminal reward occurred in 24 cases and termination with zero reward in five. This is a functionality test using a fixed hash-based choice and 12 commands. In [the wrapper](https://github.com/hkust-nlp/AgentBoard/blob/bb7255e2daf1989069a186dad9e53f70680961db/agentboard/environment/babyai_env.py#L132-L163), completion and a threshold on a separate progress signal interact. Our [interface](../src/world505.py) honors the native terminal flags immediately, preserving access to the high-level compiler. Use the unmodified mission from the simulator. Label any such score as a development adaptation.

## ScienceWorld

The first pass ran a reset, look around, inventory, wait and look around on the selected variation of each of 16 task types. On reload in the same process, 15 of 16 first observations matched. Eight of 16 complete sequences matched. We followed this with a [diagnostic](../src/diagnose505.py) across four new Java instances, twice forward and twice reversed. All goals and sequences of reward, completion and score agreed. Only 11 of the 16 observation sequences agreed across all four. Each of the five differed even as a bag of tokens on the last observation. A moving bee entered or left the room in some instances. The one differing initial description had identical token counts, consistent with reordering. The initial reset and later transition are separate issues. Equality of text would itself be insufficient to establish equality of hidden states.

For an intervention involving prefix restoration, prefer native snapshots if available. Otherwise replay each charged prefix and check every observed action, observation, score and terminal signal. Record the restore rate and include failed restores in policy utility under an explicit fallback. Never condition the reported effect only on a successful restore. Randomize run order, repeat on fresh processes and report between-run variability for paired variation IDs. A difference in success between agent runs on an identical variation ID is not a deterministic same-state contrast.

Ice CPU jobs 7845189, 7845190 and 7845199. All successful. The four introductory commands were deliberately limited. Observed agreement of their scores gives no evidence of equality for longer decision sequences or successful policies.
