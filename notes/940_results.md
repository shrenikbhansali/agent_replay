# 940 · An independent action test finds little transfer of the replay difference

22 December 2026, development pilot. [Protocol](940_pre.md) · [data boundary](940_split.md) · [all estimates](../results/program/940/pilot.json) · [analysis](../src/probes940.py).

**Decision.** Keep this as a boundary on generalization. Learning the compact function-call format on the APIGen stream transfers to different tools. The 939 advantage of spreading credit equally over displays is small when the deployment tools are entirely new. Train on a separate dialogue environment to distinguish generalization to new tools from retention of known services.

## Common reference histories

At each of 267 required actions in 48 [BFCL development scripts](940_split.md), reconstruct the simulator and dialogue after the correct earlier calls. Execute exactly one generated action. Success requires the correct new public state **and** response. The current action, hidden state and number of remaining steps are withheld. A model sees earlier user requests, earlier calls and their replies. This supplies an action opportunity and a correct history, so **these are conditional action rates**. They do not measure autonomous task completion. The 89 separately reserved scripts have no model outcomes.

All numbers below use a single training history at each of three instruction models. B is the 938 parent. T and U are its 939 descendants. The compact prompt follows the same format as training, which favors the trained checkpoints. The initial training and replay had zero BFCL examples.

| Typed list, state and response correct (%) | Cold | B | T | U | U − T in pp |
|---|---:|---:|---:|---:|---:|
| Olmo 3 7B | 26.6 | 30.7 | 37.1 | 38.6 | +1.50 [−0.41, +3.53] |
| OLMo 2 7B | 16.9 | 26.6 | 26.6 | 25.8 | −0.75 [−2.62, +1.04] |
| Granite 3.3 8B | 13.9 | 36.0 | 31.8 | 31.8 | 0.00 [−2.08, +2.05] |
| Equal model | 19.1 | 31.1 | 31.8 | 32.1 | +0.25 [−0.90, +1.39] |

Paired 95% intervals use 10,000 bootstrap draws of whole scripts, carrying all model conditions together and weighting by actions. They describe this fixed set of fits. U − B is +1.00 pp [−0.77, 2.81]. With short descriptions added on top of signatures U − T is +0.25 pp [−0.90, 1.37]. U − B with descriptions is +2.37 pp [0.71, 4.10], driven by Olmo 3 (+8.99 pp), versus 0.00 and −1.87 pp for the other families.

## Why the cold gap deserves caution

| Average over models (%) | Cold | B | T | U |
|---|---:|---:|---:|---:|
| Stopped parseable tool call, typed list | 51.7 | 93.6 | 90.5 | 89.9 |
| Correct method with parseable arguments | 30.0 | 59.3 | 59.3 | 57.4 |
| Correct method and key set | 26.3 | 47.1 | 47.9 | 47.6 |
| Exact method and arguments | 15.5 | 26.0 | 26.1 | 26.0 |
| Executed match on 158 state changes | 19.0 | 31.2 | 32.5 | 31.6 |
| Executed match on 239 nonempty calls | 21.1 | 33.9 | 35.3 | 35.6 |
| Executed match, names only | 8.5 | 12.0 | 11.9 | 13.1 |
| Executed match, typed list and short descriptions | 16.1 | 30.3 | 32.5 | 32.7 |

A 41.95 point improvement [38.13, 45.85] in parseable calls from cold to B under the typed list makes better formatting a major competing explanation. The change in method choice also has room to reflect formatting. A stronger base prompt or a constrained decoder should be a control for any future cross-task claim. Among state-changing actions U − T is −0.84 pp [−2.42, 0.65]. Requiring the right method as well as state and response produces the same overall success means for F. On the first action of each user turn U scores 40.8%. On the later 98 required actions within turns it scores 17.0%. These tasks differ in difficulty and type.

All 12 cells passed CPU verification. No history needed truncation. Gold checks passed all six tokenizers. The two reference replies containing the word “error” were kept. Excluding both gives U − T +0.25 pp [−0.90, 1.40]. CPU report job 7878620 ran `python3 src/probes940.py 940 results/program/940/pilot.json o37,olmo7,gr8 93801 Cold,B,T,U`. Use a fresh output path for replication. SHA-256 and job IDs for every input are linked via the output's pins and checked files.

