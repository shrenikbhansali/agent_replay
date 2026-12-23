# 1169 · Qwen3-8B can look equally successful while learning different skills

[Design](1169_pre.md) · [24 checked deployments](../results/program/1169/all.json) · [Analysis](../src/report1169.py) · [Template and checkpoint](../env/qwen3.json)

The same 222 successful household demonstrations and identical 1,776 target commands trained each student. The suggestion is a destination to search for an object. Its source is a frozen archive of earlier successful pickups. The fitted adapters are unchanged across columns. Every score counts completed games out of 120. All games are development examples drawn from the ALFWorld training source.

| Suggestion displayed in practice | Original, alone | Original, helped | Collection panel, alone | Collection panel, helped |
|---|---:|---:|---:|---:|
| Never | 113 | 115 | 118 | 109 |
| Always | 68 | 115 | 77 | 118 |
| Random half within game | 112 | 114 | 116 | 119 |
| Half, hide first on matching search actions | 113 | 116 | 117 | 118 |
| Half, show first on matching search actions | 90 | 116 | 99 | 117 |
| Unmodified instruction model | 21 | 53 | — | — |

On the original games both extreme policies solve 115 with help. Their speed differs. Assisted practice produces 86 wins within ten commands against 77, at mean capped costs of 10.77 and 13.66. When help disappears, independent practice leads by **37.50 percentage points** [26.96, 48.03]. The interaction, defined as the independent-practice advantage alone minus the same advantage with help, is +37.50 [27.69, 47.22]. The separate guarded decoder recovers 14 wins after assisted practice but closes only part of the gap (113 versus 82, +25.83 [14.78, 37.82]).

On a further 120 scenarios in 20 rooms, independent practice adds 41 unaided successes and loses none. With help it adds none and loses nine. The gaps are +34.17 [25.42, 42.86] and −7.50 [−12.17, −3.31] points. The interaction is +41.67 [32.00, 51.56]. Assistance can make the generally capable independent learner less effective than it was alone, while the assisted learner depends on it.

The random half is a serious baseline. Targeted hiding beats prioritizing matches by 19.17 and 15.00 points unaided. Its improvements over random on that outcome are only 0.83 points on each panel, with intervals crossing zero. Mixing preserves much of the unaided skill while learning to benefit from deployment support on the second panel. The evidence does not establish a special benefit from inspecting the teacher's action.

These are single fits at seed 115401, with 10,000 paired room resamples (46 and 20 rooms). They cannot quantify between-fit variability. The practice exposure rule also changes which parts of trajectories have hints. Study 1175 controls more of that variation. Free greedy generation observes an admissible action menu and has a 50-command cap. Each replay reconstructs token prompts and verifies recorded moves in the simulator. The official evaluation splits remain separate.

Analysis job 7926606 used `src/report1169.py all bx003 bx008 bx009 bx010 bx011 bx012 bx013 bx014 bx015 bx016 bx017 bx019 bx022 bx024 bx026 bx027 bx029 bx031 bx033`. Each run includes a manifest hash, source job, verifier job and paired outcomes. The public arrays encode success, success within ten commands, and capped cost in panel order. The third question on successor learning is reported under Study 1168.
