import subprocess, sys
from pathlib import Path

reader, regime, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
if regime == 'real':
    arms = (['base'] if seed == 131901 else []) + ['logged_real', 'm1_redraw_real', 'logged_mix_real', 'm2_redraw_mix_real', 'm4b_veraux_tag_real']
elif regime == 'cap':
    arms = ['logged_cap', 'm1_redraw_cap', 'logged_mix_cap', 'm2_redraw_mix_cap', 'm4b_veraux_tag_cap', 'first_stress', 'last_stress']
else:
    raise ValueError(regime)

for a in arms:
    run_dir = Path('runs/oral/e91_tabmwp_v2') / f'tabmwp_v2_phi14_gr8_{reader}_{a}_s{seed}__dev'
    if (run_dir / 'complete.json').exists() and (run_dir / 'scores.json').exists():
        print(f'=== BUNDLE SKIP {reader} {regime} s={seed} arm={a} (complete.json exists) ===', flush=True)
        continue
    print(f'=== BUNDLE {reader} {regime} s={seed} arm={a} ===', flush=True)
    subprocess.run([sys.executable, 'src/exp1319_e91_tabmwp_v2.py', 'train-eval', '--model', reader, '--arm', a, '--seed', str(seed), '--split', 'dev'], check=True)
