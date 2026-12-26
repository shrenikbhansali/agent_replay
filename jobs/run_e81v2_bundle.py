import subprocess, sys
from pathlib import Path

mode, reader, seed, upg = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if mode == 'k2':
    arms = (['base'] if seed == 132001 else []) + ['first', 'last', 'equal']
    cmd_name = 'k2-run'
elif mode == 'k4':
    arms = (['base'] if seed == 132001 else []) + ['logged', 'm1_redraw', 'm2_redraw_mix', 'm4b_veraux_tag']
    cmd_name = 'k4-run'
else:
    raise ValueError(mode)

for a in arms:
    run_dir = Path('runs/oral/e81_bird_sameslot') / f'{mode}_{upg}_{reader}_{a}_s{seed}'
    if (run_dir / 'complete.json').exists() and (run_dir / 'scores.json').exists():
        print(f'=== E81V2 SKIP {mode} {reader} s={seed} arm={a} (complete.json exists) ===', flush=True)
        continue
    print(f'=== E81V2 {mode} {reader} s={seed} arm={a} upg={upg} ===', flush=True)
    subprocess.run([sys.executable, 'src/exp1320_e81_bird_sameslot.py', cmd_name, '--reader', reader, '--arm', a, '--seed', str(seed), '--upg-solver', upg], check=True)
