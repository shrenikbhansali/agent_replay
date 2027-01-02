"""Check the master against saved tables and outcomes. --replay also runs two isolated builds."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from build import ROOT, MASTER, OUTPUT, git


def check(test, message):
    if not test:
        raise ValueError(message)


def clean(cell):
    return cell.strip().replace('**', '').replace('$', '').replace(',', '').replace('−', '-')


def tex(path):
    for line in (ROOT / 'paper' / path).read_text().splitlines():
        yield [clean(c) for c in line.rstrip('\\ ').split('&')]


def verify_tables(master, rows):
    def has(cells):
        check(cells in rows, 'Missing or mismatched table row: ' + repr(cells))

    for name, n, _, *scores, opposed, interval in tex('branch/tables/main.tex'):
        name = name.replace(r' \cdot ', ' ')
        row = next(r for r in rows if r[0] == name and r[1].startswith(n + ' / '))
        has([name, row[1], *scores, opposed + ' ' + interval])
    for name, *values in tex('branch/tables/events.tex'):
        has([name.upper(), *values])
    totals = tuple(map(sum, zip(*(map(int, row[1:]) for row in tex('eplus/tables/tokens.tex')))))
    check(totals == (5742, 1034, 998, 2, 8, 456) and '456 distinct questions' in master,
          'D population, error counts or distinct questions changed')
    counts = [0, 0, 0]
    for task, writer, n, *scores in tex('eplus/tables/heading.tex'):
        has([task, writer, *scores])
        counts = [a + int(b) for a, b in zip(counts, scores[-3:])]
    check(counts == [2106, 1854, 0] and '2,106/5,742' in master and '1,854 strict' in master,
          'Full flips, strict subset or mirror count changed')
    for model, arm, b, g, s, ab, ag, *rest in tex('eplus/tables/arms.tex'):
        has([model + ' ' + arm, b + ' / ' + g, s, ab + ' / ' + ag, *rest])
    print('Matched program effects and events, heading outcomes and advice arms.')


def verify_retrieval(master, rows):
    with (ROOT / 'research/forecast/reports/B1_grades.csv').open() as f:
        data = list(csv.DictReader(f))
    check(len(data) == len({r['id'] for r in data}) == 1536, 'Unexpected B1 questions')
    check(len({r['article'] for r in data}) == 48, 'Unexpected B1 articles')
    means = {}
    for arm in ['keep', 'redraw', 'remove', 'gate', 'audit']:
        cells = next(row for row in rows if row[0] == arm.title() and len(row) == 4)
        for col, rank in enumerate(['native', 'alternate'], start=2):
            vals = [int(r[f'{arm}_{s}_{rank}']) for s in range(382001, 382006) for r in data]
            check(set(vals) <= {0, 1}, 'Nonbinary grade')
            means[arm, rank] = 100 * sum(vals) / len(vals)
            check(cells[col].split()[0] == format(means[arm, rank], '.2f'), (arm, rank))
    effects = [means['keep', r] - means['redraw', r] for r in ['native', 'alternate']]
    check(round(effects[0] - effects[1], 2) == 9.62 and '+9.62 [7.52, 11.71]' in master,
          'B1 difference changed')
    print('Recomputed B1 exact matches from 76,800 binary grades on 1,536 questions.')


def verify_index(master):
    html = OUTPUT.read_text()
    digest = hashlib.sha256(master.encode()).hexdigest()[:12]
    check('Master SHA-256 prefix ' + digest in html, 'Rebuild after editing the master')
    raw = html.split('<script type="application/json" id="records">', 1)[1].split('</script>', 1)[0]
    payload = json.loads(raw)
    indexed = {record[1] for record in payload}
    required = set(git('ls-files', '-z', 'results', 'notes', 'prereg', 'research/forecast').split('\0'))
    check(not (required - {''} - indexed), f'Missing files: {required - indexed}')
    check(''.join(record[-1] for record in payload if record[1] == MASTER) == master,
          'Indexed document lost text')
    print(f'Checked {len(indexed):,} indexed source paths for archive coverage.')


def replay():
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as folder:
        tmp = Path(folder)
        base = ROOT / 'paper/eplus'
        forecast = ROOT / 'research/forecast'
        shutil.copytree(base / 'supplement', tmp / 'supplement')
        for name in ('reports', 'protocols'):
            shutil.copytree(forecast / name, tmp / name)
        shutil.copy(forecast / 'scorecard.py', tmp)
        b1 = Path('reports/B1_tables.md')
        (tmp / b1).unlink()
        for script in ('supplement/arithmetic.py', 'supplement/transitions.py',
                       'supplement/exhibits.py', 'scorecard.py'):
            subprocess.run([sys.executable, script], cwd=tmp, check=True,
                           env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                                    PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(tmp / 'mpl')))
        wrappers = {'matched.tex', 'adviceextras.tex', 'diagnostics.tex', 'seedextras.tex', 'boundaries.tex'}
        files = {p.name for p in (base / 'tables').iterdir() if p.is_file()} - wrappers
        check(files == {p.name for p in (tmp / 'tables').iterdir()}, 'Different generated tables')
        for name in files:
            check((tmp / 'tables' / name).read_bytes() == (base / 'tables' / name).read_bytes(), name)
        check((tmp / b1).read_bytes() == (forecast / b1).read_bytes(), b1)
        print(f'Byte matches for {len(files)} E+ files and B1_tables.md.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    master = (ROOT / MASTER).read_text()
    rows = [[clean(c) for c in line.strip('|').split('|')]
            for line in master.splitlines() if line.startswith('|')]
    verify_tables(master, rows)
    verify_retrieval(master, rows)
    verify_index(master)
    if args.replay:
        replay()
