"""Post-review descriptive checks. No model calls. See README.md for data access."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'results/v4'


def read(path):
    return json.loads(path.read_bytes())


def exchange():
    source = REPORT / 'decode_exchange'
    shared = [read(p)['matched']['both'] for p in
              sorted((source / 'specificity').glob('*_sym_3s.json'))]
    assert len(shared) == 6
    cells = ('all', 'both_copied', 'either_copied', 'neither_copied', 'active_both')
    rules = ('before', 'proposal', 'after', 'rerun', 'placebo')
    out = {}
    for arm in ('opp', 'sym'):
        panels = [read(p)['counts'] for p in
                  sorted((source / 'quality').glob(f'*_{arm}_3s.json'))]
        assert len(panels) == 6
        rows = {}
        for cell in cells:
            def total(rule, stat):
                return sum(panel[cell][rule][stat] for panel in panels)
            rows[cell] = dict(unequal=total('free', 'unequal'),
                              **{r: total(r, 'exact_change') for r in rules})
        # With unequal grades the two replies cannot be the same exact proposal.
        rows['one_copied'] = {k: v - rows['both_copied'][k]
                              for k, v in rows.pop('either_copied').items()}
        for k, v in rows['all'].items():
            assert sum(rows[g][k] for g in
                       ('both_copied', 'one_copied', 'neither_copied')) == v
        out[arm] = dict(pairs=sum(p['all']['free']['n'] for p in panels), **rows)
    assert out['opp']['all']['proposal'] == 6905
    out['common'] = dict(
        comparisons=sum(r['exchange']['delta']['total'] for r in shared),
        inside=sum(r['exchange']['delta']['inside'] for r in shared),
        **{arm: {rule: sum(r[rule][key] for r in shared)
                 for rule in ('exchange', 'next')}
           for arm, key in [('opp', 'first'), ('sym', 'other')]})
    return out


def signed(log):
    # [fit, history, attempted problem, field]. See demo/calculation/CHANNELS.md.
    assert log.shape == (3, 2, 1804, 6)
    assert np.array_equal(log[:, 0, :, :4], log[:, 1, :, :4])
    x, y, top, redraw, answer, keep = np.moveaxis(log, -1, 0)
    accepted = answer >= 0
    single = (x + y == 1)
    assert np.all(x + y > 0) and np.all(~keep.astype(bool) | accepted)
    assert np.all(answer[accepted & single] == y[accepted & single])
    z = np.where(top[:, 0] == y[:, 0], 1, -1)
    eligible = single[:, 0]
    # Account for each changed acceptance once, in the direction of the AB history.
    changes = z * (accepted[:, 0].astype(int) - accepted[:, 1].astype(int))
    counts = dict(paired_singles=int(eligible.sum()),
                  positive=int((changes[eligible] > 0).sum()),
                  negative=int((changes[eligible] < 0).sum()))
    for side, h in enumerate(['AB', 'BA']):
        out = {}
        for cell, which in [('single', single), ('tie', ~single)]:
            for phase, active, loc in [('passed', accepted, top),
                                       ('linked', keep == 1, top),
                                       ('redrawn', keep == 1, redraw)]:
                mask = (which & active)[:, side]
                first = ((loc == answer)[:, side] & mask).sum()
                out[f'{cell}_{phase}'] = dict(n=int(mask.sum()), first=int(first),
                                               signed_count=int(2*first-mask.sum()))
        counts[h] = out
    assert (counts['AB']['single_passed']['signed_count']
            - counts['BA']['single_passed']['signed_count']
            == counts['positive'] - counts['negative'])
    return counts


def relay():
    path = ROOT / 'paper/calculation/channels.zip'
    assert sha256(path.read_bytes()).hexdigest() == (
        '3f43f26b56802a1a8b0fc00c5df5bfe7f1a726011b2e33a4f51143e0d09ccbd2')
    counts, cells, sensitivity, prompts = {}, [], {}, {}
    with ZipFile(path) as z:
        for name in ('o37', 'qwen3'):
            with np.load(BytesIO(z.read(name + '.npz')), allow_pickle=False) as data:
                counts[name] = signed(data['assignments'].astype(int))
                for cohort, tasks in [('primary', ('gsm', 'svamp', 'tab')),
                                      ('constructed', ('asdiv', 'singleop', 'svamp_one'))]:
                    for t in tasks:
                        for index, prompt in enumerate(('work', 'direct')):
                            acc = data[t][:, :, :, :, index, :, 0].mean((1, 3, 4))
                            prompts.setdefault(f'{cohort}_{prompt}', []).append(acc)
                for task in ('gsm', 'svamp', 'tab'):
                    # Work prompt, both orders, correctness. Average equally over
                    # problems within task, paired fits, histories, and orders.
                    y = data[task][:, :, :, :, 0, :, 0].astype(bool)
                    baseline = y[:, :, :1]
                    values = np.stack([~baseline & y, baseline & ~y, y], -1)
                    cells.append(values.mean((0, 1, 3, 4)))
                    # An exploratory average across the two histories, by seed.
                    net = (y.astype(float) - baseline).mean((1, 3, 4)) * 100
                    sensitivity[f'{name}_{task}'] = dict(
                        ties=net[:, 1].round(4).tolist(),
                        singles=net[:, 2].round(4).tolist(),
                        both=net[:, 3].round(4).tolist(),
                        interaction=(net[:, 3]-net[:, 2]-net[:, 1]).round(4).tolist())
    pooled = np.mean(cells, 0) * 100
    assert abs(pooled[0, 2] - 46.18) < 0.01
    assert np.allclose(pooled[:, 0]-pooled[:, 1], pooled[:, 2]-pooled[0, 2])
    by_prompt = {}
    for group, values in prompts.items():
        arr = np.stack(values)
        by_prompt[group] = dict(
            accuracy=arr.mean((0, 1)).round(5).tolist(),
            singles_positive_cells=int((arr[:, :, 2] > arr[:, :, 0] + 1e-9).sum()),
            singles_by_teacher_task_pp=(
                (arr[:, :, 2]-arr[:, :, 0]).mean(1) * 100).round(4).tolist())
    return dict(by_teacher=counts, by_teacher_task_seed_pp=sensitivity,
                by_prompt=by_prompt, conflict_percent={
        k: dict(recovered=round(a, 4), lost=round(b, 4), accuracy=round(c, 4))
        for k, (a, b, c) in zip(['linked', 'ties', 'singles', 'both'], pooled)})


def first():
    """On the cluster, read the saved FIRST and symmetric grades and text."""
    from v4.report_token import d, read as record
    from v4.cross_metrics import clean

    panels = {}
    for task in ('bird', 'spider', 'apps'):
        mode = 'python' if task == 'apps' else 'sql'
        field = 'pass' if task == 'apps' else 'success'
        p, _, _, ix = d.sample_bank(task)
        left, right = d.PAIR[mode]
        correct = np.asarray(p.ok[left][ix], bool)
        assert np.all(correct != p.ok[right][ix])
        sets = [{clean(p.proposals[a][i]) for a in (left, right)} - {''} for i in ix]
        for reader in ('o37', 'qwen3'):
            report = read(REPORT / 'token' / f'{task}_{reader}_full_3s.json')
            sides, match, solo = [], [], []
            for arm in ('forkF', 'forkL', 'sym'):
                frames, hits, alone = [], [], []
                for seed in d.SEEDS:
                    (grades, texts), _, _, digest = record(
                        p, ix, task, mode, reader, arm, seed, d)
                    assert digest == report['inputs'][f'{arm}_{seed}']['receipt']
                    score = np.array([[r[field] for r in grades[v]] for v in d.VIEWS], int)
                    frames.append(np.where(correct, 1, -1) * (score[1] - score[2]))
                    alone.append(score[0].astype(bool))
                    hits.append([[clean(t) in s for t, s in zip(texts[v], sets, strict=True)]
                                 for v in d.VIEWS[1:]])
                sides.append(np.array(frames))
                match.append(np.array(hits).sum(1))
                solo.append(np.array(alone))
            gap = sides[0] - sides[1]
            assert np.isclose(50 * gap.mean(), report['scores']['contrasts']['fork']['point'])
            joint = solo[0] & solo[1]
            sym_pair = solo[2] & np.roll(solo[2], -1, 0)
            sym_gap = sides[2] - np.roll(sides[2], -1, 0)
            # All three unordered seed pairs. Neither direction is privileged.
            groups = {}
            for c in range(5):
                mask = (match[0] + match[1]) == c
                groups[str(c)] = dict(n=int(mask.sum()), twice_contrast_sum=int(gap[mask].sum()),
                                      positive=int((joint & mask & (gap == 2)).sum()),
                                      reverse=int((joint & mask & (gap == -2)).sum()))
            panels[f'{task}_{reader}'] = dict(
                by_copies=groups, n=gap.size,
                opposite_symmetric=int((sym_pair & (abs(sym_gap) == 2)).sum()),
                distinct_no_copy=int(np.any((match[0]+match[1]) == 0, axis=0).sum()))
    assert sum(x['n'] for x in panels.values()) == 5742
    assert sum(row['positive'] for x in panels.values()
               for row in x['by_copies'].values()) == 1034
    return panels


def selected_lists(path):
    # This archive contains only retained lists. Do not infer acceptance rates.
    digest = read(REPORT / 'wild/sample.json')['digest']
    assert digest == sha256(path.read_bytes()).hexdigest()
    train, _ = read(path)
    assert len(train) == 2048 and sum(r['is_tie'] for r in train) == 753
    assert all(r['jud_idx'] in r['pass_idxs'] for r in train)

    def report(rows):
        # Signed display position +1 at first, -1 at last, linear in rank.
        def mass(r, j):
            return 1 - 2*j/(r['k']-1)
        avg = lambda xs: round(sum(xs)/len(rows), 5)
        return dict(
            n=len(rows), stems=len(set(r['problem_hash'] for r in rows)),
            first_slot=sum(r['jud_idx'] == 0 for r in rows),
            last_slot=sum(r['jud_idx'] == r['k']-1 for r in rows),
            first_pass=sum(r['jud_idx'] == min(r['pass_idxs']) for r in rows),
            expected_first_pass=avg(1/len(r['pass_idxs']) for r in rows),
            teacher_position=avg(mass(r, r['jud_idx']) for r in rows),
            uniform_passer_position=avg(
                np.mean([mass(r, i) for i in r['pass_idxs']]) for r in rows),
            pass_first=avg(0 in r['pass_idxs'] for r in rows),
            pass_last=avg(r['k']-1 in r['pass_idxs'] for r in rows),
            mean_chars_first=avg(len(r['candidates'][0]) for r in rows),
            mean_chars_last=avg(len(r['candidates'][-1]) for r in rows))

    ties = [r for r in train if r['is_tie']]
    singles = [r for r in train if not r['is_tie']]
    return dict(source_sha256=digest, ties=report(ties), singles=report(singles),
                single_pairs=report([r for r in singles if r['k'] == 2]),
                single_long=report([r for r in singles if r['k'] > 2]),
                ties_shorter=report([r for r in ties if
                    len(r['candidates'][min(r['pass_idxs'])])
                    < len(r['candidates'][max(r['pass_idxs'])])]),
                ties_longer=report([r for r in ties if
                    len(r['candidates'][min(r['pass_idxs'])])
                    > len(r['candidates'][max(r['pass_idxs'])])]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, help='Optional private GenSelect sample')
    parser.add_argument('--runs', action='store_true', help='Use original private program runs')
    args = parser.parse_args()
    checks = dict(exchange=exchange(), relay=relay())
    if args.runs:
        checks['first'] = first()
    if args.bank:
        checks['retained_lists'] = selected_lists(args.bank)
    print(json.dumps(checks, indent=2, sort_keys=True))
