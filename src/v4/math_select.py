"""Fix a list assignment by calibration-only grades. Keep the 480 outcomes closed."""

import itertools
import random
from collections import Counter
import numpy as np
from tiebench import hx, sha256_file, save_json, load_json
from . import REPORT
from .math_generate import MODELS, FOLDER
from .math_data import load, numeric, boxed

SPLIT = 160
CHOICE = REPORT / "math_assignment.json"


def read_solvers(calibration=True, models=MODELS, include_text=False):
    rows = load()
    choose = slice(0, SPLIT) if calibration else slice(SPLIT, None)
    if not calibration:
        assert CHOICE.exists()
    all_scores = {}
    all_text = {}
    refs = {}
    for m in models:
        path = FOLDER / m
        link = REPORT / "math" / (m + ".json")
        refs[m] = sha256_file(link)
        check = load_json(link)
        assert check["recovered"] == sha256_file(path / "complete.json")
        assert check["scored"] == sha256_file(path / "scores.json")
        assert check["cfg"]["model"] == m
        scores = load_json(path / "scores.json")[choose]
        assert [s["id"] for s in scores] == [r["id"] for r in rows[choose]]
        assert all(
            s["ok"] == int(s["answer"] == r["gold"]) for s, r in zip(scores, rows[choose], strict=True)
        )
        all_scores[m] = scores
        if include_text:
            data = []
            for name, digest in sorted(load_json(path / "complete.json")["parts"].items()):
                assert sha256_file(path / name) == digest
                data += load_json(path / name)["records"]
            data = data[choose]
            assert len(data) == len(scores)
            for row, s in zip(data, scores):
                assert row["id"] == s["id"]
                assert numeric(boxed(row["solution"])) == s["answer"]
            all_text[m] = [row["solution"] for row in data]
    return rows[choose], all_scores, all_text, refs


def baseline(bank, order, names):
    rank = [m for m in order if m in names]
    answers = np.array([[int(x["ok"]) for x in bank[m]] for m in rank])
    valid = np.array([[x["valid"] for x in bank[m]] for m in rank])
    first = np.where(valid.any(axis=0), np.argmax(valid, axis=0), 0)
    ok = answers[first, np.arange(len(first))]
    tally = []
    for i in range(len(first)):
        counts = Counter(bank[m][i]["answer"] for m in rank if bank[m][i]["valid"])
        # Fall back to highest ranked if all invalid.
        chosen = max(rank, key=lambda m: counts[bank[m][i]["answer"]])
        tally.append(bank[chosen][i]["ok"])
    return dict(top=answers[0], first_valid=ok, plurality=np.array(tally), oracle=answers.max(0))


def select():
    rows, bank, _, refs = read_solvers()
    ok = {m: np.array([s["ok"] for s in b]) for m, b in bank.items()}
    counts = {m: int(x.sum()) for m, x in ok.items()}
    rank = sorted(bank, key=lambda m: (-counts[m], m))
    winner = rank[0]
    others = sorted(rank[1:])
    for min_up, max_gap in [(8, 5), (4, 8), (0, 160)]:
        cases = []
        cache = {}
        for fixed in itertools.combinations(others, 2):
            partners = [winner, *fixed]
            pool = sorted(set(others) - set(fixed))
            for inc in pool:
                for a, b in itertools.combinations([m for m in pool if m != inc], 2):
                    gain = min(counts[a], counts[b]) - counts[inc]
                    if gain < min_up or abs(counts[a] - counts[b]) > max_gap:
                        continue
                    headrooms = []
                    for m in (a, b):
                        key = tuple(sorted([m, *partners]))
                        if key not in cache:
                            base = baseline(bank, rank, key)
                            cache[key] = {k: int(v.sum()) for k, v in base.items()}
                        score = cache[key]
                        headrooms.append(score["oracle"] - max(score["top"], score["plurality"]))
                    changed = int((ok[a] != ok[b]).sum())
                    cases.append((-min(headrooms), -changed, -gain, partners, inc, a, b))
        if cases:
            break
    assert cases
    room, changes, gain, fixed, inc, a, b = min(cases)
    chosen = [inc, a, b]
    controls = {
        m: {k: int(v.sum()) for k, v in baseline(bank, rank, [m, *fixed]).items()} for m in chosen
    }
    tag = dict(
        sources=refs,
        calibration_n=len(rows),
        reserved_n=480,
        rank=rank,
        solved=counts,
        thresholds=[min_up, max_gap],
        eligible=len(cases),
        partners=fixed,
        alternatives=chosen,
        headroom=-room,
        different=-changes,
        min_improvement=-gain,
        comparison=controls,
    )
    print({k: v for k, v in tag.items() if k != "sources"})
    return tag


def order_for(uid, m, s, partners):
    anchors = sorted(partners)
    random.Random(int(hx(["gs-transfer-v4", uid])[:16], 16)).shuffle(anchors)
    row = [m, *anchors]
    return row[-s:] + row[:-s]


def random_slot(uid):
    return int(hx(["gs-random-display", uid])[:16], 16) % 4


if __name__ == "__main__":
    import sys

    record = select()
    if "--check" in sys.argv:
        assert load_json(CHOICE) == record
    else:
        save_json(CHOICE, record)
    print("assignment SHA", sha256_file(CHOICE))
