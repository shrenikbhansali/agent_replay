"""TACO sample tests reconstructed solely from the public text of each question."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import numpy as np
from tiebench import hx, sha256_file
from . import ROOT, replay_panel as p, recognition_code as code
from .award_data import read, store

PLAN = ROOT / "prereg/v4_teacher_public.md"
ORDER = ("display", "short", "source")
VIEWS = ("original", "front", "back")


def examples(statement):
    # Parse standalone section headings with surrounding decorations removed.
    def header(line):
        return " ".join(line.lower().strip("-#* :\t").split())

    active = False
    tag = None
    pairs = []
    x, y = [], []

    def close():
        a, b = "\n".join(x).strip("\n"), "\n".join(y).strip("\n")
        if a.strip() and b.strip() and (a, b) not in pairs:
            pairs.append((a, b))

    for line in statement.splitlines():
        h = header(line)
        if h in ("example", "examples"):
            close()
            x, y, tag, active = [], [], None, True
            continue
        if re.fullmatch(r"(?:notes?|explanation)(?: \d+)?", h):
            close()
            x, y, tag, active = [], [], None, False
            continue
        start = re.fullmatch(r"sample input (\d+)", h)
        if (active and h == "input") or start:
            close()
            x, y, tag = [], [], start[1] if start else ""
            continue
        if tag is None:
            continue
        if tag != "output" and h == ("sample output " + tag if tag else "output"):
            tag = "output"
            continue
        if re.fullmatch(r"(?:sample )?(input|output)(?: \d+)?", h):
            tag, x, y = None, [], []
            continue
        (y if tag == "output" else x).append(line.rstrip())
    close()
    assert all(" ".join(a.split()) in " ".join(statement.split()) for a, b in pairs)
    return pairs


def checks(stem, texts, caps):
    pairs = examples(stem)
    result = []
    for text, cap in zip(texts, caps, strict=True):
        good = None
        if pairs and text.strip() and not cap:
            inputs, outputs = zip(*pairs)
            good = code.grade(text, "stdin", list(inputs), list(outputs))
        result.append(good)
    return dict(cases=len(pairs), digest=hx(pairs), public=result)


def picks(uid, texts, caps, public):
    selected = {}
    for view, view_ids in zip(
        VIEWS, p.displays(dict(id=uid, candidates=list(range(6)))), strict=True
    ):
        m = {}
        for policy in ORDER:
            ids = view_ids
            if policy == "short":
                ids = sorted(ids, key=lambda j: (len(texts[j]), hx(texts[j])))
            if policy == "source":
                ids = sorted(ids, key=(4, 5, 0, 1, 2, 3).index)
            complete = [j for j in ids if not caps[j] and texts[j].strip()]
            accepted = [j for j in complete if public[j] and public[j]["passed"]]
            m[policy] = [(complete or ids)[0], (accepted or complete or ids)[0]]
        selected[view] = m
    return selected


def measure(values):
    a = np.array(values, dtype=float)
    assert a.shape == (p.N, 2, 2)
    diff = a[:, :, 1] - a[:, :, 0]
    rng = np.random.default_rng(261615)
    avg = diff.mean(axis=1)
    draws = avg[rng.integers(len(avg), size=(10000, len(avg)))].mean(axis=1)
    return dict(
        original_rule=float(a[:, :, 0].mean()),
        public_rule=float(a[:, :, 1].mean()),
        gain=float(avg.mean()),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        order_gap=(a[:, 0] - a[:, 1]).mean(axis=0).tolist(),
    )


def reduce(rows, reports, selected):
    # No held-out examples enter the parser, executable programs or selection.
    hidden = p.acq.taco(True)
    states, rates = Counter(), Counter()
    counts = {v: {k: Counter() for k in ORDER} for v in VIEWS}
    ceilings = Counter()
    scores = {k: [] for k in ORDER}
    ncases = Counter()
    for r, report, chosen in zip(rows, reports, selected, strict=True):
        cases = examples(r["stem"])
        assert hx(cases) == report["digest"]
        assert not (
            {" ".join(x.split()) for x, y in cases}
            & {" ".join(x.split()) for x, y in hidden[r["id"]]}
        )
        ncases[len(cases)] += 1
        truth = r["grades"]
        for j, z in enumerate(report["public"]):
            if z is not None:
                states[z["status"]] += 1
                rates[f'public{int(z["passed"])}_heldout{int(truth[j])}'] += 1
        ids = p.displays(dict(id=r["id"], candidates=list(range(6))))
        for view, indices in zip(VIEWS, ids, strict=True):
            ceilings[view] += int(any(truth[i] for i in indices))
            for policy, (a, b) in chosen[view].items():
                assert a in indices and b in indices
                before, after = truth[a], truth[b]
                counts[view][policy].update(
                    no_tests=int(before),
                    with_tests=int(after),
                    wins=int(after and not before),
                    losses=int(before and not after),
                    changed=int(a != b),
                )
        for k in ORDER:
            scores[k].append([[int(truth[i]) for i in chosen[v][k]] for v in VIEWS[1:]])
    metrics = {k: measure(x) for k, x in scores.items()}
    best = max(max(x["original_rule"], x["public_rule"]) for x in metrics.values())
    return dict(
        n=len(rows),
        covered=len(rows) - ncases[0],
        examples=dict(ncases),
        statuses=states,
        comparisons=rates,
        choices=counts,
        upgraded=metrics,
        ceiling=ceilings,
        headroom=ceilings["front"] / len(rows) - best,
    )


def main():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    os.umask(0o077)
    assert examples(
        "Input\nignore\nOutput\nignore\nExamples\n\nInput\n1\nOutput\n5\nInput\n3\nOutput\n7\nNote\nignore"
    ) == [("1", "5"), ("3", "7")]
    assert examples(
        "----- Sample Input 2 ------\n1 3\n----- Sample Output 2 ------\n4"
    ) == [("1 3", "4")]
    assert not examples(
        "Input\nignore\nOutput\nignore\nSample Input 2\n3\nSample Output 4\n7"
    )
    rows = p.verify("code")
    home = p.HOME / "public"
    source = dict(
        lock=sha256_file(PLAN),
        script=sha256_file(Path(__file__)),
        guest=sha256_file(code.runner.__file__),
        grader=sha256_file(code.__file__),
        bank=sha256_file(p.HOME / "panel-code.json"),
    )
    sig = hx(source)

    def one(it):
        i, r = it
        path = home / f"{i}.json"
        if not path.is_file():
            result = checks(r["stem"], r["candidates"], r["caps"])
            store(path, dict(sig=sig, item=hx(r["id"]), result=result))
        info = read(path)
        assert info["sig"] == sig and info["item"] == hx(r["id"])
        return info["result"]

    with ThreadPoolExecutor(4) as pool:
        reports = list(pool.map(one, enumerate(rows)))
    selected = [
        picks(r["id"], r["candidates"], r["caps"], x["public"])
        for r, x in zip(rows, reports, strict=True)
    ]
    choices = store(
        home / "selections.json", dict(sig=sig, grades=hx(reports), choices=selected)
    )
    outcome = reduce(rows, reports, selected)
    assert outcome["ceiling"] == dict(original=72, front=185, back=185)
    store(
        home / "summary.json",
        dict(
            source=source,
            choices=choices,
            summary=outcome,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
