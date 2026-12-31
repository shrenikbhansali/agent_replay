"""Three prespecified displays on every held-out development problem."""

from pathlib import Path
import sys
from tiebench import hx, sha256_file
from . import ROOT, award_transfer as acq
from .award_data import OUT, read, store

HOME = OUT / "teacher"
PLAN = ROOT / "prereg/v4_teacher_student.md"
N = 384
SEEDS = (261101, 261102, 261103)
DOMAINS = ("math", "code")
SOURCES = ("granite0", "granite1", "granite2", "granite3", "phi4", "gemma")


def source():
    return dict(
        inputs=acq.context(),
        plan=sha256_file(PLAN),
        script=sha256_file(Path(__file__)),
        manifest=sha256_file(acq.HOME / "screen-0.json"),
    )


def displays(r):
    x = r["candidates"]
    newcomer = x[4:6]
    if int(hx(["teacher-component", r["id"]]), 16) % 2:
        newcomer = newcomer[::-1]
    return [x[:4], newcomer + x[:2], x[:2] + newcomer]


def panel(domain):
    # The failed screen is recorded separately. Here every incoming row is used.
    meta = read(acq.HOME / "screen-0.json")
    path = acq.HOME / "screen-0-items.json"
    assert meta["source"] == acq.context() and meta["rows"] == sha256_file(path)
    keyed = {(r["id"], r["label"]): r for r in read(path) if r["domain"] == domain}
    assert len(keyed) == 2 * N
    groups = []
    for j in range(acq.SHARDS):
        inputs = acq.tasks("screen")[j :: acq.SHARDS]
        a, p, g = [acq.outcomes("screen", k, 0, j) for k in acq.SOURCE]
        for i, item in enumerate(inputs):
            if item["domain"] != domain:
                continue
            q = item["id"]
            early, late = [keyed[q, t] for t in ("original", "shift")]
            assert early["stem"] == late["stem"] == item["question"]
            options = a[i]["options"] + [p[i]["options"][0], g[i]["options"][0]]
            cs = early["candidates"] + [late["candidates"][0], late["candidates"][2]]
            grades = [x in early["pass_idxs"] for x in range(4)] + [
                x in late["pass_idxs"] for x in [0, 2]
            ]
            caps = [x["stop"] is None for x in options]
            assert not any(c and y for c, y in zip(caps, grades, strict=True))
            groups.append(
                dict(
                    id=q,
                    domain=domain,
                    stem=item["question"],
                    candidates=cs,
                    grades=grades,
                    caps=caps,
                )
            )
    assert len(groups) == len(set(r["id"] for r in groups)) == N
    return groups


def opportunity(rows):
    from collections import Counter

    a = [r["grades"] for r in rows]
    n = len(a)
    assert n == N
    gaps = [sum(x[4:]) - sum(x[:2]) for x in a]
    m = sum(gaps) / (2 * n)
    discordant = sum(x != 0 for x in gaps)
    return dict(
        n=n,
        passes={k: sum(x[i] for x in a) for i, k in enumerate(SOURCES)},
        caps={k: sum(r["caps"][i] for r in rows) for i, k in enumerate(SOURCES)},
        any_original=sum(any(x[:4]) for x in a),
        any_upgraded=sum(any(x[:2] + x[4:]) for x in a),
        incumbent=sum(sum(x[:2]) for x in a) / (2 * n),
        new_pair=sum(sum(x[4:]) for x in a) / (2 * n),
        delta_pp=100 * m,
        discordant=discordant,
        counts=Counter(gaps),
        supported=abs(m) >= 0.05 and discordant >= 50,
        panel=hx(rows),
    )


def verify(domain):
    obj = read(HOME / f"panel-{domain}.json")
    rows = panel(domain)
    assert obj["source"] == source() and obj["opportunity"]["panel"] == hx(rows)
    return rows


def main(domain):
    assert domain in DOMAINS
    result = opportunity(panel(domain))
    store(HOME / f"panel-{domain}.json", dict(source=source(), opportunity=result))
    print(domain, result, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
