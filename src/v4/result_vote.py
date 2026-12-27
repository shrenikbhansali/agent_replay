"""Make one map of equality classes of feasible SQL results per bank.

The vote uses no reference rows or target grading metadata. Exact equality of
sets (BIRD) or unordered bags (Spider) never infers an ORDER BY from the gold.
Serialization retains class numbers local to each request, never database rows.
"""

from collections import Counter
import argparse
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT, RUN
from .banks import load_panel
from .competition import TEST, FIXED
from .four_transfer import load_target


def public_keys(task, panel):
    from .sql_recheck import reference

    e, clock, _ = reference()
    sql = task.removeprefix("public_")
    answers = {m: [None] * len(panel.rows) for m in panel.ok}
    with clock.frozen(), e.archive(sql) as z:
        goals = e.public(sql)["goals"]
        assert [r["id"] for r in goals] == [r["id"] for r in panel.rows]
        for db, indices in e.groups(goals):
            with e.connect(z, sql, db) as (conn, _):
                for i in indices:
                    labels = {}
                    queries = {}
                    for m in sorted(panel.ok):
                        query = panel.proposals[m][i]
                        if query == "[no complete query]":
                            query = None
                        if query not in queries:
                            status, rows = e.execute(conn, query)
                            if status == "ok":
                                key = (
                                    frozenset(rows)
                                    if sql == "bird"
                                    else frozenset(Counter(rows).items())
                                )
                                queries[query] = labels.setdefault(key, len(labels))
                            else:
                                queries[query] = None
                        answers[m][i] = queries[query]
                        assert (answers[m][i] is not None) == bool(panel.signal[m][i]), (db, m, i)
            print(task, db, len(indices))
    return answers


def cache(target):
    raw = RUN / "votes" / (target + ".json")
    meta = REPORT / "votes" / (target + ".json")
    return raw, meta


def load(target, panel):
    raw, meta = cache(target)
    proof = load_json(meta)
    assert proof["bank"] == panel.hashes and proof["file"] == sha256_file(raw)
    assert proof["ids"] == hx([r["id"] for r in panel.rows])
    y = load_json(raw)
    assert sorted(y) == sorted(panel.ok)
    for m in y:
        assert [int(i is not None) for i in y[m]] == panel.signal[m].tolist()
    return y


def main(target):
    if target == "bird":
        from .vote import keys

        panel = load_panel("bird", models=FIXED + TEST["bird"])
        answers, checks = keys(panel, target)
        assert not any(x["n_different"] for x in checks.values())
    else:
        panel = load_target(target)
        answers = public_keys(target, panel)
    raw, meta = cache(target)
    receipt = dict(
        ids=hx([r["id"] for r in panel.rows]),
        bank=panel.hashes,
        file=save_json(raw, answers, privacy_check=False, overwrite=True),
        target=target,
        count=len(panel.rows),
    )
    save_json(meta, receipt, overwrite=True)
    assert load(target, panel) == answers


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=("bird", "public_bird", "spider"))
    main(ap.parse_args().target)
