"""Extract anonymous, unlinkable histograms for two primary paper claims."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from tiebench import hx, model_path, load_json, sha256_file, save_json
from . import branch_events as source, fixed_credit
from . import ROOT, REPORT
from . import token_design as d

OUT = REPORT / "writer_audit"


def histogram(x):
    assert x.ndim == 2 and x.dtype.kind in "iu"
    counts = Counter(tuple(map(int, row)) for row in x)
    return [[n, *key] for key, n in sorted(counts.items())]


def compressed(values, cluster):
    labels, idx, n = np.unique(cluster, return_inverse=True, return_counts=True)
    assert len(n) == len(labels)
    items = np.stack([np.bincount(idx, weights=x) for x in values], axis=1)
    assert (items == items.astype(int)).all()
    return histogram(np.c_[n, items.astype(int)])


def outcomes(task):
    mode = "python" if task == "apps" else "sql"
    p, _, _, ix = d.sample_bank(task)
    names = d.PAIR[mode]
    candidates = np.array(
        [[source.clean(p.proposals[k][i]) for i in ix] for k in names], object
    )
    labels = np.array([p.ok[k][ix] for k in names], int)
    assert (labels.sum(0) == 1).all()
    left = labels[0].astype(bool)
    right = np.where(left, candidates[0], candidates[1])
    bad = np.where(left, candidates[1], candidates[0])
    cluster = p.cluster[ix]
    links = {}
    rows = {}
    cases = {}
    f = REPORT / "token/events" / (task + ".json")
    table = load_json(f)
    field = table["primary"]
    metric = table["grades"][field]["policies"]
    checks = load_json(REPORT / "opposition/fixed_credit.json")["panels"]
    for reader in d.READERS:
        series = {}
        grades = {}
        service = {}
        old = load_json(REPORT / "opposition" / f"{task}_{reader}_3s_fork.json")
        for policy in ("all", "opp", "fork", "next"):
            cache = [
                source.cached(task, mode, p, ix, reader, policy + x, links)
                for x in ("F", "L")
            ]
            score, text = source.values(cache, field, np.ones(len(ix), bool))
            _, mask = source.events(score, text, right, bad, left)
            for key, selected in mask.items():
                expect = metric[policy]["writers"][reader]["counts"][key]
                assert source.count(selected) == expect
            ordered = np.stack(
                [
                    score[:, :, 0],
                    np.where(left, score[:, :, 1], score[:, :, 2]),
                    np.where(left, score[:, :, 2], score[:, :, 1]),
                ],
                axis=2,
            )
            if policy in ("all", "opp"):
                for j, k in enumerate(("F", "L")):
                    name = policy + k
                    x = ordered[j].transpose(0, 2, 1)
                    series[name] = x[..., 1] - x[..., 2]
                    service[name] = x.sum(1).tolist()
                    for col, src in enumerate(["solo", "front", "back"]):
                        np.testing.assert_allclose(
                            100 * x[..., col].mean(1),
                            old["service"][name][src]["per_seed"],
                        )
                continue
            # Three grades per writer, then each failing-endpoint copy flag.
            wrong_first = np.where(left, text[0, :, 2], text[0, :, 1])
            wrong_last = np.where(left, text[1, :, 1], text[1, :, 2])
            pair = np.concatenate(
                [
                    ordered[0],
                    ordered[1],
                    np.array(
                        [
                            (wrong_first == bad) & (bad != ""),
                            (wrong_last == bad) & (bad != ""),
                        ]
                    ).transpose(1, 0, 2),
                ],
                axis=1,
            )
            grades[policy] = [histogram(fit.T) for fit in pair]
            cases.setdefault(policy, []).append(mask["positive"].sum(0))
        diff = fixed_credit.contrast(series)
        expected = checks[f"{task}_{reader}"]["effects"]
        for k, v in diff.items():
            np.testing.assert_allclose(100 * v.mean(1), expected[k]["per_seed"])
        rows[reader] = dict(
            marginals=service,
            events=grades,
            bootstrap={k: compressed(v, cluster) for k, v in diff.items()},
            reference={k: expected[k]["adjusted24"] for k in diff},
        )
    assert all(table["sources"][k] == v for k, v in links.items())
    return dict(
        n=len(ix),
        clusters=len(set(cluster)),
        families=list(d.READERS),
        seeds=list(d.SEEDS),
        fits=rows,
        recurrences={k: histogram(np.stack(v, axis=1)) for k, v in cases.items()},
        event_sha=sha256_file(f),
        included=hx(links),
    )


def toys():
    from transformers import AutoTokenizer
    from exp1307_nonpos_and_dose import render_sql_prompt
    from exp1309_wave4_competence_and_remedies import _render_unaided_prompt
    from exp1317_e82_lcb_upgrade import _render_sd, _render_unaided

    sys.path.insert(0, str(ROOT / "demo" / "branch"))
    import examples

    fixtures = examples.build(
        render_sql_prompt, _render_unaided_prompt, _render_sd, _render_unaided
    )
    bundle = {}
    for reader in d.READERS:
        tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
        spec = load_json(ROOT / "env" / (reader + ".json"))
        result = {}
        for k, c in fixtures.items():
            seqs = [d.names.response(tok, k, u) for u in c["bodies"]]
            assert seqs[0] != seqs[1]
            tokenized = {
                tag: d.encode(tok, reader, v) for tag, v in c.items() if tag != "bodies"
            }
            result[k] = dict(replies=seqs, inputs=hx(tokenized), templates=hx(c))
        bundle[reader] = dict(
            repo=spec["repo"],
            revision=spec["revision"],
            tasks=result,
            eos=tok.eos_token_id,
        )
    return bundle


def run(check):
    out = dict(
        tasks={t: outcomes(t) for t in ("bird", "spider", "apps")},
        examples=toys(),
        builder=sha256_file(Path(__file__)),
        metric=sha256_file(REPORT / "opposition/fixed_credit.json"),
    )
    f = OUT / "aggregates.json"
    if not check and not f.exists():
        save_json(f, out)
    assert out == load_json(f)
    print("verified", sha256_file(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
