"""Reconcile twelve fits and re-grade the same public problems in four views."""

from argparse import ArgumentParser
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import pass_length_run as run, pass_length as s, pass_length_metrics as metrics
from .order_inputs import digest
from . import derivation_data as d


def grade(rows, raw):
    from exp1302b_genselect_audit import extract_last_boxed, answers_match

    assert len(raw) == 4 * len(rows) == 4 * s.N
    arrays = {k: np.zeros((2, 2, s.N), dtype=np.uint8) for k in metrics.FIELDS}
    for i, r in enumerate(rows):
        gold = d.numeric(r["gold"])
        for j, v in enumerate((r, s.paired(r))):
            for pos, side in enumerate(s.SIDES):
                t = (j, pos, i)
                index = (2 * j + pos) * s.N + i
                line = raw[index]
                assert line["id"] == index
                target = v["jud_idx"]
                assert d.display(v, side)[-1 if pos else 0] == target
                text = line["raw"]
                choices = [val.strip() for val in v["candidates"]]
                box = extract_last_boxed(text)
                arrays["pass"][t] = answers_match(box, v["gold"])
                arrays["strict"][t] = (
                    gold is not None and d.numeric(d.boxed(text)) == gold
                )
                arrays["any_copy"][t] = text in choices
                arrays["winner_copy"][t] = text == choices[target]
                arrays["missing"][t] = not box
                arrays["capped"][t] = not line["ended"]
    return arrays


def collect(reader, n):
    rows = s.load()
    q = np.asarray([bool(d.strict_eval(r)) for r in rows])
    assert int(q.sum()) == load_json(s.META)["strict"]
    # No public row IDs. Reorder once per size-independent paired sample.
    ix = np.random.default_rng(197712).permutation(s.N)
    docs = {}
    stamps = {}
    records = []
    for seed in s.SEEDS[:n]:
        initials = set()
        prompts = set()
        train = []
        results = []
        for arm in s.ARMS:
            path, cfg, r, raw = run.material(reader, arm, seed)
            link = run.receipt(reader, arm, seed)
            c = load_json(link)
            assert c["config"] == cfg and c["file_sha"] == sha256_file(
                path / "complete.json"
            )
            assert c["output_sha"] == r["output_sha"]
            assert c["job"] == r["job"] != c["verifier"]
            assert (
                c["evaluation"]
                == r["evaluation"]
                == stamps.setdefault("views", c["evaluation"])
            )
            assert c["contract"] == r["train"]["contract"]
            for k in ("initial", "final"):
                assert c[k] == r["train"][k]
            initials.add(c["initial"])
            proof = c["contract"].copy()
            prompts.add(proof.pop("inputs"))
            train.append(proof)
            docs[path.name] = sha256_file(link)
            results.append(grade(rows, raw))
        assert len(prompts) == 2 and len(initials) == 1 and train[0] == train[1]
        records.append(
            {k: np.stack([r[k] for r in results], axis=0) for k in metrics.FIELDS}
        )
    g = {
        k: np.stack([r[k] for r in records], axis=0)[..., ix].copy()
        for k in metrics.FIELDS
    }
    assert len(docs) == 2 * n
    return dict(g, eligible=q[ix]), docs


def report(reader, n, verify=False):
    g, receipts = collect(reader, n)
    sign = digest(g)
    valid = g.pop("eligible")
    result = metrics.report(g, valid, 197603)
    report = dict(
        study=run.design(),
        program=sha256_file(__file__),
        analysis=sha256_file(metrics.__file__),
        checks=receipts,
        grades=sign,
        reader=reader,
        result=result,
    )
    target = s.DIR / f"{reader}_{n}.json"
    if not verify and not target.exists():
        save_json(target, report)
    assert load_json(target) == report
    for a in ("full", "pair", "interaction"):
        z = result["primary"][a]
        print(reader, n, a, z if a == "interaction" else z["effect"])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("reader", choices=d.READERS)
    ap.add_argument("n", type=int, choices=(1, 3))
    ap.add_argument("--check", dest="verify", action="store_true")
    report(**vars(ap.parse_args()))
