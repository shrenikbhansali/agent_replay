"""Audit the per-step sufficient statistics on the actual numerical histories."""

from argparse import ArgumentParser
from tiebench import sha256_file, hx, load_json, save_json
from . import (
    REPORT,
    ROOT,
    credit_flow as flow,
    path_values as p,
    path_run as mixed,
    dual_prompts as paired,
    trace_data as single,
    head_math as titled,
    checked_sources as supply,
    checked_bank as bank,
)

HOME = REPORT / "prefix_mass"


def one_trace(tr, m, seed, arm):
    rows, info = single.assign(tr, seed, arm)
    assert info == load_json(single.path(m)[1])["arms"][str(seed)][arm]
    z = []
    for prompt, reply, change in rows:
        if change:
            j, t, strength = change
            assert strength == 1 and t != reply[j]
            weights = [1] * len(reply)
            weights[j] = 0.5
            z.append((prompt, reply, weights))
            z.append(
                (
                    prompt,
                    reply,
                    [0.5 if i == j else 0 for i in range(len(reply))],
                    [[j, t]],
                )
            )
        else:
            z.append((prompt, reply))
    return rows, info, z


def audit(t1, t2, eos, short=False):
    a, b = t1[:2], t2[:2]
    assert a[1]["steps"] == b[1]["steps"]
    raw1, raw2 = a[0], b[0]
    same = [x for x, t, w in raw1] == [x for x, t, w in raw2]
    assert same

    def blocks(batch):
        for i in range(0, len(batch), 16):
            yield batch[i : i + 16]

    def groups():
        begin = [0, 0]
        for u, v in zip(blocks(raw1), blocks(raw2), strict=True):
            batches = []
            sizes = []
            for i, (r, side) in enumerate([(u, t1), (v, t2)]):
                divisor = sum(len(z) for x, z, w in r)
                sizes.append(divisor)
                if short:
                    length = sum(1 + int(w is not None) for x, t, w in r)
                    batch = side[2][begin[i] : begin[i] + length]
                    begin[i] += length
                else:
                    assert sum(sum(w) for x, t, w in r) == divisor
                    batch = r
                assert (
                    sum(sum(row[2]) if len(row) > 2 else len(row[1]) for row in batch)
                    == divisor
                )
                batches.append(batch)
            yield dict(left=batches[0], right=batches[1], eos=eos, divisors=sizes)
        if short:
            assert begin == [len(t1[2]), len(t2[2])]

    estimates = flow.aggregate(groups())
    assert estimates["batches"] == a[1]["steps"]
    return dict(
        estimates,
        contract=[hx(a[1]), hx(b[1])],
        tokens=[sum(len(t) for q, t, e in r) for r in (raw1, raw2)],
    )


def validate(name, x):
    primary = name in ("first", "paired")
    if primary or name == "next":
        assert x["changed_terminal_edges"] == 0
        assert min(x["flow_violations_left"], x["flow_violations_right"]) > 0
        if primary:
            assert x["changed_conditionals"] == 2 * 935 and x["exposure"] == 0
            assert x["reassigned"] == x["table_distance"] > 0
        else:
            assert x["changed_conditionals"] == 0 and x["reassigned"] == 0
            assert x["table_distance"] == x["exposure"] > 0
    if name in ("heading", "complete", "relay"):
        assert x["flow_violations_left"] == x["flow_violations_right"] == 0
        assert x["changed_terminal_edges"] > 0
        assert min(x["exposure"], x["reassigned"]) > 0
        if name == "heading":
            assert x["changed_position_bins"] == 0
    if name == "split":
        assert x["changed_conditionals"] == 0 and x["exposure"] > 0
        assert x["flow_violations_left"] > 0 and x["flow_violations_right"] > 0


def histories(m):
    tok = p.tokenizers([m])[m]
    eos = tok.eos_token_id
    tr, _, _ = single.load(m)
    for i in range(3):
        for study, data, s, arms in [
            ("first", mixed, p.SEEDS[i], ["forkF", "forkL"]),
            ("next", mixed, p.SEEDS[i], ["nextF", "nextL"]),
            ("paired", paired, paired.SEEDS[i], ["forkF", "forkL"]),
            ("heading", titled, titled.SEEDS[i], ["WholeF", "WholeL"]),
        ]:
            side = [data.training(dict(reader=m, seed=s, arm=a), tok) for a in arms]
            yield study, s, audit(*side, eos)
        for study, arms in [
            ("complete", ["p100", "p0"]),
            ("split", ["balance100", "balance0"]),
        ]:
            s = single.SEEDS[i]
            side = [one_trace(tr, m, s, a) for a in arms]
            yield study, s, audit(*side, eos, True)


def student(m, n):
    child = bank.other(m)
    tok = p.tokenizers([child])[child]
    for s in supply.SEEDS[:n]:
        local, doc = bank.paths(m, s)
        r = load_json(doc)
        assert r["file"] == sha256_file(local)
        if not r["eligible"]:
            continue
        kwargs = dict(reader=child, teacher=m, seed=s, bank=sha256_file(doc))
        trained = [
            bank.training(dict(kwargs, arm=a, contract=r["schedules"][a]), tok)
            for a in ("F", "L")
        ]
        yield "relay", s, audit(*trained, tok.eos_token_id)


def run(m, stage, check=False):
    flow.examples()
    source = {
        module.__name__: sha256_file(module.__file__)
        for module in (flow, p, mixed, paired, single, titled, supply, bank)
    }
    summary = {}
    for study, s, row in (
        histories(m) if stage == "treatment" else student(m, int(stage))
    ):
        validate(study, row)
        summary.setdefault(study, {})[str(s)] = row
        print(
            study,
            s,
            row["changed_conditionals"],
            row["changed_terminal_edges"],
            row["reassigned"],
            row["exposure"],
            flush=True,
        )
    path = HOME / f"{m}_{stage}.json"
    rec = dict(
        model=m,
        stage=stage,
        studies=summary,
        source=source,
        scope=sha256_file(ROOT / "prereg/v4_prefix_mass.md"),
        audit=sha256_file(__file__),
    )
    if not check and not path.exists():
        save_json(path, rec)
    assert load_json(path) == rec


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=p.READERS)
    cli.add_argument("stage", choices=("treatment", "1", "3"))
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
