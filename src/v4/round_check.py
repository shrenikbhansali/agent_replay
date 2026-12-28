"""Regenerate every round-number case and verify a frozen archive by paired order."""

from collections import defaultdict
import gzip
import json
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import round_data as d, round_run as run, path_check
from .order_inputs import digest

FIELDS = (
    "correct",
    "strict",
    "subtotal0",
    "subtotal1",
    "trace0",
    "trace1",
    "wrong_after0",
    "wrong_after1",
    "arithmetic",
    "tracks",
    "not_valid",
    "capped",
    "direct",
    "direct_single",
    "forced0",
    "forced1",
    "single0",
    "single1",
    "single",
    "multi",
    "word_work",
    "word_direct",
    "word_subtotal0",
    "word_subtotal1",
)
MASKS = ("product", "unique", "large", "carry")


def outputs(row, replies):
    (x, total), (y, other) = row["paths"]
    assert (total != other) == (row["panel"] == "implicit")
    assert x != y or row["panel"] == "implicit"
    names = [f"{row['panel']}.{row['i']}.{k}" for k, _, __ in d.prompts(row)]
    assert list(replies) == names

    def measured(key):
        k = f"{row['panel']}.{row['i']}.{key}"
        return path_check.parse(replies[k])[0] if k in replies else ()

    only = []
    for k in range(2):
        target = x if row["panel"] == "implicit" else total
        only.append(measured(f"only{k}") == (target,))
    lines = []
    bare = measured("bare.work")
    bare_direct = measured("bare.direct")
    for j in (0, 1):
        k = str(j) + "."
        output = measured(k + "work")
        answer = measured(k + "direct")
        true = output[-1:] == (total,)
        right = output[:1] == (x,)
        # In two original mixed expressions the two first operations coincide in
        # value. Count a correct product, never evidence for a wrong operation.
        wrong = x != y and output[:1] == (y,)
        forces = [measured(k + "supply" + str(w))[-1:] == (total,) for w in (0, 1)]
        op_error = bool(row["panel"] == "implicit" and len(output) == 2 and not right)
        tracked = op_error and output[-1] == output[0] + row["residual"]
        values = [
            true,
            true and len(output) == 2,
            right,
            wrong,
            output == (x, total),
            output == (y, other),
            right and len(output) >= 2 and not true,
            wrong and len(output) >= 2 and not true,
            op_error,
            tracked,
            not bool(output),
            not replies[f"{row['panel']}.{row['i']}.{j}.work"]["ended"],
            answer[-1:] == (total,),
            answer == (total,),
            *forces,
            *only,
            len(output) == 1,
            len(output) > 1,
            bare[-1:] == (total,),
            bare_direct[-1:] == (total,),
            bare[:1] == (x,),
            bare[:1] == (y,),
        ]
        assert len(values) == len(FIELDS) and int(right) + int(wrong) <= 1
        lines.append(values)
    return lines


def verify(m, dose, a, s, check):
    folder, cfg = run.station(m, dose, a, s)
    src = folder / "complete.json"
    rec = load_json(src)
    assert cfg == rec["config"]
    file = folder / (rec["job"] + ".json.gz")
    assert sha256_file(file) == rec["output"]
    with gzip.open(file, "rt") as f:
        replies = json.load(f)
    reference = load_json(d.BANK)
    cases = list(d.inventory())
    assert hx(cases) == reference["cohort"]
    tok = d.d.p.tokenizers([m])[m]
    prompts = d.encode(tok, m, cases)
    assert (
        hx(prompts) == reference["writer"][m]["input"]
        and list(d.pack.decode(d.table(m))) == prompts
    )
    assert rec["n"] == len(replies) == len(prompts) == reference["writer"][m]["n"]
    training = rec["train"]
    if a == "base":
        assert training is None
        early = late = None
    else:
        train, _, meta = d.group_bank.load(m)
        batch, info = d.group_bank.batch(train, dose, s, a)
        assert training["contract"] == info == meta["schedules"][f"{dose}_{s}"]
        early, late = training["initial"], training["final"]
        assert early != late
    data = defaultdict(dict)
    for (uid, x), reply in zip(prompts, replies, strict=True):
        assert (
            uid == reply["id"]
            and len(x) == reply["n_in"]
            and 1 <= reply["n_out"] <= 96
            and (reply["ended"] or reply["n_out"] == 96)
        )
        head = tuple(uid.split(".")[:2])
        assert uid not in data[head]
        data[head][uid] = reply
    assert len(data) == len(cases)
    table = {}
    stats = {}
    for name in d.PANELS:
        subset = [z for z in cases if z["panel"] == name]
        assert hx(subset) == reference["panels"][name]["triples"]
        x = np.array(
            [outputs(row, data[name, str(row["i"])]) for row in subset], np.uint8
        )
        assert x.shape == (len(subset), 2, len(FIELDS))
        assert (x[:, :, :2].sum(-1) <= 2).all()
        assert np.all((x[:, :, 2] + x[:, :, 3]) <= 1)
        flags = np.array([[r[k] for k in MASKS] for r in subset], bool)
        table[name] = x
        table[name + "_flags"] = flags
        common = sum(r["paths"][0][0] == r["paths"][1][0] for r in subset)
        assert common == (2 if name == "implicit" else 0)
        stats[name] = dict(
            n=len(x),
            common_subtotals=common,
            totals=x.sum(0).tolist(),
            flags=flags.sum(0).tolist(),
        )
    archive = folder / "grades.npz"
    if not check and not archive.exists():
        np.savez_compressed(archive, **table)
    with np.load(archive, allow_pickle=False) as f:
        assert sorted(f.files) == sorted(table) and all(
            np.array_equal(f[k], table[k]) for k in table
        )
    receipt = dict(
        m=m,
        dose=dose,
        arm=a,
        seed=s,
        lock=d.PLAN,
        registry=sha256_file(d.BANK),
        source=sha256_file(src),
        delivery=sha256_file(file),
        measured=sha256_file(archive),
        digest=digest(table),
        validator=sha256_file(__file__),
        parse=sha256_file(path_check.__file__),
        job=rec["job"],
        early=early,
        late=late,
        panels=stats,
    )
    out = d.OUT / "checks" / (folder.name + ".json")
    if not check and not out.exists():
        save_json(out, receipt)
    assert load_json(out) == receipt
    print("verified", folder.name, hx(receipt))


if __name__ == "__main__":
    verify(**run.options(True))
