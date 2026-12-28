"""Check whether fixing the Mistral tokenization regex changes any inputs."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file
from . import order_inputs as d, order_bench as o, order_replication as r


def run(part, alternate=False):
    who = "ms24"
    data, record = d.read(who, part)
    tok = r.tokenizer(who, True)
    rows = o.select(part)
    labels = None
    start = 0
    changes = 0
    sizes = 0
    for ids, counts, flat in d.token_lists(who, tok, rows):
        if labels is None:
            labels = ids
        assert ids == labels == record["label_ids"]
        off = np.cumsum([0, *counts])
        old = data["offset"][start : start + len(counts) + 1]
        if not np.array_equal(off, old - old[0]) or not np.array_equal(
            data["tokens"][old[0] : old[-1]], flat
        ):
            for i in range(len(counts)):
                t = data["tokens"][old[i] : old[i + 1]]
                alt = flat[off[i] : off[i + 1]]
                sizes += int(len(t) != len(alt))
                changes += int(not np.array_equal(t, alt))
        start += len(counts)
    assert start == record["n"]
    if changes:
        # Test the frozen calendar separately from the regex if the inputs differ.
        d.enroll(who, part, r.tokenizer(who, False), d.provenance(who), True)
    doc = dict(
        name=who,
        set=part,
        replication=alternate,
        n=start,
        date=r.DATE,
        tokens_changed=changes,
        lengths_changed=sizes,
        source=sha256_file(d.destination(who, part)),
        routine=sha256_file(__file__),
    )
    print(doc, flush=True)
    o.record(o.BASE / "regex" / (part + ".json"), doc, False)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("sets", nargs="+", choices=o.SPLITS)
    p.add_argument("--alternate", action="store_true")
    a = p.parse_args()
    if a.alternate:
        with r.protocol():
            for part in a.sets:
                run(part, True)
    else:
        for part in a.sets:
            run(part)
