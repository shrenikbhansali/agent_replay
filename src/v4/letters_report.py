"""Grade uniform conditional letter assignments using the previously frozen tables."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import REPORT, ROOT, three_report
import binary_report
import binary_law
import letters
import direct_orders
import keyfree
import three_draws

PIN = "c22952302a0298ee2950a326e44df4bdb9c7a13d7e916186c7363106eb48350f"


def run(tag, source, destination, omit, check):
    assert sha256_file(ROOT / "prereg/v4_independent_letters.md") == PIN
    ids, z, target, proof = three_report.current(tag, source, destination, omit)
    # Design sees only answer labels and number of possible orders.
    designs = letters.prepare(ids, target, z["sizes"])
    strides = np.split(z["fixed"], np.cumsum(z["sizes"])[:-1])
    results = {}
    for subset in ("all", "unflagged", "clean"):
        keep = keyfree.subset_mask(z, subset)
        rows = binary_report.select(z, subset, "whole")[0]

        def select(items):
            return [a for a, k in zip(items, keep, strict=True) if k]

        weights = {
            k: select(x) for k, x in designs.items() if k == "blind" or subset == "all"
        }
        results[subset] = letters.run(
            rows, select(strides), weights, target, subset == "all"
        )
    rec = dict(
        protocol=PIN,
        inputs=proof,
        tag=tag,
        source=source,
        destination=destination,
        omit_small=omit,
        program=sha256_file(__file__),
        technique={
            m.__name__: sha256_file(m.__file__)
            for m in [
                letters,
                three_report,
                direct_orders,
                keyfree,
                binary_report,
                binary_law,
                three_draws,
            ]
        },
        results=results,
    )
    label = tag.replace("mmlu_all", "mmlu_rest") if omit else tag
    f = REPORT / "letters" / (source + "-" + destination) / (label + ".json")
    if not check and not f.exists():
        save_json(f, rec)
    assert load_json(f) == rec
    print("verified", tag, source, destination, omit, flush=True)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("tags", nargs="+")
    a.add_argument("--source", default="answer_order")
    a.add_argument("--destination", default="answer_order")
    a.add_argument("--omit", action="store_true")
    a.add_argument("--check", action="store_true")
    arguments = vars(a.parse_args())
    for name in arguments.pop("tags"):
        run(name, **arguments)
