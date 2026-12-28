"""Paper-level accounting from integer probability bounds and public receipts.
Use audit.zip to independently recompute the main probabilities from histograms.
"""

from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
import json
import zipfile

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[1] / "results" / "v4"
USED = {}
BASE = "answer_order-answer_order"
TASKS = ("arc", "openbook", "mmlu", "csqa")
N = (1172, 500, 1425, 1221)
LABEL = dict(
    arc="ARC-C",
    openbook="OpenBook",
    mmlu="MMLU-B",
    csqa="CSQA",
    mmlu_all="MMLU",
    mmlu_rest="MMLU-R",
    easy="ARC-E",
    sciq="SciQ",
    race="RACE",
    hellaswag="HellaSwag",
)
MODEL = (
    "OLMo 3 7B",
    "Qwen3 8B",
    "Qwen3 14B",
    "Mistral Small 24B",
    "Granite 3.3 8B",
    "OLMo 3.1 32B",
    "Qwen2.5 7B",
    "Qwen2.5 14B",
    "Phi-4 14B",
    "Gemma 4 12B",
)
IDS = "o37 qwen3 q314 ms24 gr8 o332 q257 q2514 phi14 gemma412".split()
FIELDS = ("six", "ten")
TAGS = tuple(f"{t}_{w}" for w in FIELDS for t in TASKS)
D = 10**15
W = 10**12
B = 3


def digest(p):
    USED[str(p.relative_to(HERE.parents[1]))] = sha256(p.read_bytes()).hexdigest()


def read(name):
    p = RESULT / (name + ".json")
    digest(p)
    return json.loads(p.read_bytes())


def get(tag, sub="all", which=BASE, method="keyfree"):
    return read(f"{method}/{which}/{tag}_{sub}")


def table(tag, sub="all", which=BASE):
    return get(tag, sub, which)["answer"]


def target(a, number=B):
    return a["laws"][str(number)]


def chance(a, k=0, method="frequency", number=B):
    return target(a, number)["results"][method]["tests"][k]["all"]


def power(tag, which=BASE):
    return read(f"rechecks/{which}/{tag}")["power"]


def passed(m):
    return bool(
        m["leader_unique"]
        and m["strictly_higher"] > 0
        and m["independent"][0][1] < D // 10
        and m["results"]["frequency"]["tests"][0]["all"][0] > D // 2
    )


def verify():
    archive = HERE / "audit.zip"
    digest(archive)
    counts = {s: 0 for s in ("all", "unflagged", "clean")}
    with zipfile.ZipFile(archive) as z:
        for tag in TAGS:
            t, w = tag.rsplit("_", 1)
            size = dict(six=6, ten=10)[w]
            hist = read(f"order_hist/{tag}")
            receipt = read(f"order_hist/receipts/{tag}")
            assert (
                z.read(tag + ".json")
                == (RESULT / "order_hist" / (tag + ".json")).read_bytes()
            )
            assert hist["roster"] == IDS[:size] and hist["target"] == B
            a = table(tag)
            n = a["questions"]["n"]
            assert n == N[TASKS.index(t)] and n == sum(row[0] for row in hist["groups"])
            assert a["target"] == B and len(a["laws"]) == size
            assert table(f"{t}_ten")["means"][:size] == a["means"]
            assert table(f"{t}_ten")["native"][:size] == a["native"]
            for sub in counts:
                q = table(tag, sub)
                m = target(q)
                expected = hist["expected"][sub]
                for k in ("independent", "means"):
                    assert expected[k] == (m[k] if k == "independent" else q[k])
                assert expected["n"] == q["questions"]["n"]
                assert expected["coin"] == [chance(q, k) for k in range(3)]
                assert passed(m) == m["test"] == receipt["answers"][sub]["passes"]
                counts[sub] += int(m["test"])
                for j in map(int, q["laws"]):
                    y = target(q, j)
                    assert F(y["deficit"]) == F(q["means"][y["rival"]]) - F(
                        q["means"][j]
                    )
                    assert y["shared"] is None or y["shared"]["mean"] == q["means"]
                    assert passed(y) == y["test"]
                    for rule in y["results"].values():
                        for r in rule["high"]["mean"]:
                            assert (
                                2 * F(rule["high"]["mean"][r])
                                + F(rule["low"]["mean"][r])
                            ) / 3 == F(q["means"][j]) - F(q["means"][int(r)])
                        for i, e in enumerate(rule["tests"]):
                            assert (
                                e["k"]
                                == (
                                    1,
                                    (expected["n"] + 99) // 100,
                                    (expected["n"] + 49) // 50,
                                )[i]
                            )
                            assert 0 <= e["all"][0] <= e["all"][1] <= D
            m = target(a)
            three = target(get(tag, method="three_draws/three")["results"])
            assert not three["test"] and three["independent"] == m["independent"]
            block = read(f"blocks/{BASE}/{tag}")["results"]["rules"]["frequency"]
            assert block["1"] == m["independent"]
            assert block["full_conditional"] == [chance(a, i) for i in range(3)]
            tr = read(f"order_ties/answer_order/{tag}")["report"]
            baseline = tr["policies"]["first"]
            assert (
                baseline["means"] == a["means"]
                and baseline["independent"] == m["independent"]
            )
            assert (
                baseline["recomputed"]
                == block["full_conditional"]
                == baseline["frozen"]
            )
            cc = tr["certificates"]
            assert cc["independent_cap"][0] >= m["independent"][0][1]
            assert (
                cc["recomputed_floor"][0] <= chance(a)[0]
                and cc["frozen_floor"][0] <= chance(a)[0]
            )
            if w == "six":
                p = power(tag)["ms24"]
                assert p["independent"]["single"][1] <= W // 20
                assert p["frequency"]["roster"][1] <= p["frequency"]["single"][1]
                for h in p.values():
                    for lo, hi in h.values():
                        assert 0 <= lo <= hi <= W and hi - lo < 10**6
    assert counts["all"] == 6 and counts["clean"] == 1
    return counts


if __name__ == "__main__":
    print(verify(), len(USED), "source digests checked")
