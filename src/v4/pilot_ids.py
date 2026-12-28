"""Verify the fixed question split without using any model measurements."""

from hashlib import sha256
from tiebench import sha256_file, load_json, hx
from . import REPORT, ROOT, order_bench as base

STUDY = "a8b18e66916c0bc5316f6f4c410f476e53736aea165823480879a9793e51ee8d"
REF = "63a7061cfa1a164df380bfcf5d9f0aaa3d57fb00e88d77c79b9551d8aa197b94"
IDS = REPORT / "pilot/partition.json"


def check():
    assert sha256_file(ROOT / "prereg/v4_pilot_audit.md") == STUDY
    assert sha256_file(ROOT / "prereg/v4_reference_model.md") == REF


def main():
    check()
    inv = load_json(base.INVENTORY)
    rec = {}
    for task in base.SETS:
        z, s, _ = base.read(task)
        for full in [False, True] if task == "mmlu" else [True]:
            tag = task if not full or task != "mmlu" else "mmlu_all"
            ids = list(range(len(z))) if full else base.use(task, "core", s, len(z))
            orig = (
                inv["data"][task]["total"]
                if full
                else inv["sets"]["core"]["per_task"][task]
            )
            assert orig == base.details([(task, i, z[i]) for i in ids])
            keys = [
                sha256(("pilot-20261228/" + task + "/" + str(i)).encode()).hexdigest()
                for i in ids
            ]
            assert len(keys) == len(set(keys))
            cut = sorted(keys)[len(ids) // 5]
            pilot = [k < cut for k in keys]
            rec[tag] = dict(
                n=len(ids),
                ids=hx(ids),
                mask=sha256(bytes(pilot)).hexdigest(),
                original=orig["digest"],
            )
            if not full:
                rec[tag]["indices"] = ids
    out = dict(
        partitions=rec,
        protocol=STUDY,
        reference=REF,
        implementation=sha256_file(__file__),
        source=sha256_file(base.__file__),
        inventory=sha256_file(base.INVENTORY),
    )
    base.record(IDS, out, IDS.exists())
    print("checked source identities", hx(out))


if __name__ == "__main__":
    main()
