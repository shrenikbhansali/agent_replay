"""Offline packet for a single-file replay and independent checking from anonymized counts."""

from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "results/v4/order_hist"
ARTIFACT = ROOT / "paper/shuffle/audit.zip"


def assemble(names):
    files = {"README.md": (HERE / "ORDERS.md").read_bytes()}
    for x in (
        "direct_orders",
        "order_check",
        "two_rechecks",
        "recheck_power",
        "partial_power",
    ):
        files[x + ".py"] = (HERE / (x + ".py")).read_bytes()
    for k in names:
        assert k.removesuffix(".json") == k and k.replace("_", "").isalnum()
        f = k + ".json"
        proof = json.loads((SOURCE / "receipts" / f).read_bytes())
        raw = (SOURCE / f).read_bytes()
        assert proof["archive"] == sha256(raw).hexdigest()
        assert proof["audit"] == sha256(files["order_check.py"]).hexdigest()
        assert proof["arithmetic"] == sha256(files["direct_orders.py"]).hexdigest()
        files[f] = raw
    index = {k: sha256(v).hexdigest() for k, v in files.items()}
    files["index.json"] = (json.dumps(index, sort_keys=True, indent=2) + "\n").encode()
    return files


def build(names, dest=ARTIFACT):
    with ZipFile(dest, "w") as ar:
        for f, data in sorted(assemble(names).items()):
            assert Path(f).name == f
            assert all(
                x not in data
                for x in (
                    b"/storage/",
                    b"/home/",
                    b"research-acl-",
                    b"agent_replay",
                    b"/scratch/",
                    b"/tmp/",
                    b"git@",
                )
            )
            entry = ZipInfo(f, (1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            ar.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(dest.name, sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Pass the list of histogram stems to release.")
    build(sys.argv[1:])
