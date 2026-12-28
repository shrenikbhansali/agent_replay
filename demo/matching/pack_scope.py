"""Pack the anonymous integer tables, proofs, file-audit tool and separate checks."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

HERE = Path(__file__).resolve().parent


def members(folder):
    data = {
        name + ".py": (HERE / (name + ".py")).read_bytes()
        for name in (
            "balanced_files",
            "score_columns",
            "verify_majority",
            "single_switch",
            "coin_scope",
            "file_audit",
            "check_panels",
            "design_check",
            "public_gpqa",
            "second_probability",
            "test_design",
            "test_majority",
            "ifeval_corner",
            "limited_draw",
            "limited_run",
            "test_limited",
            "file_rates",
            "rounding",
            "round_run",
            "test_rounding",
            "binary_law",
            "test_frozen",
            "frozen_coin",
            "forms",
            "form_run",
            "test_forms",
            "question_law",
            "question_run",
            "test_question",
            "audit_question",
            "tight",
            "tight_run",
            "test_tight",
            "test_cert",
            "paired_check",
            "test_paired",
            "paired_orders",
            "margin_transfer",
            "test_margin_transfer",
            "audit_loss",
            "audit_range",
            "loss_range",
        )
    }
    for name, p in data.items():
        compile(p, name, "exec")
    data["requirements.txt"] = b"numpy>=1.24\nscipy>=1.10\n"
    data["product.json"] = (HERE / "product.json").read_bytes()
    base = HERE.parent.parent
    study = base / "results/v4/matching"
    data["loss_counts.json"] = (study / "regrade/counts.json").read_bytes()
    versions = json.loads((study / "coin/aligned.json").read_bytes())
    keys = {k: v["source"]["key"] for k, v in versions.items()}
    assert set(keys) == {"gpqa", "ifeval"} and all(len(s) == 64 for s in keys.values())
    data["option_keys.json"] = (json.dumps(keys, sort_keys=True) + "\n").encode()
    groups = {}
    for task in ("gpqa", "ifeval", "mmlu_pro", "math", "mbpp_plus"):
        with np.load(
            base / ".bench/oral/ppe" / (task + ".npz"), allow_pickle=False
        ) as x:
            h = x["groups"]
            assert (
                h.ndim == 1
                and h.shape == ((507 if task == "mbpp_plus" else 512),)
                and h.dtype.kind in "iu"
            )
            assert min(h) >= 0 and max(h) < 512
            groups[task] = h.tolist()
    assert len(set(groups["gpqa"])) == 303
    data["questions.json"] = (json.dumps(groups, sort_keys=True) + "\n").encode()
    data["example.json"] = (
        (HERE / "SCOPE.md").read_text().split("~~~json\n")[1].split("~~~")[0].encode()
    )
    json.loads(data["example.json"])
    data["README.md"] = (HERE / "SCOPE.md").read_bytes()
    data["panels.json"] = (folder / "panels.json").read_bytes()
    header = json.loads(data["panels.json"])
    assert len(header) == 23
    for key in [*header, "positions"]:
        b = (folder / (key + ".npz")).read_bytes()
        if key != "positions":
            assert sha256(b).hexdigest() == header[key]["sha"]
        with np.load(BytesIO(b), allow_pickle=False) as x:
            names = set(x.files)
            if key == "positions":
                assert names == {"original", "joint"}
            else:
                assert names == {"sizes", "index", "options"} | set(
                    header[key].get("rules", {})
                )
            # Only small integer credit arrays, indices, lengths and quotas.
            for name in x:
                v = x[name]
                assert v.ndim <= 2 and v.dtype.kind in "iu" and v.dtype.itemsize <= 2
                assert int(v.min()) >= -1 and int(v.max()) <= 15120
                if name in ("options", "original", "joint"):
                    assert 0 <= v.min() and v.max() <= 20
        data[key + ".npz"] = b
    data["SHA256SUMS"] = "".join(
        f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(data.items())
    ).encode()
    return data


def build(folder, dest):
    prov = (HERE.parent.parent / "reviews/v4/matching/codex-coin.md").read_text()
    assert (
        prov.split("```python\n")[1].split("```")[0]
        == (HERE / "second_probability.py").read_text()
    )
    with ZipFile(dest, "w") as pack:
        for k, p in sorted(members(folder).items()):
            assert Path(k).name == k
            assert not any(
                s in p
                for s in (
                    b"/storage/",
                    b"/home/",
                    b"git@",
                    b"agent_replay",
                    b"research-acl-",
                    b"/scratch/",
                    b"/tmp/",
                )
            )
            header = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
            header.external_attr = 0o100644 << 16
            pack.writestr(header, p, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(sha256(Path(dest).read_bytes()).hexdigest())


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
