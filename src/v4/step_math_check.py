"""Write a numerical receipt for the frozen step comparison, then verify it again.

The scoring module's file hash is part of all the inference receipts. Its existing
schema calls one SHA-256 value 'responses'. Only that field, recomputed from the
exact private log, is allowed in a math receipt alongside normal public fields.
"""

from unittest.mock import patch
from pathlib import Path
import re
from tiebench import assert_privacy_clean, save_json, sha256_file
from . import step_eval as frozen


def checked_writer(dst, proof, **kwargs):
    path = Path(dst)
    base = frozen.c.OUT / "checks"
    if path.parent != base:
        # Existing private integer arrays live next to the frozen generations.
        assert path.name == "rates.json"
        assert path.parent.parent == frozen.c.LOCAL / "heldout"
        return save_json(path, proof)
    assert not kwargs and path.suffix == ".json" and path.stem.startswith("math_")
    assert set(proof) == {
        "config",
        "source",
        "responses",
        "cases",
        "n",
        "job",
        "grade",
        "program",
    }
    assert re.fullmatch("[0-9]+", proof["job"])
    folder = frozen.c.LOCAL / "heldout" / path.stem
    file_hash = sha256_file(folder / (proof["job"] + ".json.gz"))
    assert proof["responses"] == file_hash and re.fullmatch("[a-f0-9]{64}", file_hash)
    public = {k: v for k, v in proof.items() if k != "responses"}
    assert_privacy_clean(public)
    return save_json(path, dict(public, responses=file_hash), privacy_check=False)


if __name__ == "__main__":
    args = frozen.c.arguments().parse_args()
    assert args.mode == "math"
    with patch.object(frozen, "save_json", checked_writer):
        frozen.verify(**vars(args))
    frozen.verify(**vars(args))
