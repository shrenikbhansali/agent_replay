"""Rebuild the original inputs and verify all 79 archived fits before filling the grid."""

import os
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

from tiebench import load_json, save_json, sha256_file
from . import prefix_link as d
from . import ROOT, RUN, REPORT


def verify():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    spec = spec_from_file_location("curve", ROOT / "jobs/v4_award_curve.py")
    c = module_from_spec(spec)
    spec.loader.exec_module(c)
    assert c.SEEDS == d.SEEDS and c.PANELS == d.SPLITS and c.FAMILIES == d.READERS
    past = {}
    missing = []
    roster = {}
    for m, f, seed in product(c.PANELS, c.FAMILIES, c.SEEDS):
        entry = d.enrollment(m, f, seed)
        assert entry.exists()
        d.enroll(m, f, seed)
        roster[entry.name] = sha256_file(entry)
        for arm in d.ARMS:
            folder, cfg = d.station(m, f, arm, seed)
            if not c.archived(m, f, arm, seed):
                assert not (folder / "complete.json").exists()
                missing.append(folder.name)
                continue
            proof = load_json(folder / "checked.json")
            receipt = load_json(folder / "complete.json")
            assert proof["verified"] and proof["verifier"] != receipt["job"]
            assert proof["job"] == receipt["job"]
            assert receipt["config"] == cfg == proof["config"]
            assert proof["manifest"] == sha256_file(folder / "complete.json")
            assert proof["grades"] == sha256_file(folder / "grades.json")
            assert proof["text_hash"] == sha256_file(folder / "solutions.json")
            assert receipt["train"]["contract"] == load_json(entry)["arms"][arm]
            assert receipt["design"] == sha256_file(d.__file__)
            assert receipt["program"] == sha256_file(d.nr.__file__)
            assert receipt["runtime"] == sha256_file(ROOT / "src/v4/crossover.py")
            assert proof == load_json(REPORT / d.REPORT_KEY / "checks" / (folder.name + ".json"))
            assert len(receipt["files"]) == len(d.VIEWS) * len(d.SPLITS[m])
            for stem, digest in receipt["files"].items():
                path = folder / ("run_" + receipt["job"]) / (stem + ".json")
                assert sha256_file(path) == digest
            past[folder.name] = sha256_file(folder / "checked.json")
    assert len(past) == 79 and len(missing) == 41
    record = dict(
        prior=past,
        missing=sorted(missing),
        inputs=roster,
        plan=d.PLAN,
        program=sha256_file(Path(__file__)),
        dispatch=sha256_file(Path(c.__file__)),
        job=os.environ["SLURM_JOB_ID"],
    )
    save_json(RUN / "award/curve/input.json", record)
    print("verified", len(past), "missing", len(missing))


if __name__ == "__main__":
    verify()
