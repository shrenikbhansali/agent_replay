"""Reproduce the full historical panel before grading new Spider or BIRD runs."""

import os
import sys
import sqlite3
from tiebench import load_json, save_json, sha256_file, hx
from . import ARCHIVE, REPORT
from .published import SIZES, PATH, archive


def reference():
    sys.path.insert(0, str(ARCHIVE / "src"))
    import native1209 as e
    import sqlite_clock1209 as clock

    assert e.ROOT == ARCHIVE
    e.cpu()
    e.gate()
    e.checkfiles()
    audit = load_json(PATH / "clock_audit.json")
    assert clock.EPOCH == audit["clock"] and sqlite3.sqlite_version == audit["version"]
    return e, clock, audit


def main():
    e, clock, audit = reference()
    rows = {}
    with clock.frozen():
        for t in SIZES:
            _, answers, grade, digests = archive(t)
            responses = {
                m: [q if q != "[no complete query]" else None for q in arr]
                for m, arr in answers.items()
            }
            new = e.grade(t, responses)
            assert new == grade and hx(new) == audit["record"][t]["digest"]
            rows[t] = dict(
                inputs=digests,
                grades=hx(new),
                n=sum(len(v) for v in new.values()),
                date_sensitive=sum(audit["record"][t]["time_sensitive"]),
            )
            print("verified", t, rows[t]["n"])
    save_json(
        REPORT / "published_regrade.json",
        dict(
            verified=True,
            archive=sha256_file(PATH / "clock_audit.json"),
            clock=clock.EPOCH,
            executor=sha256_file(e.__file__),
            version=sqlite3.sqlite_version,
            record=rows,
            job=os.environ.get("SLURM_JOB_ID"),
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    main()
