"""Standalone pilot competence check for the two unadapted models only."""

from tiebench import hx, save_json, sha256_file
from . import signed_table_report as audit, signed_tables as t


def check():
    items, manifest = t.cohort()
    result = dict(
        cohort=hx(manifest),
        grader=sha256_file(audit.__file__),
        program=sha256_file(__file__),
        parser=sha256_file(t.d.path_check.__file__),
    )
    for r in t.d.READERS:
        ev, meta = t.bank(r)
        assert all(meta[k] == v for k, v in manifest.items())
        tok = t.d.p.tokenizers([r])[r]
        assert ev == [[u, t.d.td.v.encode(tok, r, msg)] for u, msg in t.prompts(items)]
        out, stamp = audit.collect(r, "base", "base", 0, ev, meta, None)
        result[r] = dict(receipt=stamp)
        for key, pair in audit.groups(items).items():
            values = {
                fmt: audit.s.stats.table(out, subset, audit.score)
                for fmt, subset in pair.items()
            }
            result[r][key] = audit.s.means(values, False)
            print(r, key, result[r][key]["macro"])
    save_json(t.PUBLIC.parent / "table_baselines.json", result)


if __name__ == "__main__":
    check()
