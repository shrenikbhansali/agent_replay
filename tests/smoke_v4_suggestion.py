"""ICE CPU smoke test. Reconstruct student and wording inputs, inject no model outputs."""

from v4 import suggestion_data as d, suggestion_report as report
from v4 import advice_language as language
from v4 import suggestion_stats as stats
from tiebench import hx, assert_privacy_clean


def readers():
    for reader in d.READERS:
        d.prepare(reader, verify=True)
        tr, ev, ref, conflicts, chosen = report.context(reader)
        for seed in d.SEEDS:
            for arm in d.TIES:
                _, cfg = report.run.station(reader, "tie", arm, seed, ref)
                rows, proof = report.run.assignment(tr, "tie", arm, seed)
                assert proof == cfg["proof"] and hx(rows) == proof["contract"]
                for left, right in zip(rows[::2], rows[1::2], strict=True):
                    assert left[0] != right[0] and left[1] != right[1]
                    if arm.startswith("shared"):
                        j, other, strength = left[2]
                        assert left[1][:j] == right[1][:j]
                        assert other == right[1][j] != left[1][j]
                        assert right[2] == [j, left[1][j], strength] and strength == 1
                    else:
                        assert left[2] is right[2] is None
        fake = {uid: dict(raw="", ended=False) for uid, tokens in ev}
        scores = stats.grade(fake, conflicts, chosen)
        assert_privacy_clean(stats.summary([scores]))
        print("student contracts and all prompt keys", reader, len(ev))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "students":
        readers()
    else:
        language.pack(sys.argv[1], check=True)
