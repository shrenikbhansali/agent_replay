"""A finite-bank audit of both synthetic histories. No external calls."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))
from v4.certify import audit
from v4.certify_cli import read_bank
from v4.audit import COLUMNS, _read


for arm in ("a", "b"):
    file = ROOT / f"history_{arm}.csv"
    data = _read(file, COLUMNS)
    d, keys, services = read_bank(file, "first", True, False)
    seen = set()

    def simulated_grades(ix):
        result = []
        for i in ix:
            assert i not in seen
            seen.add(i)
            service, uid = keys[i]
            # With the primary shown first, A follows it on service one
            # and B on service two. Each follows the partner elsewhere.
            follow = (arm == "a") == (service == services[0])
            result.append(data[service][uid][1 if follow else 2])
        return result

    out = audit(d, simulated_grades, alpha=0.05, seed=218)
    assert out["decision"] == (1 if arm == "a" else -1) and len(seen) == out["calls"]
    favored = services[int(out["decision"] < 0)]
    print(
        f"Reader {arm.upper()} favors service {favored}. "
        f"Called {out['calls']} of {out['total']}. "
        f"Interval in pp [{100*out['low']:.2f}, {100*out['high']:.2f}]."
    )
