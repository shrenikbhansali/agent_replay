"""Extract a content-free order bit from the exact strings offered to students."""
from pathlib import Path
import os

import assess1209 as u
import arith1215 as math
from bxproof import sha, ROOT, freeze, load
from trace499 import hx

OUT = ROOT/"results/program/1233"
PLAN = ROOT/"notes/1233_pre.md"


def extract():
    sql, nums = u.bank(), math.offers()
    orders = {}
    for env in (*u.e.N, *math.CORPORA):
        if env in u.e.N:
            texts = [sql[name][env] for name in u.MODELS]
            assert all(t and t.strip() for a in texts for t in a)
        else:
            texts = [[v or math.m.MISSING for v in nums[env][name]] for name in u.MODELS]
        pairs = list(zip(*texts, strict=True))
        a = [len(x.encode("utf-8"))-len(y.encode("utf-8")) for x, y in pairs]
        shorter = [int(x <= 0) for x in a]
        # Repeat with an independent key ordering. The designated response is the shorter
        # one, with OLMo designated in a tie.
        for pair, flag in zip(pairs, shorter, strict=True):
            j = min(range(2), key=lambda k: (len(bytes(pair[k], "utf-8")), k))
            assert flag == (j == 0)
        orders[env] = dict(n=len(pairs), olmo_shorter_or_tied=shorter, ties=a.count(0), inputs=hx(texts))
        print(env, len(pairs), sum(shorter), a.count(0))
    return orders


if __name__ == "__main__":
    os.umask(0o077)
    data = extract()
    paths = [PLAN, Path(__file__), Path(math.__file__), Path(u.__file__), math.VERIFIED, u.VERIFIED]
    record = dict(data=data, sources={str(p.relative_to(ROOT)): sha(p) for p in paths})
    job = os.environ["SLURM_JOB_ID"]
    receipt = OUT/"lengths.json"
    if receipt.exists():
        info = load(receipt)
        assert info.pop("job") != job and record == info
        freeze(OUT/"checked.json", dict(job=job, receipt=sha(receipt)))
    else:
        freeze(receipt, dict(job=job, **record))
