"""Independent reconstruction, paired analysis tests and tokenizer dry runs."""
import os
import sqlite3
import subprocess
import sys

import panels1214 as u
import report1214 as report
from bxproof import ROOT, load
from trace499 import hx

if __name__ == "__main__":
    os.umask(0o077)
    if not u.PROOF.exists():
        u.collect()
    report.test()
    previous = load(u.e.OUT / "visible.json")
    prior = load(report.p.OUT / "two.json")
    for panel, env in u.PANELS.items():
        rows = u.records(panel)
        selected = [x["status"] == "eligible" for x in rows]
        group, keys, stamp = report.native.subgroup(env, panel)
        assert list(x["key"] for x in rows) == keys
        assert hx([x["key"] for x in rows]) == load(u.PROOF)["data"][panel]["keys"]
        print(panel, len(rows), sum(selected), len(set(group["groups"])), flush=True)
        group["eligible"] = selected
        for job, v in previous["runs"].items():
            if v["args"][1] != panel:
                continue
            for view in report.VIEWS:
                original = u.d.b.b.readrows(u.e.OUT / job / (view + ".jsonl.gz"))
                assert [z["steps"][0]["before"] for z in original] == [z["start"] for z in rows]
        for job, run in prior["runs"].items():
            if run["args"][0] != env:
                continue
            args = [panel, run["tag"], job]
            _, m, seed, _, src = report.w.origin(args)
            assert seed == run["seed"]
            with report.d.configuration(env, m):
                assert report.w.pins(args, src)
        for model in ("o37", "qwen3"):
            subprocess.run([sys.executable, str(ROOT / "src/transfer1214.py"), "test", panel, model], check=True)
    print("Verified all starts, source weights, paired calculations and prompt templates.", flush=True)
