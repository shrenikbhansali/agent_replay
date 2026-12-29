"""Extract the input, filter, grading and training schedule functions used in both follow-ups."""

from pathlib import Path
from sources import pick, changed

HERE = Path(__file__).resolve().parent


def extra():
    data = pick("practice_data", "collect")
    enrich = (
        "def enrich(blocks,child,tok,questions):\n"
        + data[data.index("    rows = {") : data.index("    return out, r,")]
        + "    return out\n"
    )
    obtain = pick("practice_data", "evaluation")
    compact = (
        obtain[: obtain.index("    final = {")]
        + """    final={}
    tok=d.tokenizer(child)
    for t,i,q,answer,(left,x),(right,y) in d.roster("o37","test"):
        if d.conflict(q,answer,x,y):
            for j,(a,b) in enumerate(((left,right),(right,left))):
                final[f"o37:{i}:only{j}"]=d.p.v.encode(tok,child,d.p.display(q,a,b,"only"))
"""
        + obtain[obtain.index("    inputs = []") :]
    )
    unfiltered = pick("logged_data", "roster")
    population = (
        """def roster():
    grid,_=p.census(p.tokenizers(p.READERS))
    first={r[0] for r in grid}
    assert len(first)==2048
"""
        + unfiltered[
            unfiltered.index("    qs = src.b.cases") : unfiltered.index(
                "    stamp = load_json"
            )
        ]
        + """    return rows,dict(totals)
"""
    )
    port = [
        """from collections import Counter
from types import SimpleNamespace
import relay_design as d
from fit_core import hx
p=d.p
src=SimpleNamespace(b=d.b,read=d.read,ARMS=d.ARMS,tokenizer=d.tokenizer)
ct=d
bank=d
""",
        pick("practice_data", "MODES ARMS parts schedule compare"),
        enrich,
        compact,
        pick("practice_scores", "score").replace("prev.d.path_check", "d.path_check"),
        pick("logged_data", "KINDS SEEDS SIDES STOCK toss"),
        population,
        changed(
            pick("logged_data", "encoded"),
            (
                "    tok = src.tokenizer(m)",
                """    tok = src.tokenizer(m)
    if m=="ms24":
        call='strftime_now("%Y-%m-%d")'
        assert tok.chat_template.count(call)==1
        tok.chat_template=tok.chat_template.replace(call,'"2026-12-29"')""",
            ),
        ),
        pick("logged_bank", "filter_logs tally").replace("d.KINDS", "KINDS"),
        changed(
            pick("logged_bank", "schedule"),
            ("def schedule(", "def once_schedule("),
            ("d.SIDES.index", "SIDES.index"),
        ),
        pick("logged_scores", "single")
        .replace("g.single", "d.single")
        .replace("d.d.path_check", "d.path_check"),
    ]
    body = "\n\n".join(s.strip() for s in port) + "\n"
    methods = (
        """import math, time, random
import numpy as np
from fit_core import weights
\n"""
        + pick("practice_fit", "expanded")
        + "\n"
    )
    files = {
        "student_design.py": body.encode(),
        "extra_batch.py": methods.encode(),
        "students.py": (HERE / "students.py").read_bytes(),
    }
    for k, raw in files.items():
        compile(raw, k, "exec")
    return files
