"""Build and independently verify the private Study 1252 proposal bank from raw solver tokens."""
import os
from pathlib import Path
import sys

import hold1252 as h
import panel1252 as p
from bxproof import freeze, load, sha, tasks
from ties1219 import a, c, hx, l


def seal_bank(tags):
    p.e.cpu()
    inv = p.inventory()
    worker = h.engine("draft")
    details, raw_proposals, summary = {}, {}, {}
    for task in tasks(tags, "hold1252"):
        if task["args"][2] != "draft":
            continue
        model, _, _ = h.parse_draft(task["args"])
        assert model not in details
        info, meta, grades = worker.verified(task)
        node = h.OUT/task["job"]
        a.setup(model)
        tk = l.c.get_tokenizer(model)
        size = len(tk)
        details[model] = {k: meta[k] for k in ("tag", "job", "verifier", "check", "device", "weights", "scores")}
        details[model]["population"] = info["population"]
        details[model]["metrics"] = info["metrics"]
        for env in h.DOMAINS:
            n = p.N[env]
            pop = info["population"][env]
            keep = h.enroll_draft(env, tk)[0] if pop["eligible"] != n else list(range(n))
            assert hx(keep) == pop["retained"] and len(keep) == pop["eligible"]
            key = env+"_none"
            tokens = a.read(node/(key+".jsonl.gz"))
            metric = info["metrics"][key]
            assert len(tokens) == len(keep) == metric["n"] and sum(map(len, tokens)) == metric["out"]
            texts, cut, lengths = [None]*n, [0]*n, [0]*n
            for i, y in zip(keep, tokens, strict=True):
                texts[i] = a.parse(tk, y, size)
                cut[i], lengths[i] = int(y[-1] != tk.eos_token_id), len(y)
            assert hx(texts) == metric["complete"]
            items = grades[env]["none"]
            assert len(items) == n
            ref_panel = inv["panels"][env]
            flags = {k: [] for k in ("correct", "strict", "valid", "missing", "truncated", "tokens", "status")}
            offers = []
            for i, item in enumerate(items):
                scorable = bool(ref_panel["scorable"][i])
                assert item["scorable"] == scorable
                if scorable:
                    assert item["empty"] == (not bool(ref_panel["nonempty"][i]))
                else:
                    assert not item["empty"] and not bool(ref_panel["nonempty"][i])
                missing = int(not texts[i])
                if missing:
                    assert not item["success"] and not item["valid"]
                offers.append(texts[i] if texts[i] else c.MISSING)
                flags["correct"].append(int(item["success"]))
                flags["strict"].append(int(item["strict"]))
                flags["valid"].append(int(item["valid"]))
                flags["missing"].append(missing)
                flags["truncated"].append(cut[i])
                flags["tokens"].append(lengths[i])
                flags["status"].append(item["status"])
            raw_proposals.setdefault(env, {})[model] = offers
            summary.setdefault(env, {})[model] = flags
    assert tuple(sorted(details)) == h.MODELS
    panels = {}
    for env in h.DOMAINS:
        ref_panel = inv["panels"][env]
        n = p.N[env]
        po, pq = summary[env]["o37"], summary[env]["qwen3"]
        both_present = [int(not (po["missing"][i] or pq["missing"][i])) for i in range(n)]
        both_valid = [int(po["valid"][i] and pq["valid"][i]) for i in range(n)]
        sole_o = [int(both_present[i] and po["correct"][i] == 1 and pq["correct"][i] == 0) for i in range(n)]
        sole_q = [int(both_present[i] and po["correct"][i] == 0 and pq["correct"][i] == 1) for i in range(n)]
        conflict = [int(sole_o[i] or sole_q[i]) for i in range(n)]
        counts = dict(
            n=n,
            o37_correct=sum(po["correct"]),
            qwen3_correct=sum(pq["correct"]),
            o37_valid=sum(po["valid"]),
            qwen3_valid=sum(pq["valid"]),
            o37_missing=sum(po["missing"]),
            qwen3_missing=sum(pq["missing"]),
            both_correct=sum(po["correct"][i] and pq["correct"][i] for i in range(n)),
            neither_correct=sum((not po["correct"][i]) and (not pq["correct"][i]) for i in range(n)),
            both_present=sum(both_present),
            conflicts=sum(conflict),
            o37_only=sum(sole_o),
            qwen3_only=sum(sole_q),
            executable_conflicts=sum(conflict[i] and both_valid[i] for i in range(n)),
            nonempty_conflicts=sum(conflict[i] and ref_panel["nonempty"][i] for i in range(n)),
            unique_domain_conflicts=sum(conflict[i] and ref_panel["unique_domain"][i] for i in range(n)),
            clean_conflicts=sum(conflict[i] and ref_panel["clean"][i] for i in range(n)),
            identical_proposals=sum(raw_proposals[env]["o37"][i] == raw_proposals[env]["qwen3"][i] for i in range(n)),
        )
        panels[env] = dict(counts=counts, proposals=summary[env], proposals_hash=hx(raw_proposals[env]),
                           o37_accuracy=100.0*counts["o37_correct"]/n,
                           qwen3_accuracy=100.0*counts["qwen3_correct"]/n,
                           solver_gap=100.0*(counts["qwen3_correct"]-counts["o37_correct"])/n)
        print("bank", env, counts, flush=True)
    if h.BANK.exists():
        assert load(h.BANK) == raw_proposals
    else:
        freeze(h.BANK, raw_proposals)
    sources = {**h.pins("draft"), p.e.localpath(Path(__file__)): sha(Path(__file__))}
    record = dict(tags=list(tags), inventory=sha(p.INDEX), enrolled=sha(p.CHECK),
                  bank=sha(h.BANK), details=details, panels=panels, sources=sources)
    job = os.environ["SLURM_JOB_ID"]
    if h.BANK_RECEIPT.exists():
        prev = load(h.BANK_RECEIPT)
        assert prev.pop("job") != job and prev == record
        freeze(h.BANK_CHECK, dict(job=job, receipt=sha(h.BANK_RECEIPT), bank=sha(h.BANK),
                                  inventory=sha(p.INDEX), enrolled=sha(p.CHECK)))
    else:
        freeze(h.BANK_RECEIPT, dict(job=job, **record))


if __name__ == "__main__":
    os.umask(0o077)
    seal_bank(sys.argv[1:])
