"""Verified paired analysis and symmetric decomposition for Study 1251 first-token crossover."""
import os
from pathlib import Path
import sys

import numpy as np

import audit1250 as aud
import numeric1250 as num
import start1251 as w
from bxproof import ROOT, freeze, load, sha, tasks
from start1251 import OUT, PLAN, VIEWS, a, ar, e, g, hx, l

SEEDS = [119301, 119302, 119303]
FIELDS = num.FIELDS
METRICS = ("score", "echo", "strict", "guarded")


def decompose(bb, tt, bt, tb, sbt, stb, ob, ot):
    """Exact per-question symmetric decomposition of the replay gap."""
    replay_gap = bb-tt
    orig_gap = ob-ot
    rescue = bt-tt
    transfer = bb-tb
    shift_rescue = sbt-tt
    shift_transfer = bb-stb
    first_token = 0.5*(rescue+transfer)
    continuer = 0.5*((bb-bt)+(tb-tt))
    np.testing.assert_allclose(first_token+continuer, replay_gap, atol=1e-12)
    excess_half = first_token-0.5*replay_gap
    return dict(
        orig_base=ob, orig_fit=ot, orig_gap=orig_gap,
        bb=bb, tt=tt, bt=bt, tb=tb, sbt=sbt, stb=stb,
        replay_gap=replay_gap,
        rescue=rescue, transfer=transfer,
        shift_rescue=shift_rescue, shift_transfer=shift_transfer,
        rescue_minus_shift=bt-sbt, transfer_minus_shift=stb-tb,
        first_token=first_token, continuer=continuer,
        first_token_excess_half=excess_half,
    )


def has_digit(text):
    return any(ch.isdigit() for ch in text)


def collect(tags):
    e.cpu()
    tasks_list = list(tasks(tags, "start1251"))
    assert tasks_list, "No start1251 tasks found in tags"
    problems = ar.m.resources()[1]
    novel_masks = {ds: [aud.novel(q) for q in rows] for ds, rows in problems.items()}
    tokenizers = {}
    paired = {}
    run_meta = {}
    for task in tasks_list:
        args = task["args"]
        model, sn, role, donor_tag = args
        seed_num = 119300+int(sn)
        src, ref = w.parents(args)
        worker = w.engine(args)
        info, meta, grades = worker.verified(task)
        assert info["state"] == (ref["weights"] if role == "base" else src["equal"][1]["state"])
        if model not in tokenizers:
            a.setup(model)
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        node = OUT/task["job"]
        key = (model, seed_num)
        slot = paired.setdefault(key, {})
        assert role not in slot, (key, role)
        ds_data = {}
        for ds, rows in problems.items():
            prompts, prefixes, pop, initial = w.enroll(tk, args, src, ds)
            assert pop == info["population"][ds]
            n = len(rows)
            orig_ids = initial[role]
            orig_texts = ar.decode(tk, orig_ids)
            orig_flags = [aud.flags(q, txt, l.stopped(tk, ids), False)
                          for q, txt, ids in zip(rows, orig_texts, orig_ids, strict=True)]
            views_flags = {}
            replay_checks = {}
            for view in VIEWS:
                name = ds+"_"+view
                gz = node/(name+".jsonl.gz")
                assert sha(gz) == info["digests"][gz.name]
                ids = a.read(gz)
                assert len(ids) == n
                assert all(1 <= len(y) <= ar.CAP and y[0] == tok
                           for y, tok in zip(ids, prefixes[view], strict=True))
                texts = ar.decode(tk, ids)
                assert hx(texts) == info["metrics"][name]["responses"]
                replies = [(txt, l.stopped(tk, y), len(y)) for txt, y in zip(texts, ids, strict=True)]
                rebuilt_grades = g.math_grades(ds, range(n), replies)
                assert rebuilt_grades == grades[ds][view]
                fl = [aud.flags(q, txt, l.stopped(tk, y), False)
                      for q, txt, y in zip(rows, texts, ids, strict=True)]
                for frow, grow in zip(fl, rebuilt_grades, strict=True):
                    # score == raw_correct, strict == strict_correct, truncated == not_ended
                    assert frow[0] == grow[9] and frow[1] == grow[4] and frow[2] == grow[8]
                views_flags[view] = fl
                if view == "own":
                    replay_checks = dict(
                        byte_match=[int(x == y) for x, y in zip(texts, orig_texts, strict=True)],
                        token_match=[int(x == y) for x, y in zip(ids, orig_ids, strict=True)],
                        score_match=[int(x[0] == y[0]) for x, y in zip(fl, orig_flags, strict=True)],
                        strict_match=[int(x[1] == y[1]) for x, y in zip(fl, orig_flags, strict=True)],
                        echo_match=[int(x[3] == y[3]) for x, y in zip(fl, orig_flags, strict=True)],
                    )
            eos = tk.eos_token_id
            starts_b = [y[0] for y in initial["base"]]
            starts_t = [y[0] for y in initial["equal"]]
            dec_b = [tk.decode([t0], skip_special_tokens=False) if t0 != eos else "" for t0 in starts_b]
            dec_t = [tk.decode([t0], skip_special_tokens=False) if t0 != eos else "" for t0 in starts_t]
            q_first_tok = [tk.encode(q["question"].strip(), add_special_tokens=False)[0] for q in rows]
            token_stats = dict(
                different_start=[int(x != y) for x, y in zip(starts_b, starts_t, strict=True)],
                nonnumeric_both=[int((not has_digit(xb)) and (not has_digit(xt)))
                                 for xb, xt in zip(dec_b, dec_t, strict=True)],
                empty_base=[int(x == eos) for x in starts_b],
                empty_equal=[int(x == eos) for x in starts_t],
                q_tok_base=[int(x == qt) for x, qt in zip(starts_b, q_first_tok, strict=True)],
                q_tok_equal=[int(x == qt) for x, qt in zip(starts_t, q_first_tok, strict=True)],
                q_prefix_base=[int(bool(xb.strip()) and q["question"].lstrip().startswith(xb.lstrip()))
                               for xb, q in zip(dec_b, rows, strict=True)],
                q_prefix_equal=[int(bool(xt.strip()) and q["question"].lstrip().startswith(xt.lstrip()))
                                for xt, q in zip(dec_t, rows, strict=True)],
                shift_other_collision=[int(x == y) for x, y in zip(prefixes["shift"], prefixes["other"], strict=True)],
                shift_own_collision=[int(x == y) for x, y in zip(prefixes["shift"], prefixes["own"], strict=True)],
            )
            ds_data[ds] = dict(
                pop=pop, orig_flags=orig_flags, views_flags=views_flags,
                replay_checks=replay_checks, token_stats=token_stats,
            )
        slot[role] = dict(meta={k: meta[k] for k in ("tag", "job", "verifier", "check", "device", "weights", "scores")},
                          donor_tag=donor_tag, data=ds_data)
        run_meta[task["job"]] = dict(args=args, seed=seed_num, model=model, role=role,
                                     donor_tag=donor_tag, check=meta["check"], verifier=meta["verifier"])
        print("verified", task["job"], args, flush=True)
    # Check pairing consistency across base and equal for each (model, seed).
    for (model, seed_num), slot in sorted(paired.items()):
        assert set(slot) == {"base", "equal"}, (model, seed_num, sorted(slot))
        assert slot["base"]["donor_tag"] == slot["equal"]["donor_tag"]
        for ds in ar.CORPORA:
            pb, pt = slot["base"]["data"][ds]["pop"], slot["equal"]["data"][ds]["pop"]
            for field in ("original", "tasks", "first", "order", "donor", "seed"):
                assert pb[field] == pt[field], (model, seed_num, ds, field)
            tb, tt = slot["base"]["data"][ds]["token_stats"], slot["equal"]["data"][ds]["token_stats"]
            for field in ("different_start", "nonnumeric_both", "empty_base", "empty_equal",
                          "q_tok_base", "q_tok_equal", "q_prefix_base", "q_prefix_equal"):
                assert tb[field] == tt[field], (model, seed_num, ds, field)
    files = [Path(__file__), Path(w.__file__), Path(aud.__file__), Path(num.__file__),
             PLAN, ar.VERIFIED, w.BASE, ROOT/"src/bxproof.py"]
    sources = {e.localpath(f): sha(f) for f in files}
    return dict(sources=sources, tags=list(tags), fields=FIELDS, novel=novel_masks,
                runs=run_meta, paired=paired)


def calculate(collected, rep=10000):
    paired = collected["paired"]
    novel_masks = collected["novel"]
    by_model = {}
    for (model, seed_num), slot in sorted(paired.items()):
        by_model.setdefault(model, {})[seed_num] = slot
    results = {}
    diagnostics = {}
    decisions = {}
    seeds_by_model = {}
    for model, seed_map in sorted(by_model.items()):
        seeds = sorted(seed_map)
        assert seeds == SEEDS[:len(seeds)] and seeds
        seeds_by_model[model] = seeds
        for ds, n in num.N.items():
            novel = np.asarray(novel_masks[ds], float)
            nonnum = np.stack([np.asarray(seed_map[s]["equal"]["data"][ds]["token_stats"]["nonnumeric_both"], float)
                               for s in seeds])
            # Diagnostics (token collisions, question starts, replay agreement)
            diag_seed = {}
            for s in seeds:
                db = seed_map[s]["base"]["data"][ds]
                dt = seed_map[s]["equal"]["data"][ds]
                ts_b, ts_t = db["token_stats"], dt["token_stats"]
                rc_b, rc_t = db["replay_checks"], dt["replay_checks"]
                diag_seed[str(s)] = dict(
                    n=n,
                    different_start=int(sum(ts_t["different_start"])),
                    different_start_pct=100.0*sum(ts_t["different_start"])/n,
                    nonnumeric_both=int(sum(ts_t["nonnumeric_both"])),
                    nonnumeric_both_pct=100.0*sum(ts_t["nonnumeric_both"])/n,
                    no_input_number=int(novel.sum()),
                    empty_base=int(sum(ts_t["empty_base"])),
                    empty_equal=int(sum(ts_t["empty_equal"])),
                    q_tok_base=int(sum(ts_t["q_tok_base"])),
                    q_tok_equal=int(sum(ts_t["q_tok_equal"])),
                    q_prefix_base=int(sum(ts_t["q_prefix_base"])),
                    q_prefix_equal=int(sum(ts_t["q_prefix_equal"])),
                    shift_other_collision_on_base=int(sum(ts_b["shift_other_collision"])),
                    shift_other_collision_on_equal=int(sum(ts_t["shift_other_collision"])),
                    shift_own_collision_on_base=int(sum(ts_b["shift_own_collision"])),
                    shift_own_collision_on_equal=int(sum(ts_t["shift_own_collision"])),
                    base_own_byte_match=int(sum(rc_b["byte_match"])),
                    base_own_score_match=int(sum(rc_b["score_match"])),
                    equal_own_byte_match=int(sum(rc_t["byte_match"])),
                    equal_own_score_match=int(sum(rc_t["score_match"])),
                )
            diagnostics[f"{ds}/{model}"] = diag_seed
            metric_out = {}
            for mname in METRICS:
                col = FIELDS.index(mname)
                def arr(role, view):
                    if view == "orig":
                        return np.stack([[r[col] for r in seed_map[s][role]["data"][ds]["orig_flags"]]
                                         for s in seeds]).astype(float)
                    return np.stack([[r[col] for r in seed_map[s][role]["data"][ds]["views_flags"][view]]
                                     for s in seeds]).astype(float)
                series = decompose(
                    bb=arr("base", "own"), tt=arr("equal", "own"),
                    bt=arr("equal", "other"), tb=arr("base", "other"),
                    sbt=arr("equal", "shift"), stb=arr("base", "shift"),
                    ob=arr("base", "orig"), ot=arr("equal", "orig"),
                )
                subsets = dict(all=num.estimate(series, 1251, None, rep=rep))
                if mname in ("score", "echo", "guarded"):
                    subsets["nonnumeric"] = num.estimate(series, 1251, nonnum, rep=rep)
                    subsets["absent"] = num.estimate(series, 1251, novel, rep=rep)
                metric_out[mname] = subsets
            results[f"{ds}/{model}"] = metric_out
        if seeds == SEEDS:
            gaps = [results[f"{ds}/{model}"]["score"]["all"]["stats"]["replay_gap"]["interval"][0]
                    for ds in num.N]
            resc_all = [results[f"{ds}/{model}"]["score"]["all"]["stats"]["rescue"]["interval"][0]
                        for ds in num.N]
            resc_nn = [results[f"{ds}/{model}"]["score"]["nonnumeric"]["stats"]["rescue"]["interval"][0]
                       for ds in num.N]
            xfer_all = [results[f"{ds}/{model}"]["score"]["all"]["stats"]["transfer"]["interval"][0]
                        for ds in num.N]
            maj_all = [results[f"{ds}/{model}"]["score"]["all"]["stats"]["first_token_excess_half"]["interval"][0]
                       for ds in num.N]
            sub_rescue = all(v > 20 for v in gaps) and all(v > 20 for v in resc_all) and all(v > 20 for v in resc_nn)
            decisions[model] = dict(
                substantial_rescue=sub_rescue,
                bidirectional=sub_rescue and all(v > 20 for v in xfer_all),
                first_token_majority=all(v > 0 for v in maj_all),
            )
        else:
            decisions[model] = None
    return dict(seeds=seeds_by_model, results=results, diagnostics=diagnostics, decisions=decisions)


def public_card(collected, summary):
    # Strip raw per-question strings/tokens (never stored) and keep only clean compact public aggregates + binary flags.
    compact = {}
    for (model, seed_num), slot in sorted(collected["paired"].items()):
        for role in ("base", "equal"):
            key = f"{model}/{seed_num}/{role}"
            compact[key] = dict(
                meta=slot[role]["meta"],
                donor_tag=slot[role]["donor_tag"],
                datasets={
                    ds: dict(
                        pop=slot[role]["data"][ds]["pop"],
                        replay_checks={k: int(sum(v)) for k, v in slot[role]["data"][ds]["replay_checks"].items()},
                        token_counts={k: int(sum(v)) for k, v in slot[role]["data"][ds]["token_stats"].items()},
                    )
                    for ds in ar.CORPORA
                },
            )
    return dict(
        sources=collected["sources"],
        tags=collected["tags"],
        fields=collected["fields"],
        runs=collected["runs"],
        compact=compact,
        **summary,
    )


def test():
    rng = np.random.default_rng(1251)
    bb = rng.integers(0, 2, size=(3, 40)).astype(float)
    tt = rng.integers(0, 2, size=(3, 40)).astype(float)
    bt = rng.integers(0, 2, size=(3, 40)).astype(float)
    tb = rng.integers(0, 2, size=(3, 40)).astype(float)
    d = decompose(bb, tt, bt, tb, tt, bb, bb, tt)
    np.testing.assert_allclose(d["first_token"]+d["continuer"], d["replay_gap"])
    # Pure first-token failure: Y(B,B)=1, Y(B,T)=1, Y(T,B)=0, Y(T,T)=0 -> first_token=1, continuer=0
    ones, zeros = np.ones((3, 30)), np.zeros((3, 30))
    pure = decompose(ones, zeros, ones, zeros, zeros, ones, ones, zeros)
    assert np.all(pure["replay_gap"] == 1) and np.all(pure["first_token"] == 1) and np.all(pure["continuer"] == 0)
    assert np.all(pure["first_token_excess_half"] == 0.5)
    # Pure rescue only (B robust to T's start): Y(B,B)=1, Y(B,T)=1, Y(T,B)=1, Y(T,T)=0 -> first_token=0.5, continuer=0.5
    asym = decompose(ones, zeros, ones, ones, zeros, ones, ones, zeros)
    assert np.all(asym["rescue"] == 1) and np.all(asym["transfer"] == 0)
    assert np.all(asym["first_token"] == 0.5) and np.all(asym["continuer"] == 0.5)
    assert np.all(asym["first_token_excess_half"] == 0.0)
    assert has_digit("12") and not has_digit("We") and not has_digit("")
    print("Verified symmetric decomposition, boundary cases, and nonnumeric check for 1251.")


if __name__ == "__main__":
    os.umask(0o077)
    test()
    if sys.argv[1] != "test":
        mode, version = sys.argv[1], sys.argv[2]
        tag_list = sys.argv[3:]
        collected = collect(tag_list)
        summary = calculate(collected)
        doc = public_card(collected, summary)
        for key, row in sorted(summary["results"].items()):
            s = row["score"]["all"]["stats"]
            print(key, "gap", round(s["replay_gap"]["mean"], 2),
                  "rescue", round(s["rescue"]["mean"], 2),
                  "transfer", round(s["transfer"]["mean"], 2),
                  "first_tok", round(s["first_token"]["mean"], 2),
                  "continuer", round(s["continuer"]["mean"], 2), flush=True)
        path = OUT/(version+".json")
        job = os.environ["SLURM_JOB_ID"]
        if mode == "run":
            freeze(path, dict(job=job, **doc))
        else:
            assert mode == "check"
            prev = load(path)
            assert prev.pop("job") != job and prev == doc
            freeze(OUT/(version+"_checked.json"), dict(job=job, receipt=sha(path)))
