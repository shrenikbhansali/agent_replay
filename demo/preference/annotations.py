"""Check separately annotated preference pairs against their multi-response sources."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math

from fetch import SIGNATURE, get, manifest
from records import convert_pair, identifier, rows, seal, streams

PINS = Path(__file__).resolve().with_name("annotations.json")
PIN = "45d925357bd70b5f4fae886e28c02e1c1d75387678138f0e229bf354531ebf2b"
SPLITS = ("train", "validation")
ATTRS = ("helpfulness", "correctness", "coherence", "complexity")


def extra():
    data = PINS.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError(PINS.name)
    return json.loads(data)


def helpstand(r):
    return (identifier(r["response"]), sum(r[k] for k in ATTRS), r["helpfulness"])


def prmstand(r):
    q = r["question"]
    pred, answer = q["pre_generated_answer"], q["ground_truth_answer"]
    steps = q["pre_generated_steps"]
    if not isinstance(steps, list) or not all(isinstance(t, str) for t in steps):
        return None
    match = int(pred == answer) if isinstance(pred, str) and isinstance(answer, str) else None
    return (identifier("\n".join(steps)), match, r["label"]["finish_reason"])


def source(cache, key):
    data = defaultdict(list)
    bysplit = defaultdict(Counter)
    for split in ("train", "test") if key == "prm" else SPLITS:
        k = key + "-" + split
        it = rows(k, cache) if key == "helpsteer2" else streams(get(cache, extra()[k]))
        for r in it:
            bysplit[split]["total"] += 1
            if key == "prm":
                q = r["question"]["problem"]
                row = prmstand(r)
            else:
                q = r["prompt"]
                row = helpstand(r)
            if row is not None:
                if key == "prm":
                    bysplit[split][f"finish_{row[2]}"] += 1
                    bysplit[split][f"answer_{row[1]}"] += 1
                data[identifier(q)].append((*row, split))
                bysplit[split]["read"] += 1
    return data, bysplit


def locate(items, a, b):
    if not items:
        return "missing_prompt", None
    if a == b:
        return "same_text", None
    seq = [r[0] for r in items]
    if a not in seq or b not in seq:
        return "missing_answer", None
    if seq.count(a) != 1 or seq.count(b) != 1:
        return "ambiguous_answer", None
    if len({r[-1] for r in items}) != 1:
        return "multiple_splits", None
    if len(set(seq)) != len(seq):
        return "repeated_other", (seq.index(a), seq.index(b))
    return "unique", (seq.index(a), seq.index(b))


def slotstats(out, row, score, pos):
    same = [i for i, x in enumerate(score) if x == score[pos]]
    if len(same) < 2:
        return
    ranks = out[row]
    ranks["n"] += 1
    ranks["first"] += int(pos == same[0])
    ranks["last"] += int(pos == same[-1])
    ranks["support_" + str(len(same))] += 1


def summary(stats):
    for v in stats.values():
        counts = {int(k.split("_")[1]): x for k, x in v.items() if k.startswith("support_")}
        if counts:
            v["uniform_first_expectation"] = math.fsum(counts[k] / k for k in sorted(counts))
    return dict(stats)


def rate(items, i, j, out, *, human=False, strength=None):
    if human and (type(strength) is not int or strength not in range(-3, 4)):
        raise ValueError("Unrecognized HelpSteer2 vote")
    out["overall"]["matched"] += 1
    out["overall"][items[0][-1]] += 1
    out["overall"]["size_" + str(len(items))] += 1
    out["overall"]["first_text_earlier"] += int(i < j)
    if human:
        out["strength"][str(strength)] += 1
    for col, name in ((1, "four"), (2, "helpful")):
        grade = [x[col] for x in items]
        gap = grade[i] - grade[j]
        k = out[name]
        if human:
            # The two source files have their own orders. The sign refers to
            # response_2 in the human file, never to the raw annotation order.
            d = -strength
            cell = "rating_tie" if gap == 0 else "strict_rating"
            v = out[name + "_" + cell]
            v["n"] += 1
            v["response1_earlier"] += int(i < j)
            if d == 0:
                v["indifferent"] += 1
            else:
                v["prefer_1" if d > 0 else "prefer_2"] += 1
                v["prefer_earlier" if (d > 0) == (i < j) else "prefer_later"] += 1
                if gap != 0:
                    v["agree" if gap * d > 0 else "disagree"] += 1
            k["rating_tie" if not gap else "rating_1" if gap > 0 else "rating_2"] += 1
        else:
            k["strict" if gap > 0 else "tie" if gap == 0 else "reversed"] += 1
            k["chosen_at_max"] += int(grade[i] == max(grade))
            k["rejected_at_min"] += int(grade[j] == min(grade))
            if gap == 0:
                k["tie_chose_earlier"] += int(i < j)
            if gap > 0 and grade[i] == max(grade):
                slotstats(out, name + "_strict_co_winner", grade, i)
            if gap > 0:
                slotstats(out, name + "_strict_co_rejected", grade, j)


def mathrate(items, i, j, out):
    k = out["overall"]
    k["matched"] += 1
    k[items[0][-1]] += 1
    k["size_" + str(len(items))] += 1
    k["chosen_earlier"] += int(i < j)
    finish = [r[2] for r in items]
    out["finish_pairs"][f"{finish[i]}|{finish[j]}"] += 1
    if finish[i] != finish[j]:
        for name, x in (("chosen", i), ("rejected", j)):
            slotstats(out, "different_finish_" + name, finish, x)
    match = [r[1] for r in items]
    out["answer_pairs"][f"{match[i]}|{match[j]}"] += 1
    if None in match:
        k["has_missing_answer"] += 1
    if match[i] == 1 and match[j] == 0:
        out["answer_finish"][f"{finish[i]}|{finish[j]}"] += 1
        for name, x in (("chosen", i), ("rejected", j)):
            slotstats(out, "answer_10_" + name, match, x)
            if None not in match:
                slotstats(out, "complete_answer_10_" + name, match, x)


def compare(cache, key):
    src, parse = source(cache, key)
    t = {"helpsteer": "tulu-helpsteer", "helpsteer2": "helpsteer2-preference", "prm": "tulu-prm"}[key]
    seen, match = Counter(), Counter()
    allmatched, distinct = defaultdict(Counter), defaultdict(Counter)
    hs = key == "helpsteer2"
    for r in rows(t, cache):
        if hs:
            q, x, y = (identifier(r[k]) for k in ("prompt", "response_1", "response_2"))
        else:
            state, record = convert_pair(r)
            if state != "ok":
                match[state] += 1
                continue
            q, x, y = record[:3]
        seen[q] += 1
        vals = src.get(q)
        state, ix = locate(vals, x, y)
        match[state] += 1
        if ix is None:
            continue
        for out in (allmatched, distinct) if state == "unique" else (allmatched,):
            if key == "prm":
                mathrate(vals, *ix, out)
            else:
                if hs:
                    out["split_comparison"][r["split"] + "|" + vals[0][-1]] += 1
                rate(vals, *ix, out, human=hs, strength=r.get("preference_strength"))
    return dict(
        source=key,
        parse=parse,
        prompts=len(src),
        derivative=t,
        rows=sum(match.values()),
        distinct_queries=len(seen),
        extra_rows=sum(seen.values()) - len(seen),
        alignment=match,
        assigned=summary(allmatched),
        distinct=summary(distinct),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    p.add_argument("--fetch", action="store_true", help="Download missing required files")
    arg = p.parse_args()
    if arg.fetch:
        for k, group in manifest().items():
            if k in ("tulu-prm", "tulu-helpsteer") or k.startswith("helpsteer2-"):
                for e in group:
                    get(arg.cache, e, True)
        for e in extra().values():
            get(arg.cache, e, True)
    res = {k: compare(arg.cache, k) for k in ("helpsteer", "helpsteer2", "prm")}
    res["pins"] = dict(
        original=PIN,
        pairs=SIGNATURE,
        parser=seal(Path(__file__).with_name("records.py")),
        analysis=seal(__file__),
    )
    raw = json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if arg.check:
        if json.loads(arg.check.read_text()) != res:
            raise SystemExit("Does not match report")
        print("Verified", arg.check)
    elif arg.output:
        if arg.output.exists() and arg.output.read_text() != raw:
            raise SystemExit("Output exists and differs")
        arg.output.write_text(raw)
        print(arg.output)
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
