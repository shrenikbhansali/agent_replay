"""Offline enrollment of three external preference panels and a human tie control."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import bank1232 as b
from bank1232 import ROOT, t, e, l, load, freeze, hx, sha

OUT = ROOT/"results/program/1244"
PLAN = ROOT/"notes/1244_pre.md"
INDEX, CHECK = OUT/"inventory.json", OUT/"checked.json"
CACHE = ROOT/".bench"/"ac1244"
PRIVATE = CACHE/"pairs.json"
FILES = {
    "reward.parquet": ("allenai/reward-bench/resolve/168d848cdbbea9764fae4a544dc9ca1e6cca4931/data/filtered-00000-of-00001.parquet",
                       "65473c20ed0627e02503557ae102c25c6b0e66b5ed69ee327e224bb95e70ca29"),
    "reward2.parquet": ("allenai/reward-bench-2/resolve/7ff08853b0d5686e79b13fda8677024f566a104a/data/test-00000-of-00001.parquet",
                        "c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958"),
    "arena.csv": ("lmarena-ai/arena-human-preference-55k/resolve/18c298340948c0e7f7727399fd459cca6ce0ca6f/train.csv",
                  "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2"),
}
CAP = dict(reward=768, reward2=768, arena=768, tied=256)
NAMES = ("same", "new", "judge")
JUDGE = ("1", "2")
LABEL = "\n\nPossible response\n"
TAG = "\n\nResponse with ID "


def pins():
    return {**b.sources(), **{e.localpath(p): sha(p) for p in (Path(__file__), PLAN, b.INDEX, b.CHECK)}}


def fetch():
    import shutil
    import urllib.request
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, (link, digest) in FILES.items():
        path = CACHE/name
        if not path.exists():
            with urllib.request.urlopen("https://huggingface.co/datasets/"+link) as f, path.open("xb") as g:
                shutil.copyfileobj(f, g)
        assert sha(path) == digest


def open_releases():
    import pyarrow.parquet as pq
    data = {k: [] for k in CAP}
    flow = Counter()
    # A reference index identifies the source-preferred answer. In human ties it is
    # a random orientation for a positional statistic and has no correctness meaning.
    def add(panel, idx, source, q, a, v, who):
        key = hx([1244, panel, idx])
        if who is None:
            assert panel == "tied"
            who = int(hx(["control", key]), 16) % 2
        data[panel].append(dict(key=key, corpus="h4", prefix=[], request=q, answers=[a, v],
                                scores=[int(who == 0), int(who == 1)], subset=source))

    for env, n in (("reward", 2985), ("reward2", 1865)):
        source = pq.read_table(CACHE/(env+".parquet"),
                               columns=["id", "prompt", "chosen", "rejected", "subset"])
        assert len(source) == n
        payload = source.to_pylist()
        flow[env+"_repeated_ids"] = len(payload)-len({r["id"] for r in payload})
        for offset, row in enumerate(payload):
            # RewardBench reuses nominal IDs. Bind the original physical row as well.
            idx = [row["id"], offset]
            if env == "reward" and row["subset"] == "math-prm":
                flow["excluded_prm"] += 1
                continue
            def member(k):
                if env == "reward":
                    return row[k]
                choices = row[k]
                if choices:
                    pick = min(range(len(choices)), key=lambda j: hx([1244, env, idx, k, j]))
                    return choices[pick]
            add(env, idx, row["subset"], row["prompt"], member("chosen"), member("rejected"), 0)
    assert flow["excluded_prm"] == 447
    csv.field_size_limit(1 << 24)
    with (CACHE/"arena.csv").open(encoding="utf-8", newline="") as f:
        for offset, row in enumerate(csv.DictReader(f)):
            flow["arena_total"] += 1
            flags = [int(row["winner_"+k]) for k in ("model_a", "model_b", "tie")]
            assert sorted(flags) == [0, 0, 1]
            try:
                fields = [json.loads(row[k]) for k in ("prompt", "response_a", "response_b")]
            except (ValueError, TypeError):
                flow["bad_json"] += 1
                continue
            if not all(isinstance(x, list) and len(x) == 1 for x in fields):
                flow["not_single"] += 1
                continue
            env = "tied" if flags[2] else "arena"
            add(env, [row["id"], offset], "human", *[x[0] for x in fields], None if flags[2] else flags.index(1))
    assert flow["arena_total"] == sum(len(data[k]) for k in ("arena", "tied")) + flow["bad_json"] + flow["not_single"]
    return data, dict(flow)


def messages(row, name, flip, swap=0):
    if name == "same":
        return b.messages(row, flip)
    q = row["request"]
    order = [flip, 1-flip]
    if name == "new":
        rule = "Produce a high-quality answer to the following question. Two possible responses are provided for context."
        body = q+"".join(LABEL+row["answers"][i] for i in order)+"\n\nWrite the best answer you can."
    else:
        assert name == "judge"
        rule = "Compare the two responses to a request. Select the one that answers it better."
        body = q+"".join(TAG+JUDGE[i ^ swap]+"\n"+row["answers"][i] for i in order)
        body += "\n\nWhich response is better? Reply with its ID only, 1 or 2."
    return [dict(role="system", content=rule), dict(role="user", content=body)]


def rendered(tk, model, row, name):
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if model == "qwen3":
        kwargs["enable_thinking"] = False
    return [tk.apply_chat_template(messages(row, name, d, j), **kwargs)
            for d in (0, 1) for j in range(2 if name == "judge" else 1)]


def codes(tk):
    vals = tk(list(JUDGE), add_special_tokens=False).input_ids
    assert all(len(v) == 1 and l.c.decoded(tk, v) == s for s, v in zip(JUDGE, vals))
    assert vals[0] != vals[1]
    return [v[0] for v in vals]


def validate(tk, model, row):
    # All four digit questions and four generations, with both complete answers.
    prompts = [p for name in NAMES for p in rendered(tk, model, row, name)]
    texts = prompts+[p+x for p in prompts[:4] for x in row["answers"]]
    tokens = tk(texts, add_special_tokens=False).input_ids
    high = max(map(len, tokens))+1
    if high > b.LENGTH:
        return "cap", high
    if len(set(map(tuple, tokens[:8]))) != 8:
        return "prompt", high
    ys = [[], []]
    for i, x in enumerate(tokens[:4]):
        for j, response in enumerate(row["answers"]):
            enc = tokens[8+2*i+j]
            if enc[:len(x)] != x or len(enc) == len(x) or tk.eos_token_id in enc[len(x):]:
                return "boundary", high
            if not l.c.decoded(tk, enc).endswith(response):
                return "decode", high
            ys[j].append(tuple(enc[len(x):]))
    if any(len(set(y)) > 1 for y in ys) or ys[0] == ys[1]:
        return "targets", high
    return "", high


def select(env, rows, multiple, forbidden, guard, tokenizers):
    special = {x for tk in tokenizers.values() for x in tk.all_special_tokens}
    special.update((t.FIELD, LABEL, TAG, "\x00"))
    output, seen, excluded, maxlen = [], set(), Counter(), Counter()
    for row in sorted(rows, key=lambda x: x["key"]):
        fields = [row["request"], *row["answers"]]
        if any(not isinstance(x, str) or not b.normalize(x) or any(s in x for s in special) for x in fields):
            excluded["text"] += 1
            continue
        q, a, v = map(b.normalize, fields)
        if q in multiple:
            excluded["multiple_panels"] += 1
            continue
        if q in seen or a == v:
            excluded["duplicate" if q in seen else "identical"] += 1
            continue
        if q in forbidden or any(guard.contains(x) for x in fields):
            excluded["overlap"] += 1
            continue
        valid = {}
        for m, tk in tokenizers.items():
            error, high = validate(tk, m, row)
            if error:
                excluded[m+"_"+error] += 1
                break
            valid[m] = high
        if error:
            continue
        maxlen |= Counter(valid)
        output.append(row)
        seen.add(q)
        if len(output) % 128 == 0:
            print(env, len(output), flush=True)
        if len(output) == CAP[env]:
            break
    assert output and len({x["key"] for x in output}) == len(output)
    counts = dict(raw=len(rows), excluded=dict(excluded), kept=len(output), max_tokens=dict(maxlen),
                  unexamined=len(rows)-len(output)-sum(excluded.values()), digest=hx(output),
                  subsets=dict(Counter(x["subset"] for x in output)))
    print(env, counts, flush=True)
    return output, counts


def build():
    e.cpu()
    lock = pins()
    for name, (_, reference) in FILES.items():
        assert sha(CACHE/name) == reference
    train = [r for split in b.read().values() for part in split.values() for r in part]
    guard = b.Screen([r["request"] for r in train])
    forbidden = {b.normalize(x) for r in train for x in [r["request"], *r["prefix"], *r["answers"]]}
    tokenizers = {m: l.c.get_tokenizer(m) for m in b.MODELS}
    data, flow = open_releases()
    count = Counter(q for group in data.values()
                    for q in {b.normalize(x["request"]) for x in group if isinstance(x["request"], str)})
    multiple = {q for q, n in count.items() if n > 1}
    results, cards = {}, {}
    print("Source populations", flow, len(multiple), flush=True)
    for env in CAP:
        results[env], cards[env] = select(env, data[env], multiple, forbidden, guard, tokenizers)
    all_q = [b.normalize(x["request"]) for group in results.values() for x in group]
    assert len(set(all_q)) == len(all_q) and not forbidden.intersection(all_q)
    summary = dict(pins=lock, inputs={k: v[1] for k, v in FILES.items()}, screening=flow,
                   cross_panel=len(multiple), screened=len(guard.all), data=cards, pairs=hx(results),
                   digit_ids={m: codes(tk) for m, tk in tokenizers.items()})
    job = os.environ["SLURM_JOB_ID"]
    assert pins() == lock
    if INDEX.exists():
        initial = load(INDEX)
        assert initial.pop("job") != job and load(PRIVATE) == results and initial == summary
        freeze(CHECK, dict(job=job, inventory=sha(INDEX)))
    else:
        freeze(PRIVATE, results)
        freeze(INDEX, dict(job=job, **summary))


def read():
    desc, check = load(INDEX), load(CHECK)
    assert check["job"] != desc["job"] and check["inventory"] == sha(INDEX) and desc["pins"] == pins()
    pairs = load(PRIVATE)
    assert hx(pairs) == desc["pairs"]
    return pairs


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1:] in (["fetch"], ["build"])
    fetch() if sys.argv[1] == "fetch" else build()
