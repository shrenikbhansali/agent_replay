"""Build two natural aggregation training collections, keeping exact text private."""
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import sys
import unicodedata

import choices1224 as choice
import releases1231 as io
import ties1219 as t
from ties1219 import e, l, c, ROOT, freeze, hx, sha, load

OUT = ROOT/"results/program/1232"
PLAN = ROOT/"notes/1232_pre.md"
INDEX = OUT/"inventory.json"
CHECK = OUT/"enrolled.json"
PRIVATE = ROOT/".bench"/"ac1232"/"records.json"
SOURCES = ("h4", "prm")
MODELS = ("o37", "qwen3")
LENGTH = 2304
MAXIMUM = 1024
MOTTO = {
    "h4": ("Answer the user's request. Other writers have proposed responses.",
           "\n\nGive your final response."),
    "prm": ("Write the next step of a math solution. Other writers have proposed continuations.",
            "\n\nReturn only the next step."),
}


def sources():
    release, verified = (io.OUT/q for q in ("release.json", "checked.json"))
    assert load(verified)["release"] == sha(release)
    inputs = [PLAN, Path(__file__), Path(io.__file__), release, verified, choice.INDEX,
              choice.CHECK, choice.OPEN, e.PUBLIC, e.PROOF, c.arithmetic.m.INDEX]
    return {**t.pins(), **choice.pins(), **{e.localpath(p): sha(p) for p in inputs}}


def normalize(x):
    return " ".join(unicodedata.normalize("NFKC", x).casefold().split())


def task(record):
    q, before = record["request"], record["prefix"]
    if record["corpus"] == "h4":
        assert before == []
        return q
    return "Problem\n"+q+"\n\nSolution so far\n"+"\n".join(before)


def messages(row, flip):
    kind = row["corpus"]
    intro, end = MOTTO[kind]
    values = row["answers"][::-1] if flip else row["answers"]
    body = task(row)+"".join(t.FIELD+x for x in values)+end
    assert body.count(t.FIELD) == len(values)
    return [dict(role="system", content=intro), dict(role="user", content=body)]


def h4(split):
    import pyarrow.parquet as pq
    membership, counts = {}, Counter()
    for path in io.ORIGINAL:
        for item in io.read(path):
            x = item["instruction"]
            membership[x] = None if x in membership else item["completions"]
    files = [k for k in io.SFT if k.startswith(split+"_")]
    assert len(files) == 1
    rows, keys = [], set()
    ix = 0
    for batch in pq.ParquetFile(io.file(files[0])).iter_batches(512, columns=["prompt", "messages", "score_chosen"]):
        for item in batch.to_pylist():
            label = hx([1232, "h4", split, ix])
            ix += 1
            q = item["prompt"]
            keys.add(normalize(q))
            alt = membership[q]
            if alt is None:
                counts["ambiguous_instruction"] += 1
                continue
            answers = [r["response"] for r in alt]
            score = [r["overall_score"] for r in alt]
            best = max(score)
            assert score and best == item["score_chosen"] and all(math.isfinite(x) for x in score)
            assert answers[score.index(best)] == item["messages"][1]["content"]
            rows.append(dict(key=label, corpus="h4", request=q, prefix=[], answers=answers, scores=score))
    count = load(io.OUT/"release.json")["data"]["ultra"]["released"][split]["flow"]
    assert (ix, len(rows)) == (count["records"], count["included"])
    return rows, keys, counts


def prm(split):
    counts = Counter()
    rows, keys = [], set()
    for ix, item in enumerate(io.read("phase2_"+split+".jsonl")):
        q = item["question"]["problem"]
        keys.add(normalize(q))
        steps = item["question"]["pre_generated_steps"]
        for j, step in enumerate(item["label"]["steps"]):
            if item["is_initial_screening_question"] or item["is_quality_control_question"]:
                counts["controlled"] += 1
                continue
            options = step["completions"]
            if step["human_completion"] is not None or not options or any(x.get("flagged") for x in options):
                counts["flagged_human_empty"] += 1
                continue
            if len(options) < 2:
                counts["single"] += 1
                continue
            ratings = [x.get("rating") for x in options]
            if not all(type(v) is int and v in (-1, 0, 1) for v in ratings):
                counts["invalid"] += 1
                continue
            texts = [x.get("text") for x in options]
            if j >= len(steps) or steps[j] not in texts:
                counts["step_mismatch"] += 1
                continue
            if max(ratings) != 1:
                counts["no_positive"] += 1
                continue
            assert step["chosen_completion"] is None
            rows.append(dict(key=hx([1232, "prm", split, ix, j]), corpus="prm", request=q, prefix=steps[:j],
                             answers=texts, scores=ratings))
    count = load(io.OUT/"release.json")["data"]["prm"]["phase2_"+split]["all"]
    assert len(rows)+sum(counts.values()) == count["steps"]
    return rows, keys, counts


class Screen:
    """Exact normalized prompt match or an embedded full test question at least 32 characters long."""
    size = 32

    def __init__(self, questions):
        self.all = {normalize(q) for q in questions}
        assert "" not in self.all
        self.prefix = defaultdict(list)
        for question in self.all:
            if len(question) >= self.size:
                self.prefix[question[:self.size]].append(question)

    def contains(self, item):
        s = normalize(item)
        if s in self.all:
            return True
        for i in range(len(s)-self.size+1):
            options = self.prefix.get(s[i:i+self.size])
            if options and any(s.startswith(x, i) for x in options):
                return True
        return False


def screen(test):
    questions = set().union(*(test[env][1] for env in SOURCES))
    for tasks in choice.questions().values():
        questions.update(r["question"] for r in tasks)
    for tasks in t.arithmetic.m.resources()[1].values():
        questions.update(r["question"] for r in tasks)
    for env in e.N:
        questions.update(g["q"] for g in e.public(env)["goals"])
    return Screen(questions)


def top(scores):
    return [i for i, x in enumerate(scores) if x == max(scores)]


def binary(row):
    eligible = top(row["scores"])
    if len(eligible) != 1:
        return
    winner = eligible[0]
    other = min((i for i in range(len(row["scores"])) if i != winner), key=lambda j: hx([row["key"], j]))
    retain = sorted([winner, other])
    return dict(row, **{key: [row[key][i] for i in retain] for key in ("scores", "answers")})


def tokenize_check(tk, model, row, test):
    # Use the model's actual assistant boundary. No formatting fixes or partial completions.
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if model == "qwen3":
        kwargs["enable_thinking"] = False
    prompts = [tk.apply_chat_template(messages(row, flag), **kwargs) for flag in (False, True)]
    indices = list(range(2)) if test else top(row["scores"])
    responses = [row["answers"][j] for j in indices]
    parts = prompts+[p+y for p in prompts for y in responses]
    tokens = tk(parts, add_special_tokens=False).input_ids
    if max(map(len, tokens))+1 > LENGTH:
        return "cap"
    if tokens[0] == tokens[1] and row["answers"] != row["answers"][::-1]:
        return "prompt"
    choices = []
    for ix in (0, 1):
        x = tokens[ix]
        ys = []
        for offset, response in enumerate(responses):
            enc = tokens[2+ix*len(indices)+offset]
            if enc[:len(x)] != x or len(enc) <= len(x) or tk.eos_token_id in enc[len(x):]:
                return "boundary"
            if not l.c.decoded(tk, enc).endswith(response):
                return "decode"
            ys.append(enc[len(x):])
        choices.append(ys)
    if choices[0] != choices[1] or len(set(map(tuple, choices[0]))) != len(set(responses)):
        return "distinction"
    return ""


def select(raw, kind, test, forbidden, guard, tk):
    options, keys, early = raw
    counts, ranges = Counter(), Counter()
    output, seen = [], set()
    specials = {x for learner in tk.values() for x in learner.all_special_tokens}
    specials |= {t.FIELD, "\x00"}
    for row in sorted(options, key=lambda x: x["key"]):
        norm = normalize(row["request"])
        if norm in forbidden:
            counts["other_source"] += 1
            continue
        if norm in seen:
            counts["duplicate_question"] += 1
            continue
        terms = [row["request"], *row["prefix"], *row["answers"]]
        if (len(row["answers"]) < 2 or any(not isinstance(x, str) or not x.strip() for x in terms)
                or any(s in x for s in specials for x in terms)):
            counts["text"] += 1
            continue
        if len(set(zip(row["scores"], row["answers"]))) > len(set(row["answers"])):
            counts["rating_collision"] += 1
            continue
        if not test and any(guard.contains(x) for x in terms):
            counts["heldout_overlap"] += 1
            continue
        if test:
            row = binary(row)
            if row is None:
                counts["tied_top"] += 1
                continue
        error = ""
        for model, tokenizer in tk.items():
            error = tokenize_check(tokenizer, model, row, test)
            if error:
                break
        if error:
            counts[error] += 1
            continue
        seen.add(norm)
        output.append(row)
        if len(output) == MAXIMUM:
            break
    if not test and len(output) % 2:
        output.pop()
        counts["odd_last"] += 1
    assert output and len({x["key"] for x in output}) == len(output)
    for v in output:
        winners = top(v["scores"])
        text = v["answers"]
        ranges["single_winner"] += len(winners) == 1
        ranges["distinct_max"] += len(set(text[j] for j in winners)) > 1
        ranges["changed"] += text[winners[0]] != text[winners[-1]]
        ranges["first_wins"] += winners[0] == 0
        ranges["options_"+str(len(text))] += 1
        ranges["maxima_"+str(len(winners))] += 1
        assert not test or len(text) == 2 and len(winners) == 1
    card = dict(questions=len(keys), before=len(options), initial=dict(early), skipped=dict(counts),
                unvisited=len(options)-len(output)-sum(counts.values()), selected=len(output),
                distribution=dict(ranges), digest=hx(output))
    assert card["unvisited"] >= 0
    print(kind, "test" if test else "train", card, flush=True)
    return output, card


def build():
    e.cpu()
    locked = sources()
    assert io.pinset() == load(io.OUT/"release.json")["sources"]
    tk = {m: l.c.get_tokenizer(m) for m in MODELS}
    test = {kind: builder("test") for kind, builder in zip(SOURCES, (h4, prm))}
    print("Read held-out populations", flush=True)
    guard = screen(test)
    train = {kind: builder("train") for kind, builder in zip(SOURCES, (h4, prm))}
    print("Read original training populations", flush=True)
    card, bank = {}, {}
    for split, block in (("test", test), ("train", train)):
        card[split], bank[split] = {}, {}
        for kind, other in zip(SOURCES, reversed(SOURCES)):
            data, rows = select(block[kind], kind, split == "test", block[other][1], guard, tk)
            bank[split][kind], card[split][kind] = data, rows
    all_keys = [normalize(q["request"]) for v in bank.values() for ys in v.values() for q in ys]
    assert len(all_keys) == len(set(all_keys))
    job = os.environ["SLURM_JOB_ID"]
    assert sources() == locked
    current = dict(data=card, screen=len(guard.all), pins=locked, records=hx(bank))
    if INDEX.exists():
        original = load(INDEX)
        assert original.pop("job") != job and load(PRIVATE) == bank
        assert original == current
        freeze(CHECK, dict(job=job, inventory=sha(INDEX)))
    else:
        freeze(PRIVATE, bank)
        freeze(INDEX, dict(job=job, **current))


def read():
    entry = load(INDEX)
    assert sha(INDEX) == load(CHECK)["inventory"] and entry["job"] != load(CHECK)["job"]
    assert entry["pins"] == sources()
    data = load(PRIVATE)
    assert hx(data) == entry["records"]
    return data


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1:] == ["build"]
    build()
