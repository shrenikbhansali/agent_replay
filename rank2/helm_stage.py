"""HELM Lite v1.0.0 Natural Questions, archive staging with grade values masked.

python -m rank2.helm_stage --fetch     # pin, fetch if missing, check coverage
python -m rank2.helm_stage             # offline revalidation
python -m rank2.helm_stage --self-test # synthetic data only, no cache access

BASE/{mode}.jsonl contains one [scoring_prompt, responses] per item. The response
list follows MODELS. BASE/{mode}.ids contains private ID and mask vectors in
the same row order. ids(mode) checks both files against the promoted report.
All original requests, generations and evaluation files are retained compressed
under BASE/raw. payload(mode, model, filename) checks the public object pin
and returns decompressed bytes. Do not decode evaluation numbers before lock.

Prompts keep the exact shared question and the HELM passage, when present.
The common instruction explicitly requests the short-answer format of NQ.
Generated answers, including empty strings and whitespace, stay untouched.
The original demonstrations and provider wrappers are never used for judging.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/".bench/rank2/helm"
MANIFEST = ROOT/"rank2/evidence/helm_stage.json"
MODES = ("closedbook", "openbook_longans")
MODELS = sorted("""
01-ai_yi-34b 01-ai_yi-6b AlephAlpha_luminous-base AlephAlpha_luminous-extended
AlephAlpha_luminous-supreme ai21_j2-grande ai21_j2-jumbo anthropic_claude-2.0
anthropic_claude-2.1 anthropic_claude-instant-1.2 anthropic_claude-instant-v1
anthropic_claude-v1.3 cohere_command cohere_command-light google_text-bison@001
google_text-unicorn@001 meta_llama-2-13b meta_llama-2-70b meta_llama-2-7b
meta_llama-65b mistralai_mistral-7b-v0.1 mistralai_mixtral-8x7b-32kseqlen
openai_gpt-3.5-turbo-0613 openai_gpt-4-0613 openai_gpt-4-1106-preview
openai_text-davinci-002 openai_text-davinci-003 tiiuae_falcon-40b tiiuae_falcon-7b
writer_palmyra-x-v2 writer_palmyra-x-v3
""".split())
FILES = ("run_spec.json", "instances.json", "display_requests.json",
         "display_predictions.json", "per_instance_stats.json")
METRICS = ("exact_match", "quasi_exact_match", "f1_score")
INSTRUCTION = ("Answer the question. Use the passage when provided. "
               "Give only the short answer, without explanation.")
BUCKET = "https://storage.googleapis.com/crfm-helm-public/"
LIST = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o?"
PREFIX = "lite/benchmark_output/runs/v1.0.0/natural_qa:mode="
# SHA256 over the canonical sorted, full mode listing (including unused entries).
PIN = dict(closedbook="481fffe4e434c5dccd9435d021bd0bebca4db901c3b4a8861267b65651def9b5",
           openbook_longans="613f190ced0b85bea6a697a2d719a1538b5669bc4165128d1677ed52bb03f232")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def norm(s):
    # Identical to rank2.mt_enroll.norm / rank2.rbench_bank.norm.
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def identifier(s):
    return digest(norm(s).encode())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink():
        raise ValueError("Refusing a symlink")
    if path.is_file() and sha(path) == digest(data):
        return
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    assert sha(path) == digest(data)


def get(url, limit, generation=None):
    headers = {"User-Agent": "helm-nq-coverage/1", "Cache-Control": "no-transform",
               "Accept-Encoding": "gzip" if generation is not None else "identity"}
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if generation is not None:
                    assert r.headers.get("X-Goog-Generation", generation) == generation
                body = r.read(limit+1)
                if len(body) > limit:
                    raise ValueError("Unexpected object size")
                if generation is not None and len(body) < limit:
                    raise OSError("Short GCS response")
                return body
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def listing_url(mode):
    return LIST + urllib.parse.urlencode(dict(prefix=PREFIX+mode+",", maxResults=1000,
        fields="items(name,size,generation,md5Hash),nextPageToken"))


def manifest(mode, fetch=False):
    assert mode in MODES
    path = BASE/(mode+".index.json")
    if not path.exists() and fetch:
        z = json.loads(get(listing_url(mode), 150000))
        assert not z.get("nextPageToken")
        data = canonical(sorted(z["items"], key=lambda i: i["name"]))
        assert digest(data) == PIN[mode], "GCS listing differs from frozen metadata"
        write(path, data)
    body = path.read_bytes()
    assert not path.is_symlink() and digest(body) == PIN[mode]
    rows = json.loads(body)
    objects = {x["name"]: x for x in rows}
    assert len(objects) == len(rows) == 248 and len(set(MODELS)) == 31
    return {(m, f): objects[PREFIX+mode+",model="+m+"/"+f] for m in MODELS for f in FILES}


def raw_path(mode, model, filename):
    assert mode in MODES and model in MODELS and filename in FILES
    return BASE/"raw"/mode/model/(filename+".gz")


def verify_bytes(data, spec):
    # GCS hashes the stored bytes before transparent decompression. The
    # public transport checksum is itself pinned by the SHA256 of the index.
    return (len(data) == int(spec["size"]) and data[:2] == b"\x1f\x8b" and
            hashlib.md5(data, usedforsecurity=False).digest() == base64.b64decode(spec["md5Hash"]))


def stage_one(mode, key, spec, fetch):
    path = raw_path(mode, *key)
    assert not path.is_symlink()
    if fetch and (not path.is_file() or not verify_bytes(path.read_bytes(), spec)):
        url = BUCKET+urllib.parse.quote(spec["name"])+"?generation="+spec["generation"]
        data = get(url, int(spec["size"]), spec["generation"])
        assert verify_bytes(data, spec), "GCS object checksum mismatch"
        write(path, data)
    data = path.read_bytes()
    assert verify_bytes(data, spec), "Private object checksum mismatch"
    return digest(data)


def payload(mode, model, filename):
    """Verified release bytes. A caller is responsible for masking numerical grades."""
    path = raw_path(mode, model, filename)
    spec = manifest(mode)[model, filename]
    data = path.read_bytes()
    assert __debug__ and not path.is_symlink() and verify_bytes(data, spec)
    return gzip.decompress(data)


class NumberToken(str):
    pass


NUMBER = object()


def masked(data):
    """Read numeric metadata in three fields only. Other numbers become a sentinel."""
    def obj(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("Duplicate JSON field")
            if isinstance(v, NumberToken):
                if k in ("count", "train_trial_index", "num_completions"):
                    v = {"0": 0, "1": 1, "0.0": 0, "1.0": 1}.get(v, -1)
                else:
                    v = NUMBER
            out[k] = v
        return out
    return json.loads(data, parse_int=NumberToken, parse_float=NumberToken,
                      parse_constant=lambda _: None, object_pairs_hook=obj)


def specification(mode, model, spec):
    # run_spec.json is configuration only, with no response or evaluation data.
    assert spec["name"] == "natural_qa:mode="+mode+",model="+model
    assert spec["scenario_spec"]["args"]["mode"] == mode
    a = spec["adapter_spec"]
    assert a["method"] == "generation" and a["max_eval_instances"] == 1000
    assert a["num_outputs"] == a["num_train_trials"] == 1 and a["temperature"] == 0
    assert a["max_train_instances"] == 5 and a["max_tokens"] == 300
    assert tuple(spec["metric_specs"][0]["args"]["names"]) == METRICS
    return a


def inputs(items):
    text, keys = {}, {}
    for r in items:
        k = r["id"]
        assert type(k) is str and k and k not in text and r.get("perturbation") is None
        x = r["input"]["text"]
        assert type(x) is str and norm(x) and norm(x) != "[redacted]"
        text[k] = x
        # Compare the reference sets without evaluating any prediction.
        assert r["references"]
        refs = sorted(digest(canonical(f)) for f in r["references"])
        keys[k] = digest(canonical([r["split"], refs]))
    return text, keys


def index_records(rows, allowed):
    """Keep only unique unperturbed trial-zero entries. Track all multiplicities."""
    index = {}
    counts = Counter()
    extra = 0
    for r in rows:
        k = r["instance_id"]
        if k not in allowed:
            extra += 1
            continue
        counts[k] += 1
        if counts[k] > 1 or r.get("perturbation") is not None or r.get("train_trial_index") != 0:
            index.pop(k, None)
        else:
            index[k] = r
    return index, dict(records=len(rows), extra=extra, absent=len(allowed)-len(counts),
                       duplicated=sum(v > 1 for v in counts.values()), usable=len(index))


def metric_mask(row):
    out = {}
    for field in METRICS:
        found = [s for s in row.get("stats", ()) if s["name"]["name"] == field]
        out[field] = (len(found) == 1 and found[0].get("count") == 1
                      and found[0].get("mean") is NUMBER)
    return out


def inspect_slot(raw, req, pred, stat, adapter):
    request = req.get("request", {})
    prompt = request.get("prompt")
    prompt_ok = type(prompt) is str and bool(prompt.strip()) and norm(prompt) != "[redacted]"
    generated = request.get("num_completions") == 1
    correct_model = (request.get("model") == adapter["model"] and
                     request.get("model_deployment") == adapter.get("model_deployment"))
    answer = pred.get("predicted_text")
    present = type(answer) is str
    if not present:
        answer = ""
    redacted = norm(answer) == "[redacted]"
    marks = dict(request=bool(req), prompt=prompt_ok, contains_input=prompt_ok and raw in prompt,
                 one_completion=generated, model=correct_model, response=present,
                 blank=present and not answer.strip(), redacted=redacted, stats=bool(stat))
    marks.update(metric_mask(stat))
    # Declared validity includes the entire three-metric panel. Blank generated
    # strings count as answers, while absent, duplicated or redacted cells do not.
    marks["valid"] = bool(prompt_ok and generated and correct_model and present and
                          not redacted and all(marks[k] for k in METRICS))
    return answer, digest(prompt.encode()) if prompt_ok else None, marks


def prompts(closed, opened):
    assert set(closed) == set(opened)
    order = sorted(closed)
    questions, passages = [], []
    bank = {s: [] for s in MODES}
    for k in order:
        q, text = closed[k], opened[k]
        suffix = "\n\nQuestion: "+q
        assert text.startswith("Passage: ") and text.endswith(suffix)
        passage = text[len("Passage: "):-len(suffix)]
        assert norm(passage), "Empty passage has no usable grouping key"
        questions.append(identifier(q))
        passages.append(identifier(passage))
        bank["closedbook"].append(INSTRUCTION+"\n\nQuestion: "+q)
        bank["openbook_longans"].append(INSTRUCTION+"\n\n"+text)
    return dict(ids=order, groups=questions, passages=passages), bank


def inventory(mode, fetch, workers):
    entries = manifest(mode, fetch)
    def one(key):
        return stage_one(mode, key, entries[key], fetch)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        hashes = dict(zip(entries, pool.map(one, entries)))
    assert len(hashes) == 155
    return {m: {f: hashes[m, f] for f in FILES} for m in MODELS}


def screen(mode, item_text, links, prompts_by_id):
    order = links["ids"]
    n = len(order)
    assert n == 1000
    masks, per_model = {}, {}
    answers, request_hashes = [[] for _ in order], [[] for _ in order]
    for m in MODELS:
        adapter = specification(mode, m, json.loads(payload(mode, m, "run_spec.json")))
        report, index = {}, {}
        for f in ("display_requests", "display_predictions", "per_instance_stats"):
            rows = masked(payload(mode, m, f+".json"))
            index[f], report[f] = index_records(rows, item_text)
            del rows
        counts = Counter()
        for i, k in enumerate(order):
            a, h, flags = inspect_slot(item_text[k], index["display_requests"].get(k, {}),
                index["display_predictions"].get(k, {}), index["per_instance_stats"].get(k, {}), adapter)
            answers[i].append(a)
            request_hashes[i].append(h)
            for field, flag in flags.items():
                if field not in masks:
                    masks[field] = [[] for _ in range(n)]
                masks[field][i].append(flag)
                counts[field] += int(flag)
        per_model[m] = dict(counts=dict(counts), **report)
        del index
    for rows in [answers, request_hashes, *masks.values()]:
        assert len(rows) == n and all(len(row) == len(MODELS) for row in rows)
    variants = [len(set(row)-{None}) for row in request_hashes]
    ok = [all(row) for row in masks["valid"]]
    ids_data = dict(**links, systems=MODELS, complete=ok, request_sha=request_hashes, **masks)
    buf = b"".join(json.dumps([p, a], ensure_ascii=False).encode()+b"\n"
                   for p, a in zip(prompts_by_id, answers))
    target = BASE/(mode+".jsonl")
    write(target, buf)
    write(target.with_suffix(".ids"), canonical(ids_data))
    report = dict(rows=n, slots=n*len(MODELS), systems=MODELS,
        sha=sha(target), mapping=sha(target.with_suffix(".ids")),
        complete=sum(ok), fields={f: dict(cells=sum(sum(row) for row in x),
            rows=sum(any(row) for row in x), all=sum(all(row) for row in x)) for f, x in masks.items()},
        request_variants=dict(sorted(Counter(variants).items())),
        common_request=sum(v == 1 and None not in r for v, r in zip(variants, request_hashes)),
        unique_answer_counts=dict(sorted(Counter(len(set(a)) for a in answers).items())),
        models=per_model)
    return report, ok


def check_manifest(path=MANIFEST):
    z = json.loads(Path(path).read_text())
    assert __debug__ and z["code"] == sha(__file__) and z["index"] == PIN
    assert z["systems"] == MODELS and z["instruction"] == INSTRUCTION
    return z


def ids(mode, path=MANIFEST):
    assert mode in MODES
    q = check_manifest(path)["modes"][mode]
    p = BASE/(mode+".jsonl")
    assert sha(p) == q["sha"] and sha(p.with_suffix(".ids")) == q["mapping"]
    x = json.loads(p.with_suffix(".ids").read_bytes())
    assert x["systems"] == MODELS and len(x["ids"]) == q["rows"]
    assert sum(x["complete"]) == q["complete"]
    return x


def stage(fetch, workers):
    if not __debug__ or not 1 <= workers <= 8:
        raise RuntimeError("Enable assertions and use 1 to 8 download workers")
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    output = Path(os.environ["RANK_PRIVATE"])/MANIFEST.name
    files, text, keys = {}, {}, {}
    for mode in MODES:
        files[mode] = inventory(mode, fetch, workers)
        for m in MODELS:
            t, k = inputs(masked(payload(mode, m, "instances.json")))
            assert len(t) == 1000 and len(set(map(identifier, t.values()))) == 1000
            if mode not in text:
                text[mode], keys[mode] = t, k
            assert text[mode] == t and keys[mode] == k, (mode, m, "instance mismatch")
        print("verified", mode, len(files[mode]), len(text[mode]), flush=True)
    assert keys[MODES[0]] == keys[MODES[1]], "Reference or split mismatch between views"
    links, user = prompts(*(text[m] for m in MODES))
    reports, valid = {}, {}
    for mode in MODES:
        x, ok = screen(mode, text[mode], links, user[mode])
        reports[mode], valid[mode] = x, ok
        print(mode, "complete", x["complete"], "common generation prompt", x["common_request"], flush=True)
    result = dict(job=job, code=sha(__file__), bucket=BUCKET, prefix=PREFIX, index=PIN,
        listing={m: listing_url(m) for m in MODES}, files=files, systems=MODELS, modes=reports,
        instruction=INSTRUCTION, metrics=list(METRICS),
        complete_both=sum(all(v) for v in zip(*valid.values())),
        questions=len(set(links["groups"])), passages=len(set(links["passages"])),
        max_per_passage=max(Counter(links["passages"]).values()), link_sha=digest(canonical(links)))
    # Predictable string keys in the two histogram dictionaries.
    write(output, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    for mode in MODES:
        assert ids(mode, output)["ids"] == links["ids"]
    print("PASS", result["complete_both"], result["questions"], result["passages"])


def synthetic():
    import copy
    a, b = "Q2?", "Q1?"
    closed = {"z": a, "a": b}
    opened = {k: "Passage: Text\n\nQuestion: "+s for k, s in closed.items()}
    links, user = prompts(closed, opened)
    assert links["ids"] == ["a", "z"] and user["closedbook"][0].endswith(b)
    assert len(set(links["passages"])) == 1 and identifier("  Ｑ2? ") == links["groups"][1]
    spec = dict(model="fake", model_deployment="fake")
    common = dict(instance_id="a", train_trial_index=0)
    request = dict(**common, request=dict(**spec, prompt=b, num_completions=1))
    prediction = dict(**common, predicted_text="  a reply\n", stats={"f1_score": 0.125})
    stat = dict(**common, stats=[dict(name=dict(name=f), count=1, mean=.75) for f in METRICS])
    def inspect(q, p, s):
        return inspect_slot(b, *masked(canonical([q, p, s])), spec)
    expected = inspect(request, prediction, stat)
    assert expected[0] == prediction["predicted_text"] and expected[2]["valid"]
    edited = copy.deepcopy(stat)
    for field in edited["stats"]:
        field["mean"] = 0
    assert inspect(request, prediction, edited) == expected
    assert masked(canonical(edited))["stats"][0]["mean"] is NUMBER
    edited["stats"].append(edited["stats"][0])
    assert not inspect(request, prediction, edited)[2]["valid"]
    edited["stats"].pop()
    edited["stats"][0]["mean"] = None
    assert not inspect(request, prediction, edited)[2]["valid"]
    assert inspect(request, dict(prediction, predicted_text=""), stat)[2]["valid"]
    assert not inspect(request, dict(prediction, predicted_text="[redacted]"), stat)[2]["valid"]
    request["request"]["num_completions"] = 2
    assert not inspect(request, prediction, stat)[2]["valid"]
    rows = [prediction, prediction, dict(prediction, instance_id="z", train_trial_index=1)]
    ix, counts = index_records(masked(canonical(rows)), closed)
    assert not ix and counts["duplicated"] == 1 and not counts["absent"]
    for bad in ({"a": opened["z"], "z": opened["a"]}, {"z": opened["z"]}):
        try:
            prompts(closed, bad)
        except AssertionError:
            continue
        raise AssertionError("Bad alignment escaped")
    data = gzip.compress(b"synthetic")
    spec = dict(size=str(len(data)), md5Hash=base64.b64encode(hashlib.md5(data).digest()))
    assert verify_bytes(data, spec) and not verify_bytes(data[:-1]+b"x", spec)
    print("PASS synthetic prompt, join, grade masks, one-output contract and integrity")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fetch", action="store_true")
    group.add_argument("--self-test", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.self_test:
        synthetic()
    else:
        stage(args.fetch, args.workers)
