"""Question-only screen of archived generation settings. No quant score files or outcomes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import zipfile

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq

from rank2.acquire import ROOT, PRIVATE, sha
from rank2.cohort import FOLDS, PANEL_ORDER, SETTINGS, ace_rows, clusters, hashed
from rank2.structure import norm

MAIN = "qwen2.5-1.5b"
QUANT = ("gsm", "math_extra")
REVISION = "eaa2378751bd37344cd7119283dbd63a75faa539"
EVIDENCE = ROOT / "rank2/evidence"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def pinned(group, name, entry):
    f = PRIVATE / group / name
    require(sha(f) == entry["sha256"], "input digest mismatch")
    return f


def prompts_only(text):
    """The PPE top-level records have one prompt each. Skip every other value."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r'(?<!\\)"prompt"\s*:\s*(?=")', text):
        yield decoder.raw_decode(text, m.end())[0]


def ppe_prompts():
    import ppe
    path = ROOT / ".bench/oral/ppe/data.zip"
    require(sha(path) == ppe.SOURCES["data.zip"][1], "PPE digest")
    with zipfile.ZipFile(path) as archive:
        for task in ppe.TASKS:
            buf = archive.read(f"data/{task}_best_of_k/{ppe.FIRST}.json").decode()
            questions = list(prompts_only(buf))
            ids = sum(1 for _ in re.finditer(r'(?<!\\)"question_id"\s*:', buf))
            require(len(questions) == ids > 0, "PPE prompt projection")
            del buf
            yield from questions


def item_table(path):
    # Explicit projection omits reference answers and any additional fields.
    schema = pa.schema([(k, pa.string()) for k in ("id","source","kind","question")])
    rows = paj.read_json(str(path) if isinstance(path,Path) else path,
                         read_options=paj.ReadOptions(use_threads=False),
                         parse_options=paj.ParseOptions(explicit_schema=schema,
                                                       unexpected_field_behavior="ignore"))
    out = {}
    for row in rows.to_pylist():
        i = row["id"]
        require(i and i not in out, "duplicate or empty item ID")
        q = norm(row["question"])
        require(q and row["source"] and row["kind"], "missing prompt metadata")
        out[i] = (row["source"], row["kind"], q)
    return out


def candidates(path):
    schema = pq.read_schema(path)
    fields = ("question_id","cand","text","correct")
    require(set(fields) <= set(schema.names), "incompatible candidate fields")
    table = pq.read_table(path, columns=["question_id","cand"], use_threads=False)
    slots = defaultdict(set)
    for row in table.to_pylist():
        q, c = row["question_id"], row["cand"]
        require(isinstance(q,str) and type(c) is int and c not in slots[q], "invalid candidate key")
        slots[q].add(c)
    require(slots and all(v == set(range(32)) for v in slots.values()), "unexpected slot coverage")
    return sorted(slots), {k:str(schema.field(k).type) for k in fields}


def quant_inputs():
    m = read(EVIDENCE / "quant_inputs.json")
    require(m["dataset"] == "hecboar/quantized-verifiers-bon" and m["revision"] == REVISION,
            "quant source")
    files = {f["file"]:f for f in m["files"]}
    name = "data/items.jsonl"
    items = item_table(pinned("quant", name, files[name]))
    structure = read(EVIDENCE / "quant_structure.json")
    groups, models, fields = {}, {}, {}
    for name, entry in files.items():
        if not name.startswith("store/candidates/") or not name.endswith("__eval.parquet"):
            continue
        g = Path(name).name.split("__")[0]
        ids, fields[g] = candidates(pinned("quant", name, entry))
        groups[g] = ids
        # Metadata only. Judge files are neither opened nor joined here.
        models[g] = sorted(Path(p).name.split("__")[1] for p in files
                           if p.startswith("store/scores/"+g+"__") and p.endswith("__bf16.parquet"))
        require(models[g] and len(models[g]) == len(set(models[g])), "judge manifest")
        counts = Counter(items[i][0] for i in ids)
        for src, n in counts.items():
            expected = "numeric" if src == "gsm8k-test" else "math"
            require(all(items[i][1] == expected for i in ids if items[i][0] == src),
                    "unexpected grader kind")
            ref = structure["quant/"+g+"/"+src]
            cov = ref["generator_coverage"]
            require(n == ref["rows"] and ref["slots"] == {"32":n} and sorted(cov) == models[g],
                    "structural inventory mismatch")
            require(all(v == dict(keys=32*len(ids),missing=0,extra=0) for v in cov.values()),
                    "previous key coverage incomplete")
    require(MAIN in groups and len(groups) == 4, "generation setting inventory")
    return items, groups, fields, models


def graph(prompts):
    words = sorted(set(prompts))
    return dict(zip(words, clusters(words)))


def old_prompts(items, main):
    """Recreate prompt graph and validate the frozen cohort without using any outcomes."""
    spec = read(EVIDENCE / "cohort.json")
    require(spec["rb_text_blocked"] == 0, "need original RB2 prompt exclusions")
    old = {"ppe":{i:norm(q) for i,q in enumerate(ppe_prompts())}}
    ace = {f["file"]:f for f in read(EVIDENCE/"ace_inputs.json")["files"]}
    for task in SETTINGS:
        name = task+"/data-00000-of-00001.arrow"
        pinned("ace", name, ace[name])
        old[task] = {r["idx"]:norm(r["question"]) for r in ace_rows(task, ["idx","question"])}
    rb, = read(EVIDENCE/"rbsource_inputs.json")["files"]
    tab = pq.read_table(pinned("rbsource",rb["file"],rb), columns=["prompt","subset"],
                        use_threads=False)
    old["rb"] = {i:norm(x["prompt"]) for i,x in enumerate(tab.to_pylist()) if x["subset"]!="Ties"}
    old["gsm"], old["math_extra"] = {}, {}
    for i in main:
        src, _, q = items[i]
        old["gsm" if src == "gsm8k-test" else "math_extra"][i] = q
    require(set(old) == set(PANEL_ORDER) and all(old.values()), "original panel inventory")
    frozen = read(ROOT / ".bench/rank2/cohort/split.json")
    mapping = graph(q for panel in old.values() for q in panel.values())
    seen, refs = set(), []
    for task in PANEL_ORDER:
        panel = old[task]
        groups = {mapping[q] for q in panel.values()}
        owners = {}
        if task != "ppe":
            ref = spec["panels"][task]
            require([len(panel),len(set(panel.values())),len(groups),len(groups & seen)] ==
                    [ref[k] for k in ("raw","unique","clusters","excluded_cross_panel")],
                    "original prompt graph differs from frozen cohort")
            for role in FOLDS:
                ids = frozen[task][role]
                require(hashed(task,role,ids) == ref["parts"][role]["fingerprint"], "split digest")
                owners.update((i,role) for i in ids)
            require(len(owners) == sum(len(frozen[task][f]) for f in FOLDS) == len(groups-seen)
                    and {mapping[panel[i]] for i in owners} == groups-seen, "cohort ownership")
        refs.extend((task,i,owners.get(i),q) for i,q in panel.items())
        seen.update(groups)
    return refs, mapping


def overlap(refs, alternatives, prior_graph=None):
    """refs = (task, ID, retained role or None, normalized text).
    alternatives = (setting, source, ID, grader kind, normalized text).
    """
    refs, alternatives = sorted(refs), sorted(alternatives)
    prior_graph = prior_graph or graph(r[-1] for r in refs)
    mapping = graph(row[-1] for row in refs+alternatives)
    prior, incoming = defaultdict(list), defaultdict(list)
    for row in refs:
        prior[mapping[row[-1]]].append(row)
    for row in alternatives:
        incoming[mapping[row[-1]]].append(row)
    require(len({(row[0],row[2]) for row in alternatives}) == len(alternatives),
            "duplicate alternate ID")
    main = {i:q for task,i,_,q in refs if task in QUANT}
    stats = defaultdict(Counter)
    joins = []
    for group, candidates_in_group in incoming.items():
        old = prior[group]
        owners = [r for r in old if r[2] is not None]
        bridge = len({prior_graph[r[-1]] for r in old}) > 1
        def priority(row):
            return hashed("gen-screen-1", row[0], row[2])
        ranked = sorted(candidates_in_group, key=priority)
        first = {}
        for r in ranked:
            first.setdefault(r[0], r)
        for r in ranked:
            g, src, i, kind, q = r
            require(i not in main or main[i] == q, "shared ID with inconsistent prompt")
            hits = set()
            matches = []
            clean = False
            for task,j,role,text in old:
                same_id = task in QUANT and i == j
                rel = "id" if same_id else "normalized" if q == text else "component"
                tags = ["component"] + (["normalized"] if q == text else []) + (["id"] if same_id else [])
                for tag in tags:
                    hits.update((tag, "prior/"+task+"/"+tag))
                    if role:
                        hits.add("retained/"+task+"/"+role+"/"+tag)
                if same_id and role:
                    hits.add("paired/"+role)
                    if not bridge and len(owners) == 1:
                        clean = True
                        hits.add("clean_paired/"+role)
                matches.append([task,j,role,rel])
            fresh = not old
            local = fresh and first[g] == r
            disjoint = fresh and ranked[0] == r
            hits.update(["rows","grader/"+kind])
            if not old:
                hits.add("fresh")
            elif "normalized" not in hits:
                hits.add("component_only")
            elif "id" not in hits:
                hits.add("normalized_only")
            if bridge:
                hits.add("bridges_prior_components")
            if len({z[2] for z in owners}) > 1:
                hits.add("bridges_roles")
            if local:
                hits.add("fresh_local")
            if disjoint:
                hits.add("fresh_disjoint")
            if len(first) > 1:
                hits.add("cross_setting_component")
            for other,_,j,_,text in ranked:
                if g != other:
                    hits.add("alternative/"+other+"/component")
                    if text == q:
                        hits.add("alternative/"+other+"/normalized")
                    if i == j:
                        hits.add("alternative/"+other+"/id")
            stats[g+"/"+src].update(hits)
            joins.append(dict(setting=g,source=src,id=i,component=group,prior=matches,
                              clean_paired=clean,fresh=fresh,fresh_local=local,
                              fresh_disjoint=disjoint,bridges_prior_components=bridge))
    for counts in stats.values():
        require(counts["rows"] == sum(counts[k] for k in
                ("id","normalized_only","component_only","fresh")), "coverage partition")
        for k in ("id","normalized","component","normalized_only","component_only","fresh",
                  "fresh_local","fresh_disjoint","bridges_prior_components","bridges_roles",
                  "cross_setting_component",*("clean_paired/"+r for r in FOLDS)):
            counts.setdefault(k,0)
    return {k:dict(sorted(v.items())) for k,v in sorted(stats.items())}, joins


def run():
    items, groups, fields, judges = quant_inputs()
    refs, mapping = old_prompts(items, groups[MAIN])
    alt = [(g,items[i][0],i,*items[i][1:]) for g,ids in groups.items() if g != MAIN for i in ids]
    counts, joins = overlap(refs, alt, mapping)
    common = {g:sorted(set(judges[MAIN]) & set(js)) for g,js in judges.items() if g != MAIN}
    wire = (json.dumps(joins, separators=(",",":"), sort_keys=True)+"\n").encode()
    summary = dict(revision=REVISION,main=MAIN,main_judges=judges[MAIN],shared_with_main=common,
                   shared_all=sorted(set.intersection(*(set(v) for v in judges.values()))),
                   candidate_fields=fields,coverage=counts,private_sha256=sha256(wire).hexdigest())
    out = Path(os.environ["RANK_PRIVATE"])
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out/"generator_join.json").open("xb") as f:
        f.write(wire)
    with (out/"generator_screen.json").open("x") as f:
        f.write(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("Verified frozen question graph and role hashes, screened",len(joins),"question pools")


if __name__ == "__main__":
    os.umask(0o077)
    run()
