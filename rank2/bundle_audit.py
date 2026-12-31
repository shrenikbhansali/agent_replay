"""Assemble a local review directory or check one offline. No automatic network access."""
import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unicodedata

from rank2.verify_bands import canonical, compile_witness, digest, integer, parse, require, verify_pack
from rank2.verify_prefix import rows, verify

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "rank2"
FORMAT = "inverse-arithmetic-v1"
FILES = ("bundle_audit.py", "verify_bands.py", "verify_prefix.py",
         "test_verify_bands.py", "test_verify_prefix.py")
TASKS = ("gsm", "college_math")
PARTS = ("selection", "deployment")
GENERATOR = "qwen2.5-1.5b"


def read(path):
    return parse(path.read_bytes())


def hashfile(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def key(part, *objects):
    raw = json.dumps(["acl-rank2-20261231-cohort1", part, *objects], separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def source_module():
    """Copy a fixed allowlist of complete definitions with their decorators, as text."""
    pieces = ['''"""Original panel representation and witness search for optional CPU reconstruction."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib, json
from math import comb, lcm
import numpy as np
''']
    for module, names in (
            ("panel", ("Panel", "build")),
            ("sparse", ("weights", "options", "verify", "operations")),
            ("bands", ("choose", "design", "construct"))):
        text = (MODULE / (module + ".py")).read_text()
        lines = text.splitlines()
        defs = {obj.name: obj for obj in ast.parse(text).body
                if isinstance(obj, (ast.ClassDef, ast.FunctionDef))}
        for name in names:
            obj = defs[name]
            start = min([obj.lineno] + [d.lineno for d in obj.decorator_list])
            pieces.append("\n".join(lines[start-1:obj.end_lineno]) + "\n")
    return "\n".join(pieces).encode()


def gsm_files(paths):
    def selected(p):
        return (p == "data/items.jsonl"
                or p == f"store/candidates/{GENERATOR}__eval.parquet"
                or (p.startswith(f"store/scores/{GENERATOR}__") and p.endswith("__bf16.parquet")))
    result = sorted(p for p in paths if selected(p))
    require(len(result) == 8, "need the item table, one candidate file and six score files")
    return result


def rebuild_gsm(folder, meta, split_file):
    """Local pinned public inputs only. No supplied witness participates in reconstruction."""
    import pyarrow.parquet as pq
    from rank2.rebuild_gsm import build
    names = gsm_files(["data/items.jsonl", f"store/candidates/{GENERATOR}__eval.parquet",
                       *(p.relative_to(folder).as_posix()
                         for p in (folder / "store/scores").glob("*.parquet"))])
    paths = [folder / name for name in names]
    require(sorted(hashfile(p) for p in paths) == meta["inputs"], "source file hash")
    with paths[0].open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    eligible = set(pq.read_table(paths[1], columns=["question_id"], use_threads=False).column(0).to_pylist())
    sample = [r for r in items if r["source"] == "gsm8k-test" and r["id"] in eligible]
    part = meta["part"]
    if split_file:
        ids = read(split_file)["gsm"][part]
    else:
        # The archived cohort retained all 800 GSM prompts. A cross-source
        # cluster could still change its canonical text. Check the ordered IDs.
        def order(r):
            norm = " ".join(unicodedata.normalize("NFKC", r["question"]).casefold().split())
            return key("partition", norm), r["id"]
        require(len(sample) == 800, "GSM input population")
        pop = [r["id"] for r in sorted(sample, key=order)]
        ids = pop[160:480] if part == "selection" else pop[480:]
    require(len(set(ids)) == len(ids) == 320 and key("gsm", part, ids) == meta["split"],
            "ordered split mismatch, use --split with the original cohort reconstruction")
    data = {q: {} for q in ids}
    fields = ["question_id", "cand", "correct", "text"]
    tab = pq.read_table(paths[1], columns=fields, filters=[("question_id","in",ids)],
                        use_threads=False)
    for r in tab.to_pylist():
        pool = data[r["question_id"]]
        require(r["cand"] not in pool, "duplicate slot")
        pool[r["cand"]] = (r["correct"], r["text"])
    require(all(len(row) == 32 for row in data.values()), "candidate count")
    def pool_field(i):
        return [[val[i] for _, val in sorted(data[q].items())] for q in ids]
    models, scores = [], {q: {s: [] for s in data[q]} for q in ids}
    for path in paths[2:]:
        models.append(path.name.split("__")[1])
        tab = pq.read_table(path, columns=["question_id", "cand", "score"],
                            filters=[("split","=","eval"), ("question_id","in",ids)],
                            use_threads=False)
        for r in tab.to_pylist():
            col = scores[r["question_id"]][r["cand"]]
            require(len(col) == len(models)-1, "score coverage")
            col.append(r["score"])
    require(all(len(v) == 6 for row in scores.values() for v in row.values()), "missing score")
    values = [[z for _, z in sorted(scores[q].items())] for q in ids]
    return build(pool_field(0), values, pool_field(1), models, ["gsm8k-test"]*len(ids))


def regenerate(panel, construct):
    t = panel.y.shape[1]
    config, cuts = {}, {}
    for k in sorted({8, t}):
        for h in sorted({min(t//2, cap) for cap in (1,2,4,8,16,32)}):
            config[f"{k}_{h}"], cuts[f"{k}_{h}"] = construct(panel, k, h)
    return dict(config=config, source=panel.fingerprint()), cuts


def replay(pack, meta):
    """Compare both the canonical pack and the verifier's entire result."""
    require(digest(pack) == meta["pack"], "histogram digest mismatch")
    report = verify_pack(pack)
    require(digest(report) == meta["audit"], "arithmetic result mismatch")
    return report


def bind(panel, public, cuts, meta):
    require(panel.fingerprint() == meta["source"] == public["source"], "raw panel digest")
    require(digest(public) == meta["summary"], "summary digest")
    require(panel.report()["label_conflicts"] == 0, "conflicting duplicate grades")
    pack = compile_witness(panel, public, cuts)
    require(replay(pack, meta)["verified"] > 0, "no certified claim")
    return pack


def group_index(pack):
    """There is a single source stratum in each supported panel."""
    out = {}
    for g, group in enumerate(pack["groups"]):
        p = sum(block[0] for block in group[0][0][0])
        require(p not in out, "prefix replay requires one group per pass count")
        out[p] = g
    return out


def anonymous_moves(panel, pack, proofs):
    """Map each original model to a consistent anonymous column across all groups."""
    _, records = rows(panel.cached())
    by_count = group_index(pack)
    j = len(pack["groups"][0])
    profiles = [Counter() for _ in range(j)]
    source = [Counter() for _ in range(j)]
    lookup = {}
    for g, group in enumerate(pack["groups"]):
        for a, col in enumerate(group):
            for i, (word, count, _) in enumerate(col):
                w = tuple(map(tuple, word))
                require((g,w) not in profiles[a], "duplicate profile")
                profiles[a][g,w] = count
                lookup[g,a,w] = i
    for (_, p), words in records:
        for a, (w, _) in enumerate(words):
            source[a][by_count[p], w] += 1
    available = list(range(j))
    mapping = []
    for profile in source:
        match = next((a for a in available if profiles[a] == profile), None)
        require(match is not None, "anonymous column mismatch")
        available.remove(match)
        mapping.append(match)
    moves = Counter()
    for b, band in enumerate(proofs):
        for a, entries in enumerate(band):
            col = mapping[a]
            for r, c in entries:
                (_, p), words = records[r]
                g = by_count[p]
                moves[b, col, g, lookup[g,col,words[a][0]], c] += 1
    return [[*coords, count] for coords, count in sorted(moves.items())]


class _Row(list):
    def tolist(self):
        return list(self)


class _Table(list):
    def __init__(self, vals, shape):
        super().__init__(map(_Row, vals))
        self.shape = shape


class _Equivalent:
    """A synthetic realization of anonymous per-column histograms, for prefix arithmetic."""
    def __init__(self, pack):
        self.key = digest(pack)
        t, j = pack["t"], len(pack["groups"][0])
        labels, scores, self.offsets = [], [], {}
        for p, g in group_index(pack).items():
            group = pack["groups"][g]
            n = sum(row[1] for row in group[0])
            start = len(labels)
            labels.extend([[1]*p+[0]*(t-p) for _ in range(n)])
            scores.extend([[[None]*j for _ in range(t)] for _ in range(n)])
            for a, col in enumerate(group):
                r = start
                for i, (word, copies, _) in enumerate(col):
                    self.offsets[g,a,i] = (r, copies)
                    good, bad = [], []
                    for level, (passes, failures) in enumerate(word):
                        good.extend([-level]*passes)
                        bad.extend([-level]*failures)
                    require(len(good) == p and len(bad) == t-p, "group labels")
                    for z in range(r, r+copies):
                        for slot, val in enumerate(good+bad):
                            scores[z][slot][a] = val
                    r += copies
                require(r == start+n, "group multiplicity")
        n = len(labels)
        self.s = _Table(scores, (n,t,j))
        self.y = _Table(labels, (n,t))
        self.same = _Table([range(t)]*n, (n,t))
        self.models, self.strata = tuple(range(j)), [0]*n

    def cached(self):
        return self

    def fingerprint(self):
        return self.key


def comparable(report):
    stats = {k:v for k,v in report.items() if k not in {"source", "sha256", "per_model"}}
    stats["per_model"] = sorted(report["per_model"], key=canonical)
    return stats


def prefix_replay(pack, rec):
    require(set(rec) == {"h","stop","digits","moves","audit"}, "prefix record")
    x = _Equivalent(pack)
    n, t, j = x.s.shape
    stop = integer(rec["stop"], 1, t)
    used = Counter()
    orders = [[[] for _ in range(j)] for _ in range(j)]
    for move in rec["moves"]:
        b, a, g, i, c, count = [integer(v, 0) for v in move]
        require(max(b,a) < j and 1 <= c < t and count > 0 and
                (g,a,i) in x.offsets, "invalid anonymous edit")
        start, available = x.offsets[g,a,i]
        pos = used[b,a,g,i]
        require(pos+count <= available, "reused histogram entries")
        orders[b][a].extend((start+z,c) for z in range(pos,pos+count))
        used[b,a,g,i] += count
    report = comparable(verify(x, orders, range(1,stop+1), rec["digits"], rec["h"]))
    require(digest(report) == rec["audit"], "prefix arithmetic mismatch")
    return report


def prefix_record(path, panel, pack):
    suffix = "_proof.json"
    require(path.name.endswith(suffix), "expected *_proof.json")
    item = read(path.with_name(path.name[:-len(suffix)] + "_prefix.json"))
    proof = read(path)
    report = verify(panel, proof, range(1,item["stop"]+1), item["digits"], item["h"])
    require(report == item["verified"] and item["source"] == panel.fingerprint(), "prefix binding")
    result = {k:item[k] for k in ("h","stop","digits")}
    result.update(moves=anonymous_moves(panel, pack, proof), audit=digest(comparable(report)))
    prefix_replay(pack, result)
    return result


def reference(task, part):
    ev = MODULE / "evidence"
    trusted = read(ev / "inverse" / f"{task}_{part}_verified.json")
    source, summary = trusted.pop("source"), trusted.pop("public_sha256")
    split = read(ev / "cohort.json")["panels"][task]["parts"][part]["fingerprint"]
    inputs = []
    if task == "gsm":
        m = read(ev / "quant_inputs.json")
        require(m["dataset"] == "hecboar/quantized-verifiers-bon" and
                m["revision"] == "eaa2378751bd37344cd7119283dbd63a75faa539", "GSM revision")
        raw = {p["file"]:p["sha256"] for p in m["files"]}
        inputs = sorted(raw[p] for p in gsm_files(raw))
    return dict(format=FORMAT, task=task, part=part, source=source, summary=summary, split=split,
                pack=trusted["pack_sha256"], audit=digest(trusted), inputs=inputs)


def allowed(task, witness, prefixes):
    names = {"rank2/"+name for name in FILES} | {"README.md","rank2/__init__.py"}
    if task == "gsm":
        names.add("rank2/rebuild_gsm.py")
    if witness:
        names.add("witness.json.gz")
    if prefixes:
        require(witness, "prefix proof requires its base histogram")
        names.add("prefix.json.gz")
    return names


def unsigned_check(folder, pin):
    """The manifest is externally authenticated only if an independent pin is given."""
    require(not folder.is_symlink() and folder.is_dir(), "expected package directory")
    paths = list(folder.rglob("*"))
    require(all(not p.is_symlink() and (p.is_file() or p == folder/"rank2") for p in paths),
            "unexpected link or directory, run Python with -B")
    path = folder / "manifest.json"
    require(pin is None or hashfile(path) == pin, "manifest pin mismatch")
    meta = read(path)
    require(set(meta) == {"format", "task", "part", "source", "summary", "split", "pack",
                          "audit", "inputs", "files"} and meta["format"] == FORMAT and
            meta["task"] in TASKS and meta["part"] in PARTS, "manifest schema")
    require(type(meta["inputs"]) == list and
            len(meta["inputs"]) == (8 if meta["task"] == "gsm" else 0), "input manifest")
    for v in [meta[k] for k in ("source","summary","split","pack","audit")] + meta["inputs"]:
        require(isinstance(v,str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v),
                "expected SHA-256")
    names = allowed(meta["task"], "witness.json.gz" in meta["files"],
                    "prefix.json.gz" in meta["files"])
    found = {p.relative_to(folder).as_posix() for p in paths if p.is_file()}
    require(found == names | {"manifest.json"}, "unexpected or missing file")
    require(meta["files"] == {s:hashfile(folder/s) for s in names}, "file digest mismatch")
    return meta


def assemble(args):
    require(args.with_witness or not (args.cuts_file or args.prefix_proof),
            "use --with-witness for private proof inputs")
    output = args.directory.resolve()
    base = ROOT / ".bench" / "rank2"
    require(base.resolve() == base and base in output.parents and not output.exists()
            and not args.directory.is_symlink(), "use a new directory under .bench/rank2")
    meta = reference(args.task, args.part)
    files = {"rank2/"+name:(MODULE/name).read_bytes() for name in FILES}
    files["rank2/__init__.py"] = b""
    files["README.md"] = (MODULE / "blind_artifacts.md").read_bytes()
    if args.task == "gsm":
        files["rank2/rebuild_gsm.py"] = source_module()
    if args.with_witness:
        from rank2.panel import load
        panel = load(args.task, args.part)
        if args.cuts_file:
            public = read(MODULE/"evidence/inverse"/f"{args.task}_{args.part}_bands.json")
            cuts = read(args.cuts_file)
        else:
            from rank2.bands import construct
            public, cuts = regenerate(panel, construct)
        pack = bind(panel, public, cuts, meta)
        files["witness.json.gz"] = gzip.compress(canonical(pack), mtime=0)
        if args.prefix_proof:
            records = [prefix_record(p, panel, pack) for p in args.prefix_proof]
            files["prefix.json.gz"] = gzip.compress(canonical(records), mtime=0)
    meta["files"] = {k:sha256(v).hexdigest() for k,v in files.items()}
    manifest = canonical(meta) + b"\n"
    pin = sha256(manifest).hexdigest()
    old = os.umask(0o077)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "package"
            (stage / "rank2").mkdir(parents=True)
            for name, contents in files.items():
                (stage / name).write_bytes(contents)
            (stage / "manifest.json").write_bytes(manifest)
            unsigned_check(stage, pin)
            require(not output.exists(), "output exists")
            stage.rename(output)
    finally:
        os.umask(old)
    return {"local_only":True, "manifest_sha256":pin, "bytes":{k:len(v) for k,v in files.items()}}


def check(args):
    folder = ROOT if args.command == "source-gsm" else args.directory
    meta = unsigned_check(folder, args.pin)
    result = dict(task=meta["task"], part=meta["part"], pinned=args.pin is not None,
                  manifest_sha256=hashfile(folder/"manifest.json"))
    if args.command == "source-gsm":
        require(meta["task"] == "gsm", "run in a generated GSM package")
        from rank2.rebuild_gsm import construct
        panel = rebuild_gsm(args.snapshot, meta, args.split)
        public, cuts = regenerate(panel, construct)
        pack = bind(panel, public, cuts, meta)
        result["check"] = "public source, panel, reconstructed cuts and arithmetic"
        if "witness.json.gz" in meta["files"]:
            require(canonical(pack) == gzip.decompress((folder/"witness.json.gz").read_bytes()),
                    "supplied histogram differs from reconstruction")
    elif "witness.json.gz" in meta["files"]:
        pack = parse(gzip.decompress((folder/"witness.json.gz").read_bytes()))
        result["check"] = "anonymous witness arithmetic"
    else:
        result["check"] = "file integrity only, no real arithmetic checked"
        return result
    audit = replay(pack, meta)
    require(audit["verified"] > 0, "no certified claim")
    result["arithmetic"] = audit
    if args.details:
        result["bands"] = pack["config"]
    if "prefix.json.gz" in meta["files"]:
        records = parse(gzip.decompress((folder/"prefix.json.gz").read_bytes()))
        require(type(records) == list and len(records) > 0, "empty prefix file")
        reports = [prefix_replay(pack, v) for v in records]
        fields = ("anchors", "digits", "h", "worst_gap_num", "worst_lead_num", "d")
        result["prefix"] = reports if args.details else [{k:r[k] for k in fields} for r in reports]
    return result


def selftest():
    """No external data or numerical packages."""
    from rank2.test_verify_bands import fixture
    for cancellation in (True, False):
        panel, public, cuts = fixture(cancellation)
        pack = compile_witness(panel, public, cuts, primary=4)
        proof = cuts["4_2"]["order"]
        report = comparable(verify(panel, proof, [1,2], None, 2))
        rec = dict(stop=2, digits=None, h=2, moves=anonymous_moves(panel,pack,proof),
                   audit=digest(report))
        replay(pack, dict(pack=digest(pack), audit=digest(verify_pack(pack))))
        require(prefix_replay(pack,rec) == report, "anonymous replay")
        rec["moves"][0][-1] += 2
        try:
            prefix_replay(pack,rec)
        except ValueError as e:
            require(str(e) == "reused histogram entries", "unexpected rejection")
        else:
            raise ValueError("accepted excess multiplicity")
    return {"check":"synthetic arithmetic and tamper rejection only"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    cmds.add_parser("selftest")
    for name in ("check", "source-gsm"):
        parser = cmds.add_parser(name)
        parser.add_argument("--pin", help="manifest SHA-256 from a separate trusted channel")
        parser.add_argument("--details", action="store_true")
        if name == "check":
            parser.add_argument("directory", type=Path, nargs="?", default=ROOT)
        else:
            parser.add_argument("snapshot", type=Path)
            parser.add_argument("--split", type=Path, help="optional local full cohort split")
    parser = cmds.add_parser("assemble", help="original checkout only, no automatic release")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--with-witness", action="store_true", help="include derived histograms")
    parser.add_argument("--cuts-file", type=Path, help="local indexed cuts, otherwise regenerate")
    parser.add_argument("--prefix-proof", type=Path, action="append", default=[])
    args = cli.parse_args()
    if args.command == "selftest":
        result = selftest()
    elif args.command == "assemble":
        result = assemble(args)
    else:
        result = check(args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
