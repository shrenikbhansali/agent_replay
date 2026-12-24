"""Hold out two additional SQL populations. Only CPU jobs open databases or gold queries."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import os
import re
import sqlite3
import zipfile

import extract1252 as src
from extract1252 import N, DATA
import native1209 as e
from bxproof import ROOT, load, sha, freeze
from trace499 import hx, norm
from sqlite_clock1209 import frozen

OUT = ROOT/"results/program/1252"
PLAN = ROOT/"notes/1252_pre.md"
X = DATA/"requests.json"
INDEX = OUT/"inventory.json"
CHECK = OUT/"enrolled.json"
PARENT = ROOT/"results/program/1219/all.json"
OLD = ROOT/"results/program/1233/1219_all.json"
FILES = {"test.tables.jsonl": "48e440fec378dc177df36fa8214691d5b2d7de7c8f2a25977a9c0a0e26ff5fa1",
         "test.db": "eda9ce5862600af2b29fafbf5446f90df6383c3847f7ccef7493b86b63e5dad5",
         "test.jsonl": "c63d294367a0931ba4cfdd1c5baaa2d73d4cc6d9ca57372e492a2b86d7f2d7d7"}
MODELS = ("o37", "qwen3")


def sources():
    refs = [Path(__file__), Path(src.__file__), Path(e.__file__), Path(e.raw.__file__),
            Path(e.guard.__file__), Path(e.s.__file__), ROOT/"src/sqlite_clock1209.py", PLAN, PARENT, OLD]
    return {e.localpath(f): sha(f) for f in refs}


def quote(name):
    return '"'+name.replace('"', '""')+'"'


def wiki_query(row, types, table):
    spec = row["sql"]
    agg = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"][spec["agg"]]
    j = spec["sel"]
    assert 0 <= j < len(types) and re.fullmatch("table_[0-9_]+", table)
    column = f"col{j}"
    select = f"{agg}({column})" if agg else column
    template = f"SELECT {select} FROM {table}"
    tests, rendered, vals, columns = [], [], [], []
    for k, op, value in spec["conds"]:
        assert 0 <= k < len(types) and 0 <= op < 3 and k not in columns
        columns.append(k)
        if isinstance(value, str):
            value = value.lower()
            if types[k] == "real":
                assert re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", value)
                value = float(value.replace(",", ""))
        assert type(value) in (float, int, str)
        vals.append(value)
        test = "col%d %s "%(k, ("=", ">", "<")[op])
        tests.append(test+"?")
        literal = "'"+value.replace("'", "''")+"'" if isinstance(value, str) else str(value)
        rendered.append(test+literal)
    clause = lambda a: template+(" WHERE "+" AND ".join(a) if a else "")
    return clause(rendered), clause(tests), vals


def isolated(db, row, table):
    name = "table_"+row["table_id"].replace("-", "_")
    assert table["id"] == row["table_id"] and re.fullmatch(r"table_[0-9_]+", name)
    info = db.execute("PRAGMA table_info("+quote(name)+")").fetchall()
    types = [x[2].lower() for x in info]
    assert types == table["types"] and len(info) == len(table["header"])
    assert set(types) <= {"real", "text"} and len(info)
    assert [x[1] for x in info] == [f"col{i}" for i in range(len(info))]
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA trusted_schema=OFF")
    schema = ", ".join(f"col{i} {t}" for i, t in enumerate(types))
    conn.execute("CREATE TABLE "+name+" ("+schema+")")
    values = db.execute("SELECT * FROM "+quote(name)).fetchall()
    conn.executemany("INSERT INTO "+name+" VALUES ("+",".join("?" for _ in info)+")", values)
    conn.commit()
    conn.execute("PRAGMA query_only=ON")
    e.guard.bounded(conn)
    q, template, args = wiki_query(row, types, name)
    official = db.execute(template, args).fetchall()
    state, output = e.execute(conn, q)
    assert state == "ok" and output == official, (row["table_id"], state)
    headers = [f"col{i} = {json.dumps(label, ensure_ascii=False)}" for i, label in enumerate(table["header"])]
    rendered = e.catalog(conn)+"\nColumn meanings: "+", ".join(headers)+". Text values are lowercase."
    return conn, name, rendered, q, hx([name, info, values])


def problem(env, index, db, question):
    assert question.strip()
    return dict(id=f"{env}_{index:05d}", db=db, q=question.strip())


def iter_groups(env):
    e.cpu()
    if env == "kaggle":
        paths = sorted((DATA/"examples").glob("*_test.json"))
        assert len(paths) == 8
        with zipfile.ZipFile(DATA/"databases.download") as z:
            i = 0
            for f in paths:
                dbname = f.stem.removesuffix("_test")
                group = []
                for data in load(f):
                    assert data["db_id"] == dbname
                    group.append((problem(env, i, dbname, data["question"]), data["query"].strip()))
                    i += 1
                with e.connect(z, "kaggle", dbname) as (db, sig):
                    yield db, sig, e.catalog(db), group
    else:
        assert env == "wiki"
        with closing(e.raw.connect(DATA/"test.db")) as db:
            for i, row, table in src.wiki()[0]:
                tmp, key, cat, query, sig = isolated(db, row, table)
                with closing(tmp):
                    yield tmp, sig, cat, [(problem(env, i, key, row["question"]), query)]


def check_db(env, choices=None):
    e.cpu()
    n = N[env]
    if choices is None:
        choices = {}
    assert all(len(v) == n for v in choices.values())
    scores = {k: [] for k in choices}
    goals, catalog, hashes, reference = [], {}, {}, []
    for db, digest, schema, group in iter_groups(env):
        assert db.execute("PRAGMA query_only").fetchone() == (1,)
        name = group[0][0]["db"]
        assert name not in catalog and name not in hashes
        catalog[name] = schema
        hashes[name] = digest
        for task, sql in group:
            i = len(goals)
            goals.append(task)
            ordered = bool(re.search(r"\border\s+by\b", sql, re.I))
            state, ans = e.execute(db, sql)
            reference.append(dict(status=state, n=len(ans) if ans is not None else None, ordered=ordered,
                                  query=hx(sql), digest=hx(repr(ans))))
            cache = {}
            for k, seq in choices.items():
                if seq[i] not in cache:
                    flag, result = e.execute(db, seq[i])
                    cache[seq[i]] = e.compare("spider", state, ans, flag, result, ordered)
                scores[k].append(dict(cache[seq[i]], id=task["id"]))
    assert len(goals) == len({g["id"] for g in goals}) == n
    assert all(len(v) == n for v in scores.values())
    assert len(catalog) == len(hashes) == (8 if env == "kaggle" else n)
    public = dict(goals=goals, catalog=catalog)
    def ids(keys):
        mapper = {k: i for i, k in enumerate(sorted(set(keys)))}
        return [mapper[k] for k in keys]
    labels = [norm(g["q"]) for g in goals]
    panel = dict(n=n, requests=hx(public), databases=hx(hashes), references=hx(reference),
                 status=dict(Counter(r["status"] for r in reference)),
                 scorable=[int(r["status"] == "ok") for r in reference],
                 nonempty=[int(bool(r["n"])) for r in reference],
                 repeated=n-len(set(labels)), questions=ids(labels),
                 unique_domain=[int(g["db"] != "WorldSoccerDataBase") for g in goals],
                 clusters=ids([g["db"] for g in goals]))
    return public, panel, scores


def verify_inputs():
    files = src.repos()
    assert all(sha(DATA/k) == value for k, value in FILES.items())
    return dict(files, **FILES)


def prepare():
    import cohort1219
    _, pool, _, reg = cohort1219.resources()
    seen = {"train": {norm(pool[r["key"]]["q"]) for r in reg["rows"]}}
    assert len(reg["rows"]) == 1482
    for env in e.N:
        seen[env] = {norm(r["q"].split("\nEvidence\n")[0]) for r in e.public(env)["goals"]}
    panels, questions = {}, {}
    files = verify_inputs()
    with frozen():
        for env in N:
            doc, panel, _ = check_db(env)
            labels = [norm(x["q"]) for x in doc["goals"]]
            overlap = {k: sum(q in cases for q in labels) for k, cases in seen.items()}
            panel.update(overlap=overlap, clean=[int(all(q not in s for s in seen.values())) for q in labels])
            panels[env], questions[env] = panel, doc
            print(env, panel["n"], panel["status"], sum(panel["nonempty"]), panel["repeated"], overlap, flush=True)
    assert files == verify_inputs()
    indices, sizes = src.wiki()
    index = dict(sqlite=sqlite3.sqlite_version, sources=sources(), assets=files, revisions=[src.KG, src.WK],
                 panels=panels, wiki_size=sizes, wiki_selection=hx([i for i, _, _ in indices]))
    job = os.environ["SLURM_JOB_ID"]
    if not INDEX.exists():
        if not X.exists():
            freeze(X, questions)
        assert load(X) == questions
        freeze(INDEX, dict(index, job=job, schema=sha(X)))
    else:
        data = load(INDEX)
        assert data.pop("job") != job and data.pop("schema") == sha(X)
        assert data == index and questions == load(X)
        freeze(CHECK, dict(job=job, receipt=sha(INDEX), schema=sha(X)))


def inventory():
    entry, check = load(INDEX), load(CHECK)
    assert check["receipt"] == sha(INDEX) and entry["job"] != check["job"]
    assert sha(X) == check["schema"] == entry["schema"]
    assert entry["sources"] == sources() and entry["sqlite"] == sqlite3.sqlite_version
    return entry


def public(env):
    card = inventory()
    doc = load(X)[env]
    assert hx(doc) == card["panels"][env]["requests"]
    return doc


def grade(env, texts):
    registered = inventory()
    assert verify_inputs() == registered["assets"]
    doc, report, marks = check_db(env, texts)
    assert doc == public(env) and all(registered["panels"][env][k] == v for k, v in report.items())
    return marks


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
