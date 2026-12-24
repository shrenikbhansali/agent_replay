"""Deterministic content checks on disposable SQLite copies. No benchmark writes."""
from contextlib import closing, contextmanager
import sqlite3

from trace499 import hx
import sql_guard as guard

CUTS = (20, 50)


def quoted(name):
    return '"'+name.replace('"', '""')+'"'


def eligible(db):
    tables = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"))
    parents, blocked = set(), set()
    for name in tables:
        rows = db.execute('PRAGMA foreign_key_list('+quoted(name)+')')
        parents.update(row[2].casefold() for row in rows)
    for name, in db.execute("SELECT tbl_name FROM sqlite_master WHERE type='trigger'"):
        blocked.add(name.casefold())
    virtual = [name.casefold() for name, code in tables.items() if code and "virtual table" in code.casefold()]
    for name, code in sorted(tables.items()):
        key = name.casefold()
        if key in parents or key in blocked or not code or "without rowid" in code.casefold():
            continue
        if any(key == v or key.startswith(v+"_") for v in virtual):
            continue
        cols = {row[1].casefold() for row in db.execute('PRAGMA table_xinfo('+quoted(name)+')')}
        if "_rowid_" in cols:
            continue
        try:
            db.execute("SELECT _rowid_ FROM "+quoted(name)+" LIMIT 0")
        except sqlite3.OperationalError:
            continue
        yield name


def reduce_rows(db, corpus, key, percent):
    assert percent in CUTS
    version = db.execute("PRAGMA database_list").fetchall()
    assert [(name, file) for _, name, file in version] == [("main", "")], version
    assert db.execute("PRAGMA trusted_schema").fetchone()[0] == 0
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 0
    tables = list(eligible(db))
    stats = dict(eligible=len(tables), touched=0, before=0, removed=0)
    for name in tables:
        table = quoted(name)
        n, first = db.execute(f"SELECT count(*),min(_rowid_) FROM {table}").fetchone()
        stats["before"] += n
        if n < 2:
            continue
        seed = int(hx([1238, corpus, key, name, percent])[:16], 16)
        mul = ((seed >> 32) & 0x7fffffff) | 1
        add = seed & 0x7fffffff
        # Keep the arithmetic inside signed 64-bit integers, including on negative row ids.
        threshold = (percent*(1 << 31))//100
        remove = "(((_rowid_ & 2147483647) * ? + ?) & 2147483647) < ?"
        db.execute(f"DELETE FROM {table} WHERE _rowid_ != ? AND {remove}", (first, mul, add, threshold))
        count = db.execute("SELECT changes()").fetchone()[0]
        assert 0 <= count < n
        stats["removed"] += count
        stats["touched"] += int(count > 0)
    db.commit()
    return stats


@contextmanager
def altered(source, env, key, percent, training=False):
    assert source.execute("PRAGMA query_only").fetchone()[0] == 1
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute("PRAGMA temp_store = MEMORY")
        db.execute("PRAGMA cache_size = -131072")
        source.backup(db)
        info = reduce_rows(db, env, key, percent)
        db.execute("PRAGMA query_only = ON")
        assert db.execute("PRAGMA query_only").fetchone()[0] == 1
        guard.bounded(db)
        if not training:
            db.text_factory = lambda b: b.decode("utf8", "replace")
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 1024)
        before = db.total_changes
        yield db, info
        assert db.total_changes == before
    assert source.execute("PRAGMA query_only").fetchone()[0] == 1


def test():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute('CREATE TABLE t(id INTEGER PRIMARY KEY)')
        db.execute('CREATE TABLE link(id INTEGER PRIMARY KEY, v INTEGER REFERENCES t(id))')
        db.execute('CREATE TABLE tree(id INTEGER PRIMARY KEY, v INTEGER REFERENCES tree(id))')
        db.execute('CREATE TABLE flags(id INTEGER PRIMARY KEY) WITHOUT ROWID')
        db.execute('CREATE TABLE extra(id INTEGER)')
        db.execute('CREATE TRIGGER observe AFTER DELETE ON extra BEGIN DELETE FROM t; END')
        db.executemany('INSERT INTO t VALUES(?)', [(i,) for i in range(1, 257)])
        db.executemany('INSERT INTO link VALUES(?, ?)', [(i-200, i) for i in range(1, 257)])
        db.commit()
        db.execute('PRAGMA query_only = ON')
        assert list(eligible(db)) == ["link"]
        for percent in CUTS:
            evidence = []
            for _ in range(2):
                with altered(db, "trial", "db", percent) as (dup, info):
                    n, = dup.execute("SELECT count(*) FROM link").fetchone()
                    assert 1 < n < 256 and info["removed"] == 256-n
                    assert dup.execute('PRAGMA foreign_key_check').fetchall() == []
                    evidence.append(dup.execute("SELECT id FROM link ORDER BY id").fetchall())
                    assert evidence[-1][0] == (-199,)
                    assert dup.execute("SELECT count(*) FROM t").fetchone() == (256,)
            assert evidence[0] == evidence[1]
            assert db.execute("SELECT count(*) FROM link").fetchone() == (256,)
    print("Disposable copies preserve all referenced rows and the original, with stable masks.")


if __name__ == "__main__":
    test()
