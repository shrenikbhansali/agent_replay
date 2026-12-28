"""Small authored fixtures. No external program or SQL is accepted here."""

import sqlite3
import subprocess
import sys

SCHEMA = "CREATE TABLE orders (customer INTEGER, amount INTEGER NOT NULL)"
REQUEST = "How many orders have a strictly positive amount?"
HINT = "Count orders rather than customers."
FIRST = "SELECT count(*) FROM orders WHERE amount > 0"
SECOND = "SELECT count(amount) FROM orders WHERE amount > 0"
WRONG = "SELECT count(*) FROM orders WHERE amount >= 0"
TASK = dict(
    testtype="stdin",
    question_title="Total",
    question_content="Add all integers on one line. Print their sum.",
    starter_code="",
)
ADD = "x = list(map(int, input().split()))\nprint(sum(x))"
OTHER = "x = list(map(int, input().split()))\nprint(sum(x, 0))"
MINIMUM = "x = list(map(int, input().split()))\nprint(min(x))"


def fixed_examples():
    """Run only the six literal fixtures in this file."""
    db = sqlite3.connect(":memory:")
    try:
        db.execute(SCHEMA)
        db.executemany(
            "INSERT INTO orders VALUES (?,?)", [(1, 3), (1, 5), (2, 0), (3, -5)]
        )
        sql = [db.execute(z).fetchall() == [(2,)] for z in [FIRST, SECOND, WRONG]]
    finally:
        db.close()
    py = []
    for z in [ADD, OTHER, MINIMUM]:
        values = []
        for text, expected in [("4 2 -3", "3"), ("0 2", "2")]:
            p = subprocess.run(
                [sys.executable, "-I", "-S", "-c", z],
                input=text + "\n",
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            values.append(p.stdout.strip() == expected)
        py.append(all(values))
    assert sql == py == [True, True, False]
    return sql, py


def build(sql, solo_sql, py, solo_py):
    def case(s):
        if s == "sql":
            return dict(
                bodies=[FIRST, SECOND],
                train=sql(SCHEMA, "shop", REQUEST, HINT, FIRST, SECOND),
                reversed=sql(SCHEMA, "shop", REQUEST, HINT, SECOND, FIRST),
                conflict=sql(SCHEMA, "shop", REQUEST, HINT, FIRST, WRONG),
                solo=solo_sql(SCHEMA, "shop", REQUEST, HINT),
            )
        return dict(
            bodies=[ADD, OTHER],
            train=py(TASK, ADD, OTHER),
            reversed=py(TASK, OTHER, ADD),
            conflict=py(TASK, ADD, MINIMUM),
            solo=solo_py(TASK),
        )

    return {s: case(s) for s in ("sql", "python")}
