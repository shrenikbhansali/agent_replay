"""D0 isolated APPS/TACO interface checks. No changes to the historical grader."""

import json
import os
from . import python_eval as runner

# This source is evaluated only by the existing isolated guest. Programs never
# receive expected answers, paths to local test cases or ambient credentials.
STDIN = """
def _run_case(source):
    incoming=io.TextIOWrapper(io.BytesIO(source.encode("utf-8")),encoding="utf-8")
    buf=io.BytesIO()
    output=io.TextIOWrapper(buf,encoding="utf-8",write_through=True)
    old=sys.stdin,sys.stdout,sys.stderr
    sys.stdin,sys.stdout,sys.stderr=incoming,output,io.StringIO()
    scope={"__name__":"__main__"}
    try:
        try:
            exec(compile(_source,"submission","exec"),scope,scope)
        except SystemExit as stop:
            if stop.code not in (None,0): raise
        output.flush()
        return buf.getvalue().decode("utf-8")
    finally:
        sys.stdin,sys.stdout,sys.stderr=old
"""


def clean(text):
    if not isinstance(text, str):
        raise ValueError("standard output must be text")
    return "\n".join(
        s.rstrip() for s in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ).rstrip("\n")


def hidden(cases, statement):
    """Conservative input-only example exclusion and contradiction detection."""
    seen = {}
    for x, y in cases:
        ident = clean(x)
        if seen.setdefault(ident, clean(y)) != clean(y):
            raise ValueError("contradictory expected output")
    if len(seen) < 3:
        raise ValueError("insufficient distinct checks")
    text = " ".join(statement.split())
    out = [(x, y) for x, y in seen.items() if " ".join(x.split()) not in text]
    if not out:
        raise ValueError("no held-out input")
    return out


def grade(program, mode, inputs, outputs, name=None):
    if (
        not os.environ.get("SLURM_JOB_ID")
        or os.environ.get("SLURM_JOB_PARTITION") != "ice-cpu"
    ):
        raise RuntimeError("use an isolated ICE CPU job")
    if not inputs or len(inputs) != len(outputs):
        raise ValueError("invalid checks")
    if mode == "stdin":
        text = "_source=" + repr(program) + "\n" + STDIN
        args = [[x] for x in inputs]
        fn = "_run_case"
    elif mode in ("class", "function"):
        if not name or not name.isidentifier() or name.startswith("__"):
            raise ValueError("bad function")
        text = program
        if mode == "class":
            text += (
                "\ndef _method(*xs): return getattr(Solution(),"
                + repr(name)
                + ")(*xs)\n"
            )
        fn = name if mode == "function" else "_method"
        args = inputs
    else:
        raise ValueError(mode)
    status, raw = runner.run(text, fn, args)
    flags = []
    for (ok, v), answer in zip(raw, outputs, strict=True):
        if mode == "stdin":
            valid = ok and isinstance(v, str) and clean(v) == clean(answer)
        else:
            valid = ok and runner.equivalent(v, answer, True)
        flags.append(bool(valid))
    return dict(status=status, n=len(flags), hits=sum(flags), passed=all(flags))


def fixtures():
    runner.smoke()
    inp = ["8\n5\n", "9\n2\n", "75\n18\n"]
    answers = ["13", "11", "93"]
    checks = [
        ("print(int(input())+int(input()))", True),
        (
            "import sys\nprint(sum(map(int,sys.stdin.buffer.read().split())))\nsys.exit(0)",
            True,
        ),
        ("print(int(input())+int(input()),end='  \\r\\n')", True),
        ("print(int(input())-int(input()))", False),
        ("print(13)", False),
        ("print('')\nraise ValueError()", False),
        ("print('", False),
    ]
    for code, ok in checks:
        assert grade(code, "stdin", inp, answers)["passed"] == ok
    for mode, code in [
        ("function", "def f(x,y):return x+y"),
        ("class", "class Solution:\n def f(self,x,y):return x+y"),
    ]:
        assert grade(code, mode, [[1, 3], [2, 9]], [4, 11], "f")["passed"]
        assert not grade(code, mode, [[1, 3], [2, 9]], [4, 12], "f")["passed"]
    assert hidden(list(zip(inp, answers)), "Input:\n8\n5\nOutput:\n13") == [
        ("9\n2", "11"),
        ("75\n18", "93"),
    ]
    try:
        hidden(list(zip(inp, answers)) + [(inp[0], "no")], "question")
    except ValueError:
        pass
    else:
        raise AssertionError("contradiction accepted")
    slow = grade("while True: pass", "stdin", inp, answers)
    assert not slow["passed"] and slow["status"] in ("timeout", "crashed"), slow
    print(
        json.dumps(
            dict(
                job=os.environ["SLURM_JOB_ID"],
                standard=len(checks),
                functions=2,
                classes=2,
                example_exclusion=True,
                contradiction=True,
                loop=slow["status"],
            )
        )
    )


if __name__ == "__main__":
    fixtures()
