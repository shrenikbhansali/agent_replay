"""Run EvalPlus parquet assertions for one extracted function per isolated guest.

Only the test for this task and one submitted program enter the sandbox.
No answer bank, working directory, credentials, labels for other programs,
network, or writable host files are mounted. See python_eval for the system
calls and process limits. These guests never serve model requests.
"""

import json
import subprocess
import tempfile
from . import python_eval as iso

# Reuse the same namespace and seccomp controls as the APPS study. The
# parquet tests need NumPy. Import the system package before the filter.
HEADER, marker, _ = iso.RUNNER.partition("# No expected output values")
assert marker and "if load(ctx)!=0:" in HEADER
GUEST = (
    HEADER.replace("RLIMIT_CPU,3", "RLIMIT_CPU,12").replace(
        "lib=ctypes.CDLL",
        """sys.path.append("/usr/lib64/python3.9/site-packages")
import numpy as np
lib=ctypes.CDLL""",
    )
    + r"""
pkt=json.loads(sys.stdin.buffer.read())
saved=sys.stdout
sys.stdout=sys.stderr=io.StringIO()
random.seed(140708)
np.random.seed(140708)
scope={"__name__":"submission"}
exec("from typing import *", scope, scope)
out="invalid"
try:
    exec(compile(pkt["program"],"submission","exec"),scope,scope)
    f=scope[pkt["name"]]
    if callable(f):
        out="fail"
        harness={"__name__":"evalplus"}
        if pkt["dataset"]=="mbppplus":
            harness[pkt["name"]]=f
        exec(compile(pkt["suite"],"evalplus","exec"),harness,harness)
        if pkt["dataset"]=="humanevalplus":
            harness["check"](f)
        out="pass"
except BaseException:
    pass
saved.write(out+"\n")
saved.flush()
"""
)


def evaluate(code, case):
    assert case["name"].isidentifier() and case["dataset"] in (
        "humanevalplus",
        "mbppplus",
    )
    args = [
        iso.BWRAP,
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--ro-bind",
        "/usr/lib64",
        "/usr/lib64",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--ro-bind",
        iso.PYTHON,
        iso.PYTHON,
        "--remount-ro",
        "/",
        "--chdir",
        "/",
        iso.PYTHON,
        "-I",
        "-S",
        "-B",
        "-c",
        GUEST,
    ]
    packet = json.dumps(
        dict(
            program=code,
            name=case["name"],
            dataset=case["dataset"],
            suite=case["suite"],
        )
    ).encode()
    with tempfile.TemporaryFile() as dst, tempfile.TemporaryFile() as err:
        try:
            worker = subprocess.run(
                args,
                input=packet,
                timeout=20,
                stdout=dst,
                stderr=err,
                env={},
                close_fds=True,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        dst.seek(0)
        if dst.read(6) != b"READY\n":
            err.seek(0)
            raise RuntimeError(
                ("guest failed during setup", worker.returncode, err.read(560))
            )
        if worker.returncode != 0:
            return "crashed"
        raw = dst.read(60)
        for key in ("pass", "fail", "invalid"):
            if raw == (key + "\n").encode():
                return key
        return "invalid"


def smoke():
    for ds in ("humanevalplus", "mbppplus"):
        suite = "import numpy as np\nassert np.allclose(inc(1),2)"
        if ds == "humanevalplus":
            suite = (
                "import numpy as np\ndef check(inc):\n    assert np.allclose(inc(1),2)"
            )
        setup = dict(name="inc", dataset=ds, suite=suite)
        assert evaluate("def inc(x):return x+1", setup) == "pass"
        assert evaluate("def inc(x):return x", setup) == "fail"
        assert evaluate("def other(x):return x+1", setup) == "invalid"
        assert evaluate("pass", setup) == "invalid"


if __name__ == "__main__":
    smoke()
    print("isolated function evaluation ready")
