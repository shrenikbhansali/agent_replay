"""Isolated scoring on Linux for pure functions with JSON inputs and outputs.

No home, project, devices, credentials, network, or answer keys in the guest.
The runner receives only an untrusted program, a function name and arguments.
The host compares bounded JSON values. No execution outside the guest.
"""

import json
import math
import subprocess
import tempfile

BWRAP = "/usr/bin/bwrap"
PYTHON = "/usr/bin/python3.9"
MAX = 1024 * 1024
RUNNER = r"""
import ctypes, errno, io, json, os, resource, sys
import collections, functools, itertools, math, re, random, string, heapq, bisect
from typing import *
from collections import Counter, defaultdict, deque
from functools import lru_cache, cache
from bisect import bisect_left, bisect_right
from math import *
lib=ctypes.CDLL("libseccomp.so.2")
ptr=ctypes.c_void_p
num=ctypes.c_int
u32=ctypes.c_uint32
def link(f,restype,*args):
    func=getattr(lib,f)
    func.restype=restype
    func.argtypes=list(args)
    return func
init=link("seccomp_init",ptr,u32)
rule=link("seccomp_rule_add",num,ptr,u32,num,ctypes.c_uint)
resolve=link("seccomp_syscall_resolve_name",num,ctypes.c_char_p)
load=link("seccomp_load",num,ptr)
ctx=init(0x00050000|errno.EPERM)
if not ctx:raise SystemExit(201)
for name in ("read write close fstat newfstatat stat lstat fcntl lseek getdents64 "
             "openat access readlink readlinkat getcwd brk mmap munmap mremap "
             "mprotect madvise getpid gettid getuid geteuid getgid getegid "
             "getrusage getrandom clock_gettime gettimeofday time rt_sigaction "
             "rt_sigreturn rt_sigprocmask sigaltstack futex sched_yield "
             "ioctl exit exit_group restart_syscall").split():
    nr=resolve(name.encode())
    if nr<0 or rule(ctx,0x7fff0000,nr,0)!=0: raise SystemExit(202)
for kind,maxval in [(resource.RLIMIT_CPU,3),(resource.RLIMIT_AS,512*1024*1024),
                    (resource.RLIMIT_FSIZE,1024*1024),(resource.RLIMIT_NOFILE,32),
                    (resource.RLIMIT_CORE,0)]:
    resource.setrlimit(kind,(maxval,maxval))
if load(ctx)!=0: raise SystemExit(203)
sys.stdout.write("READY\n")
sys.stdout.flush()
# No expected output values enter this interpreter.
pkt=json.loads(sys.stdin.buffer.read())
save=sys.stdout
sys.stdout=sys.stderr=io.StringIO()
random.seed(140708)
names={k:v for k,v in globals().copy().items() if not k.startswith('_') and k not in
      {"ctx","lib","rule","resolve","ptr","load","os","link","init","save","pkt","ctypes","resource"}}
names["__name__"]="solution"
fn=None
try:
    exec(compile(pkt["program"],"solution","exec"),names,names)
    fn=names[pkt["name"]]
except BaseException: pass
values=[]
for args in pkt["inputs"]:
    try:
        raw=json.dumps(fn(*args),allow_nan=False)
        if len(raw)>131072: raise ValueError()
        values.append([1,json.loads(raw)])
    except BaseException:
        values.append([0,None])
save.write(json.dumps(values,allow_nan=False))
save.flush()
"""


def equivalent(x, y, approx):
    if isinstance(x, bool) or isinstance(y, bool):
        return type(x) is type(y) and x == y
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(equivalent(a, b, approx) for a, b in zip(x, y))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(equivalent(x[k], y[k], approx) for k in x)
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if x == y:
            return True
        if not approx or (isinstance(x, int) and isinstance(y, int)):
            return False
        try:
            return math.isclose(x, y, rel_tol=1.0e-7, abs_tol=1.0e-7)
        except OverflowError:
            return False
    return x == y


def run(program, name, inputs):
    args = [
        BWRAP,
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr/lib64",
        "/usr/lib64",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--ro-bind",
        PYTHON,
        PYTHON,
        "--remount-ro",
        "/",
        "--chdir",
        "/",
        PYTHON,
        "-I",
        "-S",
        "-B",
        "-c",
        RUNNER,
    ]
    pkt = json.dumps(dict(program=program, name=name, inputs=inputs), allow_nan=False).encode()
    blank = [[0, None] for _ in inputs]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.run(
                args, input=pkt, stdout=out, stderr=err, timeout=6, env={}, close_fds=True
            )
        except subprocess.TimeoutExpired:
            return "timeout", blank
        out.seek(0)
        if out.read(6) != b"READY\n":
            err.seek(0)
            raise RuntimeError(("isolator failed before program", proc.returncode, err.read(400)))
        if proc.returncode != 0:
            return "crashed", blank
        try:
            rows = json.loads(out.read(MAX + 1))
            if (
                not isinstance(rows, list)
                or len(rows) != len(inputs)
                or any(
                    not isinstance(row, list) or len(row) != 2 or row[0] not in (0, 1) for row in rows
                )
            ):
                return "invalid", blank
        except (ValueError, RecursionError, UnicodeDecodeError):
            return "invalid", blank
        return "returned", rows


def grade(code, case):
    status, values = run(code, case["name"], case["inputs"])
    results = {"status": status, "n": len(values), "errors": sum(v[0] != 1 for v in values)}
    for approx in [True, False]:
        try:
            flags = [
                int(v[0] == 1 and equivalent(v[1], y, approx))
                for v, y in zip(values, case["outputs"], strict=True)
            ]
        except RecursionError:
            flags = [0] * len(values)
        assert len(flags) >= 6
        results["pass" if approx else "strict"] = int(all(flags))
        if approx:
            results.update(visible=int(all(flags[:2])), further=int(all(flags[2:])), hits=sum(flags))
    return results


def smoke():
    vals = list(range(6))
    case = dict(name="example", inputs=[[i] for i in vals], outputs=[i * i for i in vals])
    assert grade("def example(x): return x*x", case)["pass"]
    assert grade("def example(x): return x", case)["visible"]
    assert not grade("def example(x): return x", case)["further"]
    assert not grade("def example(x): return 1//0", case)["pass"]
    assert not grade("def example(x): ???", case)["pass"]
    assert grade("import fractions\ndef example(x): return float(fractions.Fraction(x*x))", case)[
        "pass"
    ]
    # Test the observed guest environment without involving an external system.
    status, row = run(
        'import os\ndef view(): return [os.path.exists("/home"),os.path.exists("/storage"),os.path.exists("/proc"),os.path.exists("/tmp")]',
        "view",
        [[]],
    )
    assert status == "returned" and row == [[1, [False] * 4]], (status, row)
    assert equivalent([1, 0.999999999], [1, 1], True) and not equivalent(1, True, True)
    print("Isolated function tests passed")


if __name__ == "__main__":
    smoke()
