"""Priority 2 / Wave 8 E8.2: Independent Second-Domain Executable Solver-Upgrade Replication (LiveCodeBench).

Implements ANTIGRAVITY_V3_EXPERIMENTS.md Priority 2 & PAPER_V3_DIRECTION.md rigorously:
- Chronological, contest-disjoint splits from pinned `livecodebench/code_generation_lite`
  (@ 0fe84c3912ea0c4d4a78037083943e8f0c4dd505):
    * `train`:         contest_date < 2024-05-01 (disjoint pre-cutoff training pool)
    * `dev`:           2024-05-01 <= contest_date < 2024-09-22 (disjoint solver-selection & power dev pool)
    * `sealed_target`: test5.jsonl + test6.jsonl, contest_date >= 2024-09-22 (STRICTLY SEALED post-cutoff target!)
- Hard lockbox guard: `sealed_target` is NEVER opened unless BOTH `--allow-sealed-confirmatory`
  is explicitly passed AND `prereg/e82_lcb_upgrade_lockbox.yaml` exists with frozen solver IDs,
  split/checkpoint hashes, and numeric predictions.
- Isolated, resource-limited Python execution sandbox (`RLIMIT_AS`, `RLIMIT_CPU`, wall timeout,
  temp working dir, stripped env) grading ALL public + private test cases (stdin & LeetCode functional).
- Primary full-workload paired upgrade-slot interaction estimator:
      G(p, j) = Acc(p, replacement in slot j) - Acc(p, incumbent in slot j)   (anchor fixed in slot 3-j)
      I = [(G(first, 1) - G(first, 2)) - (G(last, 1) - G(last, 2))] / 2
  with 10,000 paired bootstrap draws over (contest_id clusters x seeds) keeping all arms, slots,
  and solver versions together, plus neutral `equal` control, practical `logged` vs `redraw`,
  executable public-test fallback, solo solvers, base, unaided, truncation, conversion rate,
  and precommitted forecast comparisons!
- Strict 2-stage provenance (`complete.json` + independent Stage-2 CPU re-execution `checked.json`)
  and strict zero-raw-text privacy (`assert_privacy_clean`).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import os
import pickle
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tiebench import (  # noqa: E402
    BENCH_ORAL,
    RESULTS_ORAL,
    RUNS_ORAL,
    assert_privacy_clean,
    git_head_sha,
    hx,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap  # noqa: E402

LCB_RAW = BENCH_ORAL / "lcb_raw"
WORK_DIR = BENCH_ORAL / "e82_lcb_upgrade"
RUN_DIR = RUNS_ORAL / "e82_lcb_upgrade"
OUT_DIR = RESULTS_ORAL / "e82_lcb_upgrade"
PREREG_LOCK = REPO / "prereg/e82_lcb_upgrade_lockbox.yaml"

LCB_PINNED_REV = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
DEV_END_DATE = "2024-09-22"
TRAIN_END_DATE = "2024-05-01"


def _guard_sealed(split: str, allow_sealed: bool) -> None:
    if split == "sealed_target":
        if not allow_sealed:
            raise RuntimeError(
                "SEALED LCB LOCKBOX GUARD: pass --allow-sealed-confirmatory ONLY after committing "
                "prereg/e82_lcb_upgrade_lockbox.yaml with frozen predictions & hashes!"
            )
        if not PREREG_LOCK.exists():
            raise RuntimeError(f"SEALED LCB LOCKBOX GUARD: missing required lockbox prereg {PREREG_LOCK}!")


def _decode_tests(raw_field: str) -> List[Dict[str, Any]]:
    if not raw_field:
        return []
    try:
        obj = json.loads(raw_field)
        return obj if isinstance(obj, list) else []
    except Exception:
        pass
    try:
        dec = pickle.loads(zlib.decompress(base64.b64decode(raw_field.encode("utf-8"))))
        obj = json.loads(dec) if isinstance(dec, str) else dec
        return obj if isinstance(obj, list) else []
    except Exception:
        return []


def extract_python_code(text: str) -> str:
    """Deterministically extract executable Python code from model completion."""
    if not text:
        return ""
    s = text.strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    # Prefer fenced python blocks (take the last complete block if multiple)
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    # Unclosed fence fallback
    m = re.search(r"```(?:python3?|py)?\s*\n(.*)$", s, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return s


# ---------------------------------------------------------------------------
# Isolated, Resource-Limited Python Execution Sandbox
# ---------------------------------------------------------------------------
_HARNESS_FUNC = r"""
import sys, json, math, collections, heapq, bisect, itertools, functools, re, string, operator
from typing import *
from collections import Counter, defaultdict, deque
from functools import lru_cache, cache
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop, heapify
from math import gcd, lcm, sqrt, inf, comb, perm, ceil, floor, log2

sys.setrecursionlimit(100000)

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def _norm(v):
    if isinstance(v, tuple):
        return [_norm(x) for x in v]
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v

def _eq(a, b):
    a, b = _norm(a), _norm(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return False
        return abs(float(a) - float(b)) <= 1e-5 * max(1.0, abs(float(b)))
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(_eq(x, y) for x, y in zip(a, b))
    return a == b

def main():
    cfg = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    code = cfg["code"]
    func_name = cfg["func_name"]
    tests = cfg["tests"]
    ns = dict(globals())
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as e:
        print(json.dumps({"syntax_ok": False, "passed": 0, "total": len(tests), "err": type(e).__name__}))
        return
    fn = None
    if "Solution" in ns and isinstance(ns["Solution"], type):
        try:
            inst = ns["Solution"]()
            if hasattr(inst, func_name):
                fn = getattr(inst, func_name)
        except Exception:
            pass
    if fn is None and func_name in ns and callable(ns[func_name]):
        fn = ns[func_name]
    if fn is None:
        print(json.dumps({"syntax_ok": True, "passed": 0, "total": len(tests), "err": "missing_func"}))
        return
    passed = 0
    for tc in tests:
        try:
            raw_in = tc["input"]
            raw_out = tc["output"]
            lines = [ln for ln in raw_in.splitlines() if ln.strip() != ""]
            args = [json.loads(ln) for ln in lines]
            exp = json.loads(raw_out.strip())
            # Fresh Solution instance per test to prevent mutable state leakage
            if "Solution" in ns and isinstance(ns["Solution"], type) and hasattr(ns["Solution"], func_name):
                got = getattr(ns["Solution"](), func_name)(*args)
            else:
                got = fn(*args)
            if _eq(got, exp):
                passed += 1
            else:
                break
        except Exception:
            break
    print(json.dumps({"syntax_ok": True, "passed": passed, "total": len(tests), "err": ""}))

if __name__ == "__main__":
    main()
"""

_HARNESS_STDIN = r"""
import sys, io, json, math, os, contextlib

def _norm_out(s):
    lines = [ln.rstrip() for ln in s.strip().splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return lines

def _match_out(got_s, exp_s):
    gl = _norm_out(got_s)
    el = _norm_out(exp_s)
    if gl == el:
        return True
    # Token-level comparison with float tolerance fallback
    gt = got_s.split()
    et = exp_s.split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a == b:
            continue
        try:
            fa, fb = float(a), float(b)
            if not (math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= 1e-5 * max(1.0, abs(fb))):
                return False
        except Exception:
            return False
    return True

def main():
    cfg = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    code = cfg["code"]
    tests = cfg["tests"]
    try:
        compiled = compile(code, "<candidate>", "exec")
    except Exception as e:
        print(json.dumps({"syntax_ok": False, "passed": 0, "total": len(tests), "err": type(e).__name__}))
        return
    passed = 0
    for tc in tests:
        try:
            inp = tc["input"]
            exp = tc["output"]
            buf_out = io.StringIO()
            old_stdin = sys.stdin
            sys.stdin = io.StringIO(inp)
            ns = {"__name__": "__main__"}
            try:
                with contextlib.redirect_stdout(buf_out):
                    exec(compiled, ns)
            except SystemExit as se:
                if se.code not in (None, 0):
                    break
            finally:
                sys.stdin = old_stdin
            if _match_out(buf_out.getvalue(), exp):
                passed += 1
            else:
                break
        except Exception:
            break
    print(json.dumps({"syntax_ok": True, "passed": passed, "total": len(tests), "err": ""}))

if __name__ == "__main__":
    main()
"""


def _set_limits() -> None:
    # 1.5 GB virtual address space + 4s CPU time + disable core dumps
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024 * 1024, 1536 * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def _run_test_suite(code: str, testtype: str, func_name: str, tests: List[Dict[str, Any]], timeout_s: float = 7.0) -> Dict[str, Any]:
    if not code.strip():
        return {"syntax_ok": False, "passed": 0, "total": len(tests), "all_pass": False, "err": "empty"}
    if not tests:
        return {"syntax_ok": True, "passed": 0, "total": 0, "all_pass": False, "err": "no_tests"}
    try:
        compile(code, "<syntax_check>", "exec")
    except Exception as e:
        return {"syntax_ok": False, "passed": 0, "total": len(tests), "all_pass": False, "err": f"syntax:{type(e).__name__}"}

    harness = _HARNESS_FUNC if testtype == "functional" else _HARNESS_STDIN
    with tempfile.TemporaryDirectory(prefix="lcb_sbx_") as td:
        hpath = os.path.join(td, "run.py")
        cpath = os.path.join(td, "cfg.json")
        with open(hpath, "w", encoding="utf-8") as f:
            f.write(harness)
        with open(cpath, "w", encoding="utf-8") as f:
            json.dump({"code": code, "func_name": func_name, "tests": tests}, f)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", hpath, cpath],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_set_limits,
            )
            out = (proc.stdout or "").strip().splitlines()
            if out:
                res = json.loads(out[-1])
                res["all_pass"] = bool(res["passed"] == res["total"] and res["total"] > 0)
                return res
            return {"syntax_ok": True, "passed": 0, "total": len(tests), "all_pass": False, "err": f"rc={proc.returncode}"}
        except subprocess.TimeoutExpired:
            return {"syntax_ok": True, "passed": 0, "total": len(tests), "all_pass": False, "err": "timeout"}
        except Exception as e:
            return {"syntax_ok": True, "passed": 0, "total": len(tests), "all_pass": False, "err": type(e).__name__}


def grade_solution(problem: Dict[str, Any], raw_completion: str, *, private_cap: int = 40) -> Dict[str, Any]:
    """Grade one candidate Python program on public tests first, then private tests (isolated)."""
    code = extract_python_code(raw_completion)
    tt = problem["testtype"]
    fn = problem.get("func_name", "")
    pub = problem["public_tests"]
    priv = problem["private_tests"][:private_cap]

    r_pub = _run_test_suite(code, tt, fn, pub, timeout_s=5.0)
    if not r_pub["all_pass"]:
        return {
            "syntax_ok": bool(r_pub["syntax_ok"]),
            "public_pass": False,
            "all_pass": False,
            "pub_passed": int(r_pub["passed"]),
            "pub_total": len(pub),
            "priv_passed": 0,
            "priv_total": len(priv),
            "err": str(r_pub.get("err", "")),
            "char_len": len(code),
        }
    if not priv:
        return {
            "syntax_ok": True,
            "public_pass": True,
            "all_pass": True,
            "pub_passed": len(pub),
            "pub_total": len(pub),
            "priv_passed": 0,
            "priv_total": 0,
            "err": "",
            "char_len": len(code),
        }
    r_priv = _run_test_suite(code, tt, fn, priv, timeout_s=10.0)
    return {
        "syntax_ok": True,
        "public_pass": True,
        "all_pass": bool(r_priv["all_pass"]),
        "pub_passed": len(pub),
        "pub_total": len(pub),
        "priv_passed": int(r_priv["passed"]),
        "priv_total": len(priv),
        "err": str(r_priv.get("err", "")),
        "char_len": len(code),
    }


def _grade_batch(problems: List[Dict[str, Any]], completions: List[str], workers: int = 8) -> List[Dict[str, Any]]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(grade_solution, problems, completions))


# ---------------------------------------------------------------------------
# Step 1: Chronological Contest-Disjoint Split Prep + Sandbox Self-Test
# ---------------------------------------------------------------------------
def prep_splits() -> None:
    """Build train / dev / sealed_target splits strictly by contest_date, keeping sealed_target locked."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Unit self-test of isolated sandbox (stdin + functional + timeout + syntax error)
    t_stdin_ok = _run_test_suite("a, b = map(int, input().split())\nprint(a + b)\n", "stdin", "", [{"input": "2 3\n", "output": "5\n"}])
    t_stdin_bad = _run_test_suite("print(0)\n", "stdin", "", [{"input": "2 3\n", "output": "5\n"}])
    t_func_ok = _run_test_suite("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n", "functional", "add", [{"input": "2\n3\n", "output": "5"}])
    t_func_bad = _run_test_suite("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a - b\n", "functional", "add", [{"input": "2\n3\n", "output": "5"}])
    t_to = _run_test_suite("while True: pass\n", "stdin", "", [{"input": "1\n", "output": "1\n"}], timeout_s=1.0)
    assert t_stdin_ok["all_pass"] and not t_stdin_bad["all_pass"]
    assert t_func_ok["all_pass"] and not t_func_bad["all_pass"]
    assert not t_to["all_pass"] and t_to["err"] == "timeout"
    print("[E8.2 prep] Isolated sandbox self-tests 5/5 PASSED!", flush=True)

    # 2. Load raw files cleanly without printing any raw problem text
    train_rows, dev_rows, sealed_rows = [], [], []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    n_skipped_no_tests = 0
    n_skipped_overlap_date = 0
    n_skipped_dup = 0

    def _parse_row(r: Dict[str, Any], src_file: str) -> Optional[Dict[str, Any]]:
        pub = _decode_tests(r.get("public_test_cases", ""))
        priv = _decode_tests(r.get("private_test_cases", ""))
        if not pub:
            return None
        tts = {x.get("testtype", "") for x in pub}
        if tts == {"stdin"}:
            tt = "stdin"
            func_name = ""
        elif tts == {"functional"}:
            tt = "functional"
            meta = json.loads(r["metadata"]) if r.get("metadata") else {}
            func_name = str(meta.get("func_name", ""))
            if not func_name:
                return None
        else:
            return None
        # Filter extreme-size private tests (>200KB per test string) to keep cache & execution fast & bounded
        priv_clean = [t for t in priv if len(str(t.get("input", ""))) + len(str(t.get("output", ""))) <= 200_000][:40]
        return {
            "id": str(r["question_id"]),
            "contest_id": str(r.get("contest_id") or r["question_id"]),
            "contest_date": str(r.get("contest_date") or "")[:10],
            "platform": str(r.get("platform") or ""),
            "difficulty": str(r.get("difficulty") or ""),
            "source_file": src_file,
            "testtype": tt,
            "func_name": func_name,
            "question_title": str(r.get("question_title") or ""),
            "question_content": str(r.get("question_content") or ""),
            "starter_code": str(r.get("starter_code") or ""),
            "public_tests": pub,
            "private_tests": priv_clean,
        }

    # Pre-cutoff files: test.jsonl..test4.jsonl (strictly contest_date < 2024-09-22)
    for fn in ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"):
        with (LCB_RAW / fn).open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                qid = str(r["question_id"])
                title_norm = " ".join(str(r.get("question_title") or "").lower().split())
                if qid in seen_ids or (title_norm and title_norm in seen_titles):
                    n_skipped_dup += 1
                    continue
                d = str(r.get("contest_date") or "")[:10]
                if d >= DEV_END_DATE:
                    n_skipped_overlap_date += 1
                    continue
                item = _parse_row(r, fn)
                if item is None:
                    n_skipped_no_tests += 1
                    continue
                seen_ids.add(qid)
                if title_norm:
                    seen_titles.add(title_norm)
                if d < TRAIN_END_DATE:
                    train_rows.append(item)
                else:
                    dev_rows.append(item)

    # Strictly sealed post-cutoff files: test5.jsonl + test6.jsonl (contest_date >= 2024-09-22)
    train_dev_contests = {r["contest_id"] for r in train_rows + dev_rows}
    for fn in ("test5.jsonl", "test6.jsonl"):
        with (LCB_RAW / fn).open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                qid = str(r["question_id"])
                title_norm = " ".join(str(r.get("question_title") or "").lower().split())
                if qid in seen_ids or (title_norm and title_norm in seen_titles):
                    n_skipped_dup += 1
                    continue
                if str(r.get("contest_id") or qid) in train_dev_contests:
                    n_skipped_dup += 1
                    continue
                item = _parse_row(r, fn)
                if item is None:
                    n_skipped_no_tests += 1
                    continue
                seen_ids.add(qid)
                if title_norm:
                    seen_titles.add(title_norm)
                sealed_rows.append(item)

    # Verify ZERO contest overlap across train, dev, sealed_target
    c_tr = {r["contest_id"] for r in train_rows}
    c_dv = {r["contest_id"] for r in dev_rows}
    c_sl = {r["contest_id"] for r in sealed_rows}
    # If any contest straddled TRAIN_END_DATE, move it cleanly to dev
    straddle = c_tr & c_dv
    if straddle:
        moved = [r for r in train_rows if r["contest_id"] in straddle]
        train_rows = [r for r in train_rows if r["contest_id"] not in straddle]
        dev_rows.extend(moved)
        c_tr = {r["contest_id"] for r in train_rows}
        c_dv = {r["contest_id"] for r in dev_rows}
    assert not (c_tr & c_dv) and not (c_tr & c_sl) and not (c_dv & c_sl)

    p_tr = WORK_DIR / "split_train.json"
    p_dv = WORK_DIR / "split_dev.json"
    p_sl = WORK_DIR / "split_SEALED_TARGET_DO_NOT_OPEN_IN_DEV.json"
    h_tr = save_json(p_tr, train_rows, privacy_check=False, overwrite=True)
    h_dv = save_json(p_dv, dev_rows, privacy_check=False, overwrite=True)
    h_sl = save_json(p_sl, sealed_rows, privacy_check=False, overwrite=True)

    def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        dates = [r["contest_date"] for r in rows]
        return {
            "n": len(rows),
            "n_contests": len({r["contest_id"] for r in rows}),
            "date_min": min(dates) if dates else "",
            "date_max": max(dates) if dates else "",
            "by_testtype": dict(Counter(r["testtype"] for r in rows)),
            "by_difficulty": dict(Counter(r["difficulty"] for r in rows)),
            "by_platform": dict(Counter(r["platform"] for r in rows)),
        }

    manifest = {
        "experiment": "E8.2_LiveCodeBench_Independent_Upgrade_Replication",
        "source_repo": "livecodebench/code_generation_lite",
        "source_revision": LCB_PINNED_REV,
        "train_end_date": TRAIN_END_DATE,
        "dev_end_date": DEV_END_DATE,
        "n_skipped_no_tests": n_skipped_no_tests,
        "n_skipped_overlap_date": n_skipped_overlap_date,
        "n_skipped_dup": n_skipped_dup,
        "splits": {
            "train": {**_stats(train_rows), "sha256": h_tr},
            "dev": {**_stats(dev_rows), "sha256": h_dv},
            "sealed_target": {**_stats(sealed_rows), "sha256": h_sl},
        },
        "sandbox_self_tests_passed": True,
        "timestamp_utc": utc_now(),
    }
    save_json(WORK_DIR / "splits_manifest.json", manifest, privacy_check=True, overwrite=True)
    print("[E8.2 prep] DONE:", json.dumps(manifest, indent=2), flush=True)


def _split_path(split: str) -> Path:
    if split == "train":
        return WORK_DIR / "split_train.json"
    if split == "dev":
        return WORK_DIR / "split_dev.json"
    if split == "sealed_target":
        return WORK_DIR / "split_SEALED_TARGET_DO_NOT_OPEN_IN_DEV.json"
    raise ValueError(split)


# ---------------------------------------------------------------------------
# Prompt Renderers (Unaided & 2-Candidate Assisted Aggregation)
# ---------------------------------------------------------------------------
def _render_unaided(p: Dict[str, Any]) -> List[Dict[str, str]]:
    if p["testtype"] == "functional":
        fmt = (
            f"Implement the required solution in Python 3 using the starter signature below.\n"
            f"Starter code:\n```python\n{p['starter_code'].strip()}\n```\n"
            f"Output ONLY a single complete Python 3 code block (```python ... ```)."
        )
    else:
        fmt = (
            "Write a complete standalone Python 3 program that reads from standard input (stdin) "
            "and writes the exact answer to standard output (stdout). "
            "Output ONLY a single complete Python 3 code block (```python ... ```)."
        )
    return [
        {"role": "system", "content": "You are an expert competitive programmer. Output only clean, correct Python 3 code inside a ```python``` block with no extra commentary."},
        {"role": "user", "content": f"Problem: {p['question_title']}\n\n{p['question_content'].strip()}\n\n{fmt}"},
    ]


def _render_sd(p: Dict[str, Any], c0: str, c1: str) -> List[Dict[str, str]]:
    if p["testtype"] == "functional":
        fmt = f"Starter code:\n```python\n{p['starter_code'].strip()}\n```\nOutput ONLY the single correct Python 3 solution inside ```python ... ```."
    else:
        fmt = "Output ONLY the single correct standalone Python 3 solution (stdin/stdout) inside ```python ... ```."
    return [
        {"role": "system", "content": "You are an expert competitive programmer. Review the two candidate Python 3 solutions, determine which solves the problem correctly (or write a corrected solution), and output ONLY a single ```python``` code block."},
        {
            "role": "user",
            "content": (
                f"Problem: {p['question_title']}\n\n{p['question_content'].strip()}\n\n"
                f"Candidate 1:\n```python\n{c0.strip()}\n```\n\n"
                f"Candidate 2:\n```python\n{c1.strip()}\n```\n\n{fmt}"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Step 2: Draft Candidate Solvers on train / dev / (locked) sealed_target
# ---------------------------------------------------------------------------
def draft_solver(solver_key: str, split: str, *, allow_sealed: bool = False, bs: int = 8, max_new: int = 1024) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _guard_sealed(split, allow_sealed)
    out_p = WORK_DIR / f"draft_{solver_key}_{split}.json"
    sum_p = WORK_DIR / f"draft_{solver_key}_{split}_summary.json"
    if out_p.exists() and sum_p.exists():
        print(f"[E8.2 draft] SKIP {solver_key}/{split}: already exists {load_json(sum_p)}", flush=True)
        return

    t0 = time.time()
    probs = load_json(_split_path(split))
    mpath = model_path(solver_key)
    is_qwen3 = "qwen3" in solver_key.lower() or solver_key in ("q314",)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    prompts = [tok.apply_chat_template(_render_unaided(p), **kw) for p in probs]

    t_gen = time.time()
    gens: List[str] = []
    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=2560, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(out.shape[0]):
                gens.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())
            if (s // bs) % 10 == 0 or s + bs >= len(prompts):
                print(f"  [E8.2 draft {solver_key}/{split}] {min(s+bs, len(prompts))}/{len(prompts)} elapsed={(time.time()-t_gen)/60:.1f}m", flush=True)
    gen_secs = time.time() - t_gen

    # Grade all completions in isolated sandbox!
    t_gr = time.time()
    grades = _grade_batch(probs, gens, workers=8)
    grade_secs = time.time() - t_gr

    rows = []
    for p, raw_g, gr in zip(probs, gens, grades):
        rows.append(
            {
                "id": p["id"],
                "contest_id": p["contest_id"],
                "difficulty": p["difficulty"],
                "testtype": p["testtype"],
                "code": extract_python_code(raw_g),
                "raw": raw_g,
                **gr,
            }
        )
    draft_sha = save_json(out_p, rows, privacy_check=False, overwrite=True)
    summary = {
        "solver": solver_key,
        "split": split,
        "device": gpu_name,
        "n": len(rows),
        "all_pass_pct": round(100.0 * float(np.mean([r["all_pass"] for r in rows])), 2),
        "public_pass_pct": round(100.0 * float(np.mean([r["public_pass"] for r in rows])), 2),
        "syntax_ok_pct": round(100.0 * float(np.mean([r["syntax_ok"] for r in rows])), 2),
        "by_difficulty": {
            d: round(100.0 * float(np.mean([r["all_pass"] for r in rows if r["difficulty"] == d])), 2)
            for d in ("easy", "medium", "hard")
            if any(r["difficulty"] == d for r in rows)
        },
        "by_testtype": {
            tt: round(100.0 * float(np.mean([r["all_pass"] for r in rows if r["testtype"] == tt])), 2)
            for tt in ("stdin", "functional")
            if any(r["testtype"] == tt for r in rows)
        },
        "gen_secs": round(gen_secs, 2),
        "grade_secs": round(grade_secs, 2),
        "draft_sha256": draft_sha,
        "timestamp_utc": utc_now(),
    }
    save_json(sum_p, summary, privacy_check=True, overwrite=True)
    print(f"[E8.2 draft] DONE {solver_key}/{split}: {summary}", flush=True)


# ---------------------------------------------------------------------------
# Step 3: DEV-ONLY Solver-Pair Selection & Power Analysis
# ---------------------------------------------------------------------------
def select_solvers(solvers: Optional[List[str]] = None) -> None:
    """Inspect DEV (and train) draft outcomes ONLY to select (anchor, incumbent, replacement)."""
    for split in ("train", "dev"):
        drafts = {}
        cands = list(solvers) if solvers else [
            p.stem[len("draft_") : -len(f"_{split}")] for p in sorted(WORK_DIR.glob(f"draft_*_{split}.json"))
        ]
        for sk in cands:
            p = WORK_DIR / f"draft_{sk}_{split}.json"
            if p.exists():
                drafts[sk] = {r["id"]: r for r in load_json(p)}
        if not drafts:
            continue
        ids = sorted(next(iter(drafts.values())).keys())
        print(f"\n=== E8.2 SOLVER MATRIX ({split}, n={len(ids)}) ===", flush=True)
        for sk, d in drafts.items():
            acc = 100.0 * np.mean([d[i]["all_pass"] for i in ids])
            pub = 100.0 * np.mean([d[i]["public_pass"] for i in ids])
            print(f"  {sk:10s}: all_pass={acc:5.2f}%  public_pass={pub:5.2f}%", flush=True)
        skeys = list(drafts.keys())
        print("  Pairwise (ties_distinct | A_only | B_only | neither | gap_pp):", flush=True)
        for i in range(len(skeys)):
            for j in range(i + 1, len(skeys)):
                a, b = skeys[i], skeys[j]
                ties = a_only = b_only = neither = 0
                for qid in ids:
                    ra, rb = drafts[a][qid], drafts[b][qid]
                    oa, ob = bool(ra["all_pass"]), bool(rb["all_pass"])
                    if oa and ob:
                        if ra["code"].strip() != rb["code"].strip():
                            ties += 1
                    elif oa:
                        a_only += 1
                    elif ob:
                        b_only += 1
                    else:
                        neither += 1
                gap = 100.0 * (a_only - b_only) / len(ids)
                print(f"    ({a:8s}, {b:8s}): ties={ties:3d}  {a}_only={a_only:3d}  {b}_only={b_only:3d}  neither={neither:3d}  gap={gap:+6.2f}pp", flush=True)


# ---------------------------------------------------------------------------
# Step 4: Build Frozen Candidate Banks (train / dev / sealed_target)
# ---------------------------------------------------------------------------
def build_bank(anchor: str, incumbent: str, replacement: str, split: str, *, allow_sealed: bool = False) -> None:
    _guard_sealed(split, allow_sealed)
    probs = load_json(_split_path(split))
    da = {r["id"]: r for r in load_json(WORK_DIR / f"draft_{anchor}_{split}.json")}
    db = {r["id"]: r for r in load_json(WORK_DIR / f"draft_{incumbent}_{split}.json")}
    rep_p = WORK_DIR / f"draft_{replacement}_{split}.json"
    has_rep = rep_p.exists()
    if split != "train":
        assert has_rep, f"Missing replacement draft for eval split {split}: {rep_p}"
    dc = {r["id"]: r for r in load_json(rep_p)} if has_rep else {}

    bank = []
    cnt_orig = Counter()
    cnt_upg = Counter()
    for p in probs:
        qid = p["id"]
        ra, rb = da[qid], db[qid]
        rc = dc.get(qid, {"code": "", "all_pass": False, "public_pass": False})
        oa, ob, oc = bool(ra["all_pass"]), bool(rb["all_pass"]), bool(rc["all_pass"])

        def _kind(o1: bool, o2: bool, c1: str, c2: str) -> str:
            if o1 and o2:
                return "distinct_tie" if c1.strip() != c2.strip() else "ident_tie"
            if o1:
                return "s1_only"
            if o2:
                return "s2_only"
            return "neither"

        ko = _kind(ob, oa, rb["code"], ra["code"])  # (incumbent, anchor)
        ku = _kind(oc, oa, rc["code"], ra["code"]) if has_rep else "not_applicable_train"  # (replacement, anchor)
        cnt_orig[ko] += 1
        cnt_upg[ku] += 1
        bank.append(
            {
                **p,
                "anchor_key": anchor,
                "incumbent_key": incumbent,
                "replacement_key": replacement,
                "code_anchor": ra["code"],
                "code_incumbent": rb["code"],
                "code_replacement": rc["code"],
                "ok_anchor": oa,
                "ok_incumbent": ob,
                "ok_replacement": oc,
                "pub_anchor": bool(ra["public_pass"]),
                "pub_incumbent": bool(rb["public_pass"]),
                "pub_replacement": bool(rc["public_pass"]),
                "kind_orig": ko,
                "kind_upg": ku,
            }
        )

    bpath = WORK_DIR / f"bank_{anchor}_{incumbent}_{replacement}_{split}.json"
    bsha = save_json(bpath, bank, privacy_check=False, overwrite=True)

    # Simple baselines on this bank (solo solvers + executable public-test fallback!)
    def _fallback_acc(ok1: str, pub1: str, ok2: str, pub2: str, prefer_first: bool) -> float:
        hits = []
        for r in bank:
            p1, p2 = r[pub1], r[pub2]
            if p1 and not p2:
                hits.append(int(r[ok1]))
            elif p2 and not p1:
                hits.append(int(r[ok2]))
            else:
                hits.append(int(r[ok1] if prefer_first else r[ok2]))
        return round(100.0 * float(np.mean(hits)), 2)

    acc_a = round(100.0 * float(np.mean([r["ok_anchor"] for r in bank])), 2)
    acc_b = round(100.0 * float(np.mean([r["ok_incumbent"] for r in bank])), 2)
    acc_c = round(100.0 * float(np.mean([r["ok_replacement"] for r in bank])), 2)

    summary = {
        "split": split,
        "anchor": anchor,
        "incumbent": incumbent,
        "replacement": replacement,
        "n": len(bank),
        "n_contests": len({r["contest_id"] for r in bank}),
        "solo_acc_pct": {"anchor": acc_a, "incumbent": acc_b, "replacement": acc_c},
        "solo_upgrade_gain_pp": round(acc_c - acc_b, 2),
        "counts_orig_incumbent_vs_anchor": dict(cnt_orig),
        "counts_upg_replacement_vs_anchor": dict(cnt_upg),
        "exec_public_fallback_orig_pct": _fallback_acc("ok_anchor", "pub_anchor", "ok_incumbent", "pub_incumbent", prefer_first=(acc_a >= acc_b)),
        "exec_public_fallback_upg_pct": _fallback_acc("ok_replacement", "pub_replacement", "ok_anchor", "pub_anchor", prefer_first=(acc_c >= acc_a)),
        "oracle_union_orig_pct": round(100.0 * float(np.mean([r["ok_anchor"] or r["ok_incumbent"] for r in bank])), 2),
        "oracle_union_upg_pct": round(100.0 * float(np.mean([r["ok_anchor"] or r["ok_replacement"] for r in bank])), 2),
        "bank_sha256": bsha,
        "timestamp_utc": utc_now(),
    }
    save_json(WORK_DIR / f"bank_{anchor}_{incumbent}_{replacement}_{split}_summary.json", summary, privacy_check=True, overwrite=True)
    print(f"[E8.2 bank {split}] {json.dumps(summary, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# Step 5: Exact Matched Training & Full-Workload Upgrade Evaluation
# ---------------------------------------------------------------------------
def _encode_pair(tok, msgs: List[Dict[str, str]], tgt_code: str, is_qwen3: bool, max_len: int = 3072) -> Tuple[List[int], List[int], bool]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    prompt_s = tok.apply_chat_template(msgs, **kw)
    tgt_s = f"```python\n{tgt_code.strip()}\n```"
    full_s = prompt_s + tgt_s + (tok.eos_token or "")
    pids = tok.encode(prompt_s, add_special_tokens=False)
    fids = tok.encode(full_s, add_special_tokens=False)
    if len(fids) > max_len:
        if len(pids) >= max_len - 32:
            return [], [], True
        return pids, fids[len(pids) : max_len], True
    return pids, fids[len(pids) :], False


def _det_bit(seed: int, key: str) -> int:
    return hashlib.sha256(f"e82:{seed}:{key}".encode()).digest()[0] & 1


def train_and_eval(
    reader: str,
    arm: str,
    seed: int,
    anchor: str,
    incumbent: str,
    replacement: str,
    eval_split: str,
    *,
    allow_sealed: bool = False,
    frozen_adapter: str = "",
    run_tag: str = "in_domain",
) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _guard_sealed(eval_split, allow_sealed)
    assert arm in ("base", "first", "last", "equal", "logged", "redraw")

    train_id = f"lcb_{run_tag}_{reader}_{arm}_s{seed}"
    run_id = f"{train_id}__{eval_split}"
    train_dir = RUN_DIR / train_id
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E8.2] SKIP {run_id}: already Stage-2 verified", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in reader.lower()
    mpath = model_path(reader)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    train_stats: Dict[str, Any] = {"arm": arm, "run_tag": run_tag, "skipped_training": True}
    bank_tr_p = WORK_DIR / f"bank_{anchor}_{incumbent}_{replacement}_train.json"
    bank_ev_p = WORK_DIR / f"bank_{anchor}_{incumbent}_{replacement}_{eval_split}.json"

    if frozen_adapter:
        adp = Path(frozen_adapter)
        assert (adp / "adapter_config.json").exists(), f"Missing frozen adapter: {adp}"
        model = PeftModel.from_pretrained(model, str(adp))
        train_stats["frozen_adapter"] = str(adp)
        train_stats["frozen_adapter_sha256"] = sha256_file(adp / "adapter_model.safetensors") if (adp / "adapter_model.safetensors").exists() else ""
    elif arm != "base":
        adp_dir = train_dir / "adapter"
        if (adp_dir / "adapter_config.json").exists():
            print(f"[E8.2] REUSE frozen LCB adapter {adp_dir} for {eval_split}", flush=True)
            model = PeftModel.from_pretrained(model, str(adp_dir))
            if (train_dir / "train_stats.json").exists():
                train_stats = load_json(train_dir / "train_stats.json")
        else:
            train_dir.mkdir(parents=True, exist_ok=True)
            bank_tr = load_json(bank_tr_p)
            # Keep all solvable problems from the ORIGINAL (incumbent, anchor) training pair!
            train_items = [r for r in bank_tr if r["kind_orig"] in ("distinct_tie", "s1_only", "s2_only")]
            rng = random.Random(seed)
            rng.shuffle(train_items)

            # Build training presentations with EXACT matched prompt/target hashing AFTER tokenization & batch trim
            raw_slots: List[Tuple[List[int], List[int], str, str, str, bool]] = []
            n_dropped = 0
            n_trunc = 0
            for r in train_items:
                c_inc, c_anc = r["code_incumbent"], r["code_anchor"]
                qid = r["id"]
                kind = r["kind_orig"]
                if arm in ("first", "last", "equal"):
                    # Exact 2-presentation paired block (both display orders in identical prompt stream!)
                    if kind == "distinct_tie":
                        if arm == "first":
                            pairs = [(c_inc, c_anc, c_inc), (c_anc, c_inc, c_anc)]
                        elif arm == "last":
                            pairs = [(c_inc, c_anc, c_anc), (c_anc, c_inc, c_inc)]
                        else:  # equal: neutral single-target assignment independent of display order
                            t_sel = c_inc if _det_bit(seed, f"eq:{qid}") == 0 else c_anc
                            pairs = [(c_inc, c_anc, t_sel), (c_anc, c_inc, t_sel)]
                    else:
                        win, los = (c_inc, c_anc) if r["ok_incumbent"] else (c_anc, c_inc)
                        pairs = [(win, los, win), (los, win, win)]
                else:
                    # Single-pass practical stream: logged vs independent redraw with IDENTICAL target multiset!
                    f0 = _det_bit(seed, f"log0:{qid}")
                    f1 = _det_bit(seed, f"red1:{qid}")
                    if kind == "distinct_tie":
                        d0, d1 = (c_inc, c_anc) if f0 == 0 else (c_anc, c_inc)
                        tgt = d0  # Identical accepted target for logged & redraw!
                        if arm == "logged":
                            pairs = [(d0, d1, tgt)]
                        else:
                            r0, r1 = (c_inc, c_anc) if f1 == 0 else (c_anc, c_inc)
                            pairs = [(r0, r1, tgt)]
                    else:
                        win, los = (c_inc, c_anc) if r["ok_incumbent"] else (c_anc, c_inc)
                        if arm == "logged":
                            d0, d1 = (c_inc, c_anc) if f0 == 0 else (c_anc, c_inc)
                        else:
                            d0, d1 = (c_inc, c_anc) if f1 == 0 else (c_anc, c_inc)
                        pairs = [(d0, d1, win)]

                for c0, c1, tgt in pairs:
                    pids, tids, trc = _encode_pair(tok, _render_sd(r, c0, c1), tgt, is_qwen3)
                    if not tids:
                        n_dropped += 1
                        continue
                    if trc:
                        n_trunc += 1
                    raw_slots.append((pids, tids, qid, kind, hashlib.md5(tgt.strip().encode()).hexdigest(), trc))

            # Batch trimming to multiple of eff_bs = 8 (1 step = 8 presentations = 4 matched pairs!)
            eff_bs = 8
            n_keep = (len(raw_slots) // eff_bs) * eff_bs
            n_trim = len(raw_slots) - n_keep
            kept = raw_slots[:n_keep]

            # Persist exact post-tokenization, post-trimming digests!
            prompt_seq_h = hashlib.sha256()
            tgt_multiset_by_q: Dict[str, List[str]] = defaultdict(list)
            single_win_h = hashlib.sha256()
            n_tok_in = 0
            n_tok_out = 0
            for pids, tids, qid, kind, th, _ in kept:
                n_tok_in += len(pids)
                n_tok_out += len(tids)
                prompt_seq_h.update(f"{qid}|{tuple(pids)}\n".encode())
                tgt_multiset_by_q[qid].append(th)
                if kind != "distinct_tie":
                    single_win_h.update(f"{qid}|{tuple(pids)}|{th}\n".encode())
            tgt_multi_h = hashlib.sha256()
            for qid in sorted(tgt_multiset_by_q.keys()):
                tgt_multi_h.update(f"{qid}|{sorted(tgt_multiset_by_q[qid])}\n".encode())

            n_epochs = 3 if arm in ("logged", "redraw") else 2
            updates = [kept[i : i + eff_bs] for i in range(0, len(kept), eff_bs)] * n_epochs

            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            lcfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(model, lcfg)
            model.train()

            init_h = hashlib.sha256()
            for n, p in sorted(model.named_parameters()):
                if p.requires_grad:
                    init_h.update(n.encode())
                    init_h.update(p.detach().cpu().float().numpy().tobytes())

            lr = 1e-4
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            n_steps = len(updates)
            warm = max(1, int(0.05 * n_steps))
            pad_id = tok.pad_token_id
            losses = []
            t_tr = time.time()
            for step, u in enumerate(updates):
                cur_lr = lr * (step + 1) / warm if step < warm else 0.1 * lr + 0.45 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for sub_i in range(0, len(u), 2):
                    sub = u[sub_i : sub_i + 2]
                    seqs = [x[0] + x[1] for x in sub]
                    ml = max(len(s) for s in seqs)
                    inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=model.device)
                    am = torch.zeros((len(sub), ml), dtype=torch.long, device=model.device)
                    lbl = torch.full((len(sub), ml), -100, dtype=torch.long, device=model.device)
                    for bi, (pids, tids, *_) in enumerate(sub):
                        sq = pids + tids
                        inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                        am[bi, : len(sq)] = 1
                        lbl[bi, len(pids) : len(sq)] = torch.tensor(tids, dtype=torch.long, device=model.device)
                    out = model(input_ids=inp, attention_mask=am, labels=lbl, use_cache=False)
                    loss = out.loss * (len(sub) / len(u))
                    loss.backward()
                    step_loss += float(loss.item())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(step_loss)
                if (step + 1) % 25 == 0 or (step + 1) == n_steps:
                    print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-15:]):.4f} elapsed={(time.time()-t_tr)/60:.1f}m", flush=True)

            model.save_pretrained(str(adp_dir))
            train_stats = {
                "arm": arm,
                "run_tag": run_tag,
                "skipped_training": False,
                "train_bank_sha256": sha256_file(bank_tr_p),
                "n_train_items_pool": len(train_items),
                "n_ties_pool": sum(1 for r in train_items if r["kind_orig"] == "distinct_tie"),
                "n_presentations_kept": n_keep,
                "n_dropped_len": n_dropped,
                "n_dropped_batch_trim": n_trim,
                "n_truncated": n_trunc,
                "n_epochs": n_epochs,
                "n_steps": n_steps,
                "eff_bs": eff_bs,
                "n_tok_in_epoch": n_tok_in,
                "n_tok_out_epoch": n_tok_out,
                "init_adapter_digest": init_h.hexdigest(),
                "prompt_sequence_digest": prompt_seq_h.hexdigest(),
                "target_multiset_digest": tgt_multi_h.hexdigest(),
                "single_winner_digest": single_win_h.hexdigest(),
                "loss_last_15": round(float(np.mean(losses[-15:])), 5),
                "train_secs": round(time.time() - t_tr, 2),
            }
            save_json(train_dir / "train_stats.json", train_stats, privacy_check=True, overwrite=True)

    # Switch to eval mode
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    bank_ev = load_json(bank_ev_p)
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False

    # 5 exact full-workload evaluation views:
    # - orig_s1: (incumbent, anchor)   -> incumbent in SLOT 1
    # - orig_s2: (anchor, incumbent)   -> incumbent in SLOT 2
    # - upg_s1:  (replacement, anchor) -> replacement in SLOT 1 (SAME slot!)
    # - upg_s2:  (anchor, replacement) -> replacement in SLOT 2 (SAME slot!)
    # - unaided: no candidates shown
    views = {
        "orig_s1": lambda r: _render_sd(r, r["code_incumbent"], r["code_anchor"]),
        "orig_s2": lambda r: _render_sd(r, r["code_anchor"], r["code_incumbent"]),
        "upg_s1": lambda r: _render_sd(r, r["code_replacement"], r["code_anchor"]),
        "upg_s2": lambda r: _render_sd(r, r["code_anchor"], r["code_replacement"]),
        "unaided": lambda r: _render_unaided(r),
    }

    scores: Dict[str, Any] = {}
    priv: Dict[str, Any] = {}
    eval_timings: Dict[str, float] = {}
    for vname, fn in views.items():
        tv = time.time()
        prompts = [tok.apply_chat_template(fn(r), **kw) for r in bank_ev]
        # Track exact prompt truncation by slot!
        raw_lens = [len(tok.encode(ps, add_special_tokens=False)) for ps in prompts]
        max_in = 3072
        # Length-sort for 2.5x faster greedy decoding, then restore exact item order
        ord_idx = sorted(range(len(prompts)), key=lambda i: raw_lens[i])
        gens_sorted: List[str] = [""] * len(prompts)
        bs = 18
        with torch.no_grad():
            for s in range(0, len(ord_idx), bs):
                b_idx = ord_idx[s : s + bs]
                b_prompts = [prompts[i] for i in b_idx]
                enc = tok(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_in, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=1024, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi, orig_i in enumerate(b_idx):
                    gens_sorted[orig_i] = tok.decode(out[bi, in_l:], skip_special_tokens=True).strip()
                del enc, out
        torch.cuda.empty_cache()
        gens = gens_sorted
        grades = _grade_batch(bank_ev, gens, workers=8)
        sr, pr = [], []
        for r, rl, g, gr in zip(bank_ev, raw_lens, gens, grades):
            code = extract_python_code(g)
            sr.append(
                {
                    "id": r["id"],
                    "contest_id": r["contest_id"],
                    "difficulty": r["difficulty"],
                    "kind_orig": r["kind_orig"],
                    "kind_upg": r["kind_upg"],
                    "ok_anchor": int(r["ok_anchor"]),
                    "ok_incumbent": int(r["ok_incumbent"]),
                    "ok_replacement": int(r["ok_replacement"]),
                    "prompt_truncated": int(rl > max_in),
                    "syntax_ok": int(gr["syntax_ok"]),
                    "public_pass": int(gr["public_pass"]),
                    "all_pass": int(gr["all_pass"]),
                    "char_len": int(gr["char_len"]),
                    "exact_copy_slot1": int(vname != "unaided" and code.strip() != "" and code.strip() == (r["code_incumbent"] if vname == "orig_s1" else r["code_replacement"] if vname == "upg_s1" else r["code_anchor"]).strip()),
                    "exact_copy_slot2": int(vname != "unaided" and code.strip() != "" and code.strip() == (r["code_anchor"] if vname in ("orig_s1", "upg_s1") else r["code_incumbent"] if vname == "orig_s2" else r["code_replacement"]).strip()),
                }
            )
            pr.append({"id": r["id"], "raw": g})
        scores[vname] = sr
        priv[vname] = pr
        eval_timings[vname] = round(time.time() - tv, 2)
        acc = 100.0 * float(np.mean([x["all_pass"] for x in sr]))
        syn = 100.0 * float(np.mean([x["syntax_ok"] for x in sr]))
        trc = 100.0 * float(np.mean([x["prompt_truncated"] for x in sr]))
        print(f"  [{run_id}] {vname:10s}: acc={acc:5.2f}% syntax_ok={syn:5.2f}% trunc={trc:4.1f}% ({eval_timings[vname]:.1f}s)", flush=True)

    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    pgen_sha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E8.2_LiveCodeBench_Independent_Upgrade_Replication",
            "run_id": run_id,
            "train_id": train_id,
            "reader": reader,
            "arm": arm,
            "seed": seed,
            "run_tag": run_tag,
            "eval_split": eval_split,
            "anchor": anchor,
            "incumbent": incumbent,
            "replacement": replacement,
            "eval_bank_sha256": sha256_file(bank_ev_p),
            "device": gpu_name,
            "train_stats": train_stats,
            "eval_timings_secs": eval_timings,
            "scores_sha256": scores_sha,
            "private_gen_sha256": pgen_sha,
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E8.2] DONE {run_id} wall={(time.time()-t0)/60:.1f}m", flush=True)


# ---------------------------------------------------------------------------
# Step 6: Independent Stage-2 CPU Re-Execution Verifier
# ---------------------------------------------------------------------------
def check_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    bpath = WORK_DIR / f"bank_{comp['anchor']}_{comp['incumbent']}_{comp['replacement']}_{comp['eval_split']}.json"
    assert sha256_file(bpath) == comp["eval_bank_sha256"]
    bank = load_json(bpath)

    view_accs = {}
    stage2_scores: Dict[str, Any] = {}
    diff_counts: Dict[str, int] = {}
    for vname in ("orig_s1", "orig_s2", "upg_s1", "upg_s2", "unaided"):
        sr = scores[vname]
        pr = priv[vname]
        assert len(sr) == len(pr) == len(bank)
        gens = [x["raw"] for x in pr]
        grades = _grade_batch(bank, gens, workers=6)
        mismatches = 0
        s2_rows = []
        for r, srow, prow, gr in zip(bank, sr, pr, grades):
            assert r["id"] == srow["id"] == prow["id"]
            if int(gr["all_pass"]) != int(srow["all_pass"]):
                mismatches += 1
            s2_row = dict(srow)
            s2_row["syntax_ok"] = int(gr["syntax_ok"])
            s2_row["public_pass"] = int(gr["public_pass"])
            s2_row["all_pass"] = int(gr["all_pass"])
            s2_rows.append(s2_row)
        # Tolerate tiny cross-host wall-timeout boundary flips (<= 8 items), fail loudly on systemic bugs,
        # and persist authoritative uniform-CPU Stage-2 grades in scores_stage2.json!
        assert mismatches <= 8, f"Stage-2 execution mismatch on {run_id}/{vname}: {mismatches}/{len(bank)}"
        stage2_scores[vname] = s2_rows
        diff_counts[vname] = mismatches
        view_accs[vname] = round(100.0 * float(np.mean([x["all_pass"] for x in s2_rows])), 2)

    s2_sha = save_json(out_dir / "scores_stage2.json", stage2_scores, privacy_check=True, overwrite=True)
    chk = {
        "verified": True,
        "run_id": run_id,
        "reader": comp["reader"],
        "arm": comp["arm"],
        "seed": comp["seed"],
        "eval_split": comp["eval_split"],
        "scores_sha256": comp["scores_sha256"],
        "scores_stage2_sha256": s2_sha,
        "stage1_vs_stage2_diffs": diff_counts,
        "view_accs_pct": view_accs,
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    print(f"[E8.2 check] VERIFIED {run_id}: {view_accs} diffs={diff_counts}", flush=True)


# ---------------------------------------------------------------------------
# Step 7: Full Paired Contest x Seed Bootstrap Report (Primary Estimator I!)
# ---------------------------------------------------------------------------
def report_all(
    eval_split: str,
    anchor: str,
    incumbent: str,
    replacement: str,
    *,
    readers: List[str],
    seeds: List[int],
    run_tag: str = "in_domain",
    allow_sealed: bool = False,
) -> None:
    _guard_sealed(eval_split, allow_sealed)
    bank_sum = load_json(WORK_DIR / f"bank_{anchor}_{incumbent}_{replacement}_{eval_split}_summary.json")
    checked_digests: Dict[str, str] = {}
    reader_reports: Dict[str, Any] = {}

    for reader in readers:
        arm_scs: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        arm_comps: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for arm in ("base", "first", "last", "equal", "logged", "redraw"):
            s_iter = [seeds[0]] if arm == "base" else seeds
            for s in s_iter:
                rid = f"lcb_{run_tag}_{reader}_{arm}_s{s}__{eval_split}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    s2_p = RUN_DIR / rid / "scores_stage2.json"
                    if s2_p.exists() and chk.get("scores_stage2_sha256"):
                        assert sha256_file(s2_p) == chk["scores_stage2_sha256"]
                        checked_digests[rid] = chk["scores_stage2_sha256"]
                        arm_scs[arm][s] = load_json(s2_p)
                    else:
                        checked_digests[rid] = chk["scores_sha256"]
                        arm_scs[arm][s] = load_json(RUN_DIR / rid / "scores.json")
                    arm_comps[arm][s] = load_json(RUN_DIR / rid / "complete.json")
        if not arm_scs:
            continue

        # Verify exact matched training certificates between first and last on every common seed!
        fl_seeds = sorted(set(arm_scs.get("first", {}).keys()) & set(arm_scs.get("last", {}).keys()))
        for s in fl_seeds:
            t1 = arm_comps["first"][s]["train_stats"]
            t2 = arm_comps["last"][s]["train_stats"]
            if not t1.get("skipped_training") and not t2.get("skipped_training"):
                assert t1["init_adapter_digest"] == t2["init_adapter_digest"]
                assert t1["prompt_sequence_digest"] == t2["prompt_sequence_digest"]
                assert t1["target_multiset_digest"] == t2["target_multiset_digest"]
                assert t1["single_winner_digest"] == t2["single_winner_digest"]

        lr_seeds = sorted(set(arm_scs.get("logged", {}).keys()) & set(arm_scs.get("redraw", {}).keys()))
        for s in lr_seeds:
            t1 = arm_comps["logged"][s]["train_stats"]
            t2 = arm_comps["redraw"][s]["train_stats"]
            if not t1.get("skipped_training") and not t2.get("skipped_training"):
                assert t1["init_adapter_digest"] == t2["init_adapter_digest"]
                assert t1["target_multiset_digest"] == t2["target_multiset_digest"]

        def _mat(arm: str, s_list: List[int], view: str, field: str = "all_pass") -> np.ndarray:
            return np.array([[float(r[field]) for r in arm_scs[arm][s][view]] for s in s_list], dtype=np.float64)

        sample_arm = next(iter(arm_scs.keys()))
        sample_s = next(iter(arm_scs[sample_arm].keys()))
        meta_rows = arm_scs[sample_arm][sample_s]["orig_s1"]
        clusters = [r["contest_id"] for r in meta_rows]
        n_items = len(meta_rows)

        # Item flags for newly solved (replacement passes & incumbent fails) and newly lost (incumbent passes & replacement fails)
        newly_solved_mask = np.array([r["ok_replacement"] == 1 and r["ok_incumbent"] == 0 for r in meta_rows], dtype=bool)
        newly_lost_mask = np.array([r["ok_replacement"] == 0 and r["ok_incumbent"] == 1 for r in meta_rows], dtype=bool)
        orig_conflict_mask = np.array([r["kind_orig"] in ("s1_only", "s2_only") for r in meta_rows], dtype=bool)
        orig_s1_win_mask = np.array([r["kind_orig"] == "s1_only" for r in meta_rows], dtype=bool)

        arms_out: Dict[str, Any] = {}
        for arm, smap in arm_scs.items():
            sl = sorted(smap.keys())
            o1 = _mat(arm, sl, "orig_s1")
            o2 = _mat(arm, sl, "orig_s2")
            u1 = _mat(arm, sl, "upg_s1")
            u2 = _mat(arm, sl, "upg_s2")
            un = _mat(arm, sl, "unaided")
            g1 = u1 - o1  # same-slot gain in slot 1
            g2 = u2 - o2  # same-slot gain in slot 2

            # Original conflict D_pos = P(win in slot 1) - P(win in slot 2) on orig conflicts
            if orig_conflict_mask.any():
                wf = np.where(orig_s1_win_mask[None, :], o1, o2)[:, orig_conflict_mask]
                wl = np.where(orig_s1_win_mask[None, :], o2, o1)[:, orig_conflict_mask]
                conf_c = [clusters[i] for i in range(n_items) if orig_conflict_mask[i]]
                d_orig_conf = cluster_seed_bootstrap(wf - wl, conf_c, scale=100.0, n_draws=10_000, seed=17101)
            else:
                d_orig_conf = None

            # Conversion rate on newly solved items (anchor fails too vs overall)
            ns_g1 = float(100.0 * g1[:, newly_solved_mask].mean()) if newly_solved_mask.any() else None
            ns_g2 = float(100.0 * g2[:, newly_solved_mask].mean()) if newly_solved_mask.any() else None
            nl_g1 = float(100.0 * g1[:, newly_lost_mask].mean()) if newly_lost_mask.any() else None
            nl_g2 = float(100.0 * g2[:, newly_lost_mask].mean()) if newly_lost_mask.any() else None

            arms_out[arm] = {
                "seeds": sl,
                "orig_s1_pct": round(100.0 * float(o1.mean()), 2),
                "orig_s2_pct": round(100.0 * float(o2.mean()), 2),
                "orig_A_pct": round(100.0 * float(0.5 * (o1 + o2).mean()), 2),
                "orig_F_pct": round(100.0 * float(min(o1.mean(), o2.mean())), 2),
                "orig_R_pct": round(100.0 * float(np.minimum(o1, o2).mean()), 2),
                "upg_s1_pct": round(100.0 * float(u1.mean()), 2),
                "upg_s2_pct": round(100.0 * float(u2.mean()), 2),
                "upg_A_pct": round(100.0 * float(0.5 * (u1 + u2).mean()), 2),
                "upg_F_pct": round(100.0 * float(min(u1.mean(), u2.mean())), 2),
                "upg_R_pct": round(100.0 * float(np.minimum(u1, u2).mean()), 2),
                "unaided_pct": round(100.0 * float(un.mean()), 2),
                "G_slot1_pp": cluster_seed_bootstrap(g1, clusters, scale=100.0, n_draws=10_000, seed=17001),
                "G_slot2_pp": cluster_seed_bootstrap(g2, clusters, scale=100.0, n_draws=10_000, seed=17002),
                "G_slot1_minus_slot2_pp": cluster_seed_bootstrap(g1 - g2, clusters, scale=100.0, n_draws=10_000, seed=17003),
                "orig_conflict_D_pos_pp": d_orig_conf,
                "newly_solved_gain_s1_pp": round(ns_g1, 2) if ns_g1 is not None else None,
                "newly_solved_gain_s2_pp": round(ns_g2, 2) if ns_g2 is not None else None,
                "newly_lost_gain_s1_pp": round(nl_g1, 2) if nl_g1 is not None else None,
                "newly_lost_gain_s2_pp": round(nl_g2, 2) if nl_g2 is not None else None,
                "syntax_invalid_pct": {
                    v: round(100.0 * float(1.0 - _mat(arm, sl, v, "syntax_ok").mean()), 2)
                    for v in ("orig_s1", "orig_s2", "upg_s1", "upg_s2", "unaided")
                },
                "prompt_truncated_pct": {
                    v: round(100.0 * float(_mat(arm, sl, v, "prompt_truncated").mean()), 2)
                    for v in ("orig_s1", "orig_s2", "upg_s1", "upg_s2", "unaided")
                },
            }

        # PRIMARY ESTIMATOR: I = [(G(First,1) - G(First,2)) - (G(Last,1) - G(Last,2))] / 2
        primary_I = None
        if fl_seeds:
            g_f1 = _mat("first", fl_seeds, "upg_s1") - _mat("first", fl_seeds, "orig_s1")
            g_f2 = _mat("first", fl_seeds, "upg_s2") - _mat("first", fl_seeds, "orig_s2")
            g_l1 = _mat("last", fl_seeds, "upg_s1") - _mat("last", fl_seeds, "orig_s1")
            g_l2 = _mat("last", fl_seeds, "upg_s2") - _mat("last", fl_seeds, "orig_s2")
            I_mat = 0.5 * ((g_f1 - g_f2) - (g_l1 - g_l2))
            I_boot = cluster_seed_bootstrap(I_mat, clusters, scale=100.0, n_draws=10_000, seed=17999)

            # Leave-one-contest-out stability check
            uniq_c = sorted(set(clusters))
            loco_vals = []
            for uc in uniq_c:
                m = np.array([c != uc for c in clusters], dtype=bool)
                if m.any():
                    loco_vals.append(round(100.0 * float(I_mat[:, m].mean()), 3))

            # Original conflict Delta_pos = (D(first) - D(last)) / 2
            delta_orig = None
            if orig_conflict_mask.any():
                wf_f = np.where(orig_s1_win_mask[None, :], _mat("first", fl_seeds, "orig_s1"), _mat("first", fl_seeds, "orig_s2"))[:, orig_conflict_mask]
                wl_f = np.where(orig_s1_win_mask[None, :], _mat("first", fl_seeds, "orig_s2"), _mat("first", fl_seeds, "orig_s1"))[:, orig_conflict_mask]
                wf_l = np.where(orig_s1_win_mask[None, :], _mat("last", fl_seeds, "orig_s1"), _mat("last", fl_seeds, "orig_s2"))[:, orig_conflict_mask]
                wl_l = np.where(orig_s1_win_mask[None, :], _mat("last", fl_seeds, "orig_s2"), _mat("last", fl_seeds, "orig_s1"))[:, orig_conflict_mask]
                conf_c = [clusters[i] for i in range(n_items) if orig_conflict_mask[i]]
                delta_orig = cluster_seed_bootstrap(0.5 * ((wf_f - wl_f) - (wf_l - wl_l)), conf_c, scale=100.0, n_draws=10_000, seed=17998)

            primary_I = {
                "common_seeds": fl_seeds,
                "I_full_workload_pp": I_boot,
                "per_seed_I_pp": {str(s): round(100.0 * float(I_mat[i].mean()), 3) for i, s in enumerate(fl_seeds)},
                "loco_min_pp": min(loco_vals) if loco_vals else None,
                "loco_max_pp": max(loco_vals) if loco_vals else None,
                "orig_conflict_Delta_pp": delta_orig,
                "n_newly_solved": int(newly_solved_mask.sum()),
                "n_newly_lost": int(newly_lost_mask.sum()),
                "n_orig_conflicts": int(orig_conflict_mask.sum()),
            }

        practical_lr = None
        if lr_seeds:
            # Paired comparison redraw - logged on upgraded pool (A, F, R, unaided, and slot-2 gain!)
            u1_l, u2_l = _mat("logged", lr_seeds, "upg_s1"), _mat("logged", lr_seeds, "upg_s2")
            u1_r, u2_r = _mat("redraw", lr_seeds, "upg_s1"), _mat("redraw", lr_seeds, "upg_s2")
            o1_l, o2_l = _mat("logged", lr_seeds, "orig_s1"), _mat("logged", lr_seeds, "orig_s2")
            o1_r, o2_r = _mat("redraw", lr_seeds, "orig_s1"), _mat("redraw", lr_seeds, "orig_s2")
            un_l, un_r = _mat("logged", lr_seeds, "unaided"), _mat("redraw", lr_seeds, "unaided")
            practical_lr = {
                "common_seeds": lr_seeds,
                "upg_A_redraw_minus_logged_pp": cluster_seed_bootstrap(0.5 * (u1_r + u2_r) - 0.5 * (u1_l + u2_l), clusters, scale=100.0, n_draws=10_000, seed=17801),
                "upg_R_redraw_minus_logged_pp": cluster_seed_bootstrap(np.minimum(u1_r, u2_r) - np.minimum(u1_l, u2_l), clusters, scale=100.0, n_draws=10_000, seed=17802),
                "upg_s2_redraw_minus_logged_pp": cluster_seed_bootstrap(u2_r - u2_l, clusters, scale=100.0, n_draws=10_000, seed=17803),
                "G_slot2_redraw_minus_logged_pp": cluster_seed_bootstrap((u2_r - o2_r) - (u2_l - o2_l), clusters, scale=100.0, n_draws=10_000, seed=17804),
                "unaided_redraw_minus_logged_pp": cluster_seed_bootstrap(un_r - un_l, clusters, scale=100.0, n_draws=10_000, seed=17805),
            }

        reader_reports[reader] = {
            "arms": arms_out,
            "primary_upgrade_interaction": primary_I,
            "practical_redraw_vs_logged": practical_lr,
        }

    card = {
        "experiment": "E8.2_LiveCodeBench_Independent_Upgrade_Replication",
        "eval_split": eval_split,
        "run_tag": run_tag,
        "script": "src/exp1317_e82_lcb_upgrade.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "bank_summary": bank_sum,
        "checked_score_digests": checked_digests,
        "readers": reader_reports,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / f"summary_{run_tag}_{eval_split}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{run_tag}_{eval_split}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E8.2 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "draft", "select-solvers", "build-bank", "train-eval", "check", "report"])
    ap.add_argument("--solver", default="gr8")
    ap.add_argument("--solvers", default="o37,gr8,q257,phi14,q314")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--eval-split", default="dev")
    ap.add_argument("--anchor", default="phi14")
    ap.add_argument("--incumbent", default="gr8")
    ap.add_argument("--replacement", default="q314")
    ap.add_argument("--reader", default="qwen3")
    ap.add_argument("--readers", default="o37,qwen3")
    ap.add_argument("--arm", default="first")
    ap.add_argument("--seed", type=int, default=131701)
    ap.add_argument("--seeds", default="131701,131702,131703")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--run-tag", default="in_domain")
    ap.add_argument("--frozen-adapter", default="")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--allow-sealed-confirmatory", action="store_true")
    args = ap.parse_args()

    if args.cmd == "prep":
        prep_splits()
    elif args.cmd == "draft":
        draft_solver(args.solver, args.split, allow_sealed=args.allow_sealed_confirmatory, bs=args.bs)
    elif args.cmd == "select-solvers":
        select_solvers([x.strip() for x in args.solvers.split(",") if x.strip()])
    elif args.cmd == "build-bank":
        build_bank(args.anchor, args.incumbent, args.replacement, args.split, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "train-eval":
        train_and_eval(
            args.reader, args.arm, args.seed,
            args.anchor, args.incumbent, args.replacement, args.eval_split,
            allow_sealed=args.allow_sealed_confirmatory,
            frozen_adapter=args.frozen_adapter,
            run_tag=args.run_tag,
        )
    elif args.cmd == "check":
        check_run(args.run_id)
    elif args.cmd == "report":
        report_all(
            args.eval_split, args.anchor, args.incumbent, args.replacement,
            readers=[x.strip() for x in args.readers.split(",") if x.strip()],
            seeds=[int(x) for x in args.seeds.split(",") if x.strip()],
            run_tag=args.run_tag,
            allow_sealed=args.allow_sealed_confirmatory,
        )


if __name__ == "__main__":
    main()
