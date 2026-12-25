"""Core v3 utilities for the Oral-level Tie-Breaking experimental program.

Cleanly separated from pinned ICE 12xx scripts (src/*12*.py). Preserves strict
provenance hashing, atomic outputs, and zero-raw-text privacy guarantees.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCH_ORAL = ROOT / ".bench" / "oral"
MODELS_DIR = ROOT / "models"
RUNS_ORAL = ROOT / "runs" / "oral"
RESULTS_ORAL = ROOT / "results" / "oral"
LOGS_ORAL = ROOT / "logs" / "oral"
PREREG_DIR = ROOT / "prereg"

# Keys allowed to contain longer metadata strings (e.g., URLs, git refs, schema notes).
PRIVACY_ALLOW_LONG_KEYS = {
    "url",
    "repo_url",
    "commit",
    "revision",
    "sha256",
    "digest",
    "source_path",
    "command",
    "notes",
    "description",
    "citation",
    "rule_summary",
    "code_location",
    "hypothesis",
    "decision_rule",
    "interpretation",
    "file",
    "path",
}

FORBIDDEN_RAW_KEYS = {
    "prompt",
    "prompts",
    "question",
    "questions",
    "response",
    "responses",
    "completion",
    "completions",
    "answer",
    "answers",
    "candidate",
    "candidates",
    "sql",
    "code",
    "trajectory",
    "trajectories",
    "messages",
    "chosen",
    "rejected",
    "student_output",
    "raw_text",
}


def hx(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of any JSON-serializable object."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def assert_privacy_clean(obj: Any, *, max_str_len: int = 240, path: str = "$") -> None:
    """Verify an anonymized result card contains NO raw benchmark/student text."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_RAW_KEYS and isinstance(v, (str, list)):
                if isinstance(v, str) and len(v) > 40:
                    raise ValueError(f"Privacy violation: forbidden raw key '{path}.{k}' has string len={len(v)}")
                if isinstance(v, list) and any(isinstance(x, str) and len(x) > 40 for x in v):
                    raise ValueError(f"Privacy violation: forbidden raw key '{path}.{k}' has long strings")
            assert_privacy_clean(v, max_str_len=max_str_len, path=f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_privacy_clean(v, max_str_len=max_str_len, path=f"{path}[{i}]")
    elif isinstance(obj, str):
        key_name = path.rsplit(".", 1)[-1].split("[")[0].lower()
        if "\n" in obj and key_name not in PRIVACY_ALLOW_LONG_KEYS:
            raise ValueError(f"Privacy violation: multiline text at {path} (len={len(obj)})")
        if len(obj) > max_str_len and key_name not in PRIVACY_ALLOW_LONG_KEYS:
            raise ValueError(f"Privacy violation: string len={len(obj)} > {max_str_len} at {path}")


def save_json(path: Path | str, data: Any, *, privacy_check: bool = True, overwrite: bool = False) -> str:
    """Write canonical JSON atomically with optional privacy enforcement."""
    if privacy_check:
        assert_privacy_clean(data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {target}")
    tmp = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.replace(target)
    return sha256_file(target)


def load_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def model_path(key: str) -> Path:
    p = MODELS_DIR / key
    if not p.exists():
        raise FileNotFoundError(f"Model key '{key}' not found at {p}")
    return p
