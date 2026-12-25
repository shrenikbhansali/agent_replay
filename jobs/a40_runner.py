#!/usr/bin/env python3
"""Multi-GPU / multi-host A40 job runner with strict two-stage provenance verification.

Supports local GPUs via CUDA_VISIBLE_DEVICES and SSH dispatch across shared-NFS cluster
nodes (heck-srv1..4) while strictly respecting other users (only claiming idle GPUs with
<1000 MiB used and <5% utilization).

Contract per job entry in a manifest JSON:
{
  "tag": "a40_e13_l3",
  "jobs": [
    {
      "label": "e13_zs_probe",
      "gpu_argv": ["src/exp1303_l3_probes.py", "run", "--model", "zs", ...],
      "check_argv": ["src/exp1303_l3_probes.py", "check", "--model", "zs", ...],
      "gpus": 1
    }
  ]
}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "bin" / "python"
LOCAL_HOST = socket.gethostname().split(".")[0]

ENV_EXPORTS = {
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
    "WANDB_MODE": "disabled",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/home/heck2/sbhansali8/caches/huggingface",
    "PYTHONPATH": str(ROOT / "src"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_free_gpus(hosts: List[str], max_used_mib: int = 1000, max_util: int = 5) -> List[Tuple[str, int, str]]:
    """Return list of (host, gpu_idx, gpu_name) for strictly idle GPUs."""
    free: List[Tuple[str, int, str]] = []
    query = "nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits"
    for host in hosts:
        try:
            if host in ("local", LOCAL_HOST):
                out = subprocess.check_output(query, shell=True, text=True, timeout=10)
            else:
                out = subprocess.check_output(
                    ["ssh", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, query],
                    text=True,
                    timeout=12,
                )
        except Exception as exc:
            print(f"[warn] cannot query {host}: {exc}", flush=True)
            continue
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            idx, name, used, util = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
            if used <= max_used_mib and util <= max_util:
                free.append((host, idx, name))
    return free


def _build_cmd(argv: List[str], cuda_ids: str | None) -> str:
    exports = dict(ENV_EXPORTS)
    if cuda_ids is not None:
        exports["CUDA_VISIBLE_DEVICES"] = cuda_ids
    else:
        exports["CUDA_VISIBLE_DEVICES"] = ""
    env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in exports.items())
    py = shlex.quote(str(PYTHON))
    args = " ".join(shlex.quote(a) for a in argv)
    return f"cd {shlex.quote(str(ROOT))} && env {env_str} {py} {args}"


def _exec(host: str, cmd: str, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as logf:
        if host in ("local", LOCAL_HOST):
            proc = subprocess.run(["bash", "-lc", cmd], stdout=logf, stderr=subprocess.STDOUT)
        else:
            proc = subprocess.run(
                ["ssh", "-q", "-o", "BatchMode=yes", host, f"bash -lc {shlex.quote(cmd)}"],
                stdout=logf,
                stderr=subprocess.STDOUT,
            )
    return proc.returncode


def run_one_job(
    job: Dict[str, Any],
    host: str,
    gpu_ids: List[int],
    log_dir: Path,
) -> Dict[str, Any]:
    label = job["label"]
    cuda_str = ",".join(str(g) for g in gpu_ids) if gpu_ids else None
    t0 = time.time()
    gpu_log = log_dir / f"{label}.gpu.log"
    gpu_cmd = _build_cmd(job["gpu_argv"], cuda_str)
    print(f"[start] {label} on {host} GPU={cuda_str}", flush=True)
    rc_gpu = _exec(host, gpu_cmd, gpu_log)
    gpu_secs = round(time.time() - t0, 2)

    rc_chk = None
    chk_secs = 0.0
    chk_log = log_dir / f"{label}.check.log"
    if rc_gpu == 0 and job.get("check_argv"):
        t1 = time.time()
        chk_cmd = _build_cmd(job["check_argv"], None)
        rc_chk = _exec(LOCAL_HOST, chk_cmd, chk_log)
        chk_secs = round(time.time() - t1, 2)

    ok = (rc_gpu == 0) and (rc_chk in (None, 0))
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] {label} host={host} gpu={cuda_str} rc_gpu={rc_gpu} ({gpu_secs}s) rc_chk={rc_chk} ({chk_secs}s)",
        flush=True,
    )
    return {
        "label": label,
        "host": host,
        "gpu_ids": gpu_ids,
        "rc_gpu": rc_gpu,
        "gpu_secs": gpu_secs,
        "rc_chk": rc_chk,
        "chk_secs": chk_secs,
        "ok": ok,
        "gpu_log": str(gpu_log),
        "check_log": str(chk_log) if job.get("check_argv") else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path, help="Path to immutable job manifest JSON")
    ap.add_argument(
        "--hosts",
        default="heck-srv1,heck-srv2,heck-srv3,heck-srv4",
        help="Comma-separated hosts to scan for idle A40 GPUs",
    )
    ap.add_argument("--max-parallel", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tag = manifest["tag"]
    jobs = manifest["jobs"]
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]

    free = discover_free_gpus(hosts)
    print(f"[a40_runner] tag={tag} jobs={len(jobs)} idle_gpus_found={len(free)}", flush=True)
    for host, idx, name in free:
        print(f"  idle: {host}:gpu{idx} ({name})", flush=True)
    if args.dry_run:
        return

    if not free and any(j.get("gpus", 1) > 0 for j in jobs):
        raise RuntimeError("No idle GPUs available on requested hosts!")

    # Group free GPUs by host so multi-GPU jobs stay on one host
    by_host: Dict[str, List[int]] = {}
    for host, idx, _ in free:
        by_host.setdefault(host, []).append(idx)

    # Simple slot queue: flatten single-GPU slots or allocate multi-GPU chunks
    slots: List[Tuple[str, List[int]]] = []
    # Check if all jobs request the same gpu count
    req_gpus = max((j.get("gpus", 1) for j in jobs), default=1)
    for host, gids in by_host.items():
        for i in range(0, len(gids) - req_gpus + 1, max(1, req_gpus)):
            slots.append((host, gids[i : i + req_gpus]))
    slots = slots[: args.max_parallel]
    if not slots and req_gpus > 0:
        raise RuntimeError(f"Could not allocate any {req_gpus}-GPU slots from {by_host}")

    log_dir = ROOT / "logs" / "oral" / tag
    log_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = log_dir / "receipts.jsonl"

    # Write manifest header receipt
    header = {
        "type": "manifest",
        "tag": tag,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "n_jobs": len(jobs),
        "n_slots": len(slots),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with receipt_path.open("a", encoding="utf-8") as rf:
        rf.write(json.dumps(header) + "\n")

    # Dynamic worker pool: each slot pulls next pending job
    import queue

    q: queue.Queue[Dict[str, Any]] = queue.Queue()
    for j in jobs:
        q.put(j)

    results: List[Dict[str, Any]] = []

    def worker(slot_host: str, slot_gids: List[int]) -> List[Dict[str, Any]]:
        out = []
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                break
            use_gids = slot_gids[: job.get("gpus", 1)]
            rec = run_one_job(job, slot_host, use_gids, log_dir)
            out.append(rec)
            with receipt_path.open("a", encoding="utf-8") as rf:
                rf.write(json.dumps(rec) + "\n")
            q.task_done()
        return out

    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        futs = [ex.submit(worker, h, gids) for h, gids in slots]
        for fut in as_completed(futs):
            results.extend(fut.result())

    n_ok = sum(1 for r in results if r["ok"])
    print(f"[a40_runner] DONE tag={tag}: {n_ok}/{len(jobs)} PASSED", flush=True)
    if n_ok != len(jobs):
        sys.exit(1)


if __name__ == "__main__":
    main()
