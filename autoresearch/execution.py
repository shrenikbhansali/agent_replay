"""M4 stages for a future authorized iteration. Disabled in the review-only checkout."""

import fcntl
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import contracts
import isolated
from isolated import digest, now, save
from pipeline import completed, git, read
from prompt_files import EXTEND, assemble

AUDIT = ["Evidence inspected", "Checks", "Consequences", "Could not verify"]
WRITER = ["Synthesis", "Edition", "Claims and changes", "Number provenance", "Unresolved"]


def command(args, cwd, log, timeout):
    record = {
        "command": [arg[:220] + "…" if len(arg) > 240 else arg for arg in args],
        "started": now(),
        "exit_code": None,
    }
    save(log / "call.json", record)
    try:
        result = subprocess.run(
            args, cwd=cwd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL
        )
        record["exit_code"] = result.returncode
        save(log / "stdout", result.stdout)
        save(log / "stderr", result.stderr)
        if result.returncode:
            raise ValueError(f"{args[0]} failed: {result.stderr[-400:]}")
        return result.stdout
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{args[0]} timeout") from exc
    finally:
        record["finished"] = now()
        save(log / "call.json", record)


def agent(config, folder, role, task, work, label):
    """Use a workspace agent for Neon and developer instructions for the writer."""
    prompt, _ = assemble(role)
    mode = "extend" if role in EXTEND else "replace"
    timeout = config["runner"]["timeout_seconds"]
    cli = "codex" if role == "writer" or (role == "auditor" and not shutil.which("agy")) else "agy"
    version = subprocess.check_output([cli, "--version"], text=True, timeout=15).strip()
    if version != ("1.6.4" if cli == "agy" else isolated.VERSIONS["codex"]):
        raise ValueError(f"{version}: repeat M0 canaries before using {cli}")
    log_parent = folder / "logs" / label
    for attempt in range(config["runner"]["retries"] + 1):
        ident = f"attempt-{len(list(log_parent.glob('attempt-*'))) + 1:03}"
        log = log_parent / ident
        prompts = folder / "prompts_used" / label / ident
        save(prompts / "system.md", prompt)
        save(prompts / "task.txt", task)
        try:
            if role == "writer":
                args = [
                    "codex",
                    "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "-s",
                    "workspace-write",
                    "-m",
                    config["models"]["writer"],
                    "-c",
                    f'model_reasoning_effort="{config["effort"]["writer"]}"',
                    "-c",
                    "developer_instructions=" + json.dumps(prompt.decode()),
                    "-o",
                    str(log / "last.md"),
                    task,
                ]
                command(args, work, log, timeout)
                response = (log / "last.md").read_text()
            elif role == "auditor" and not shutil.which("agy"):
                audit = config["audit"]
                spec = {"model": audit["fallback_model"], "effort": audit["fallback_effort"]}
                response = isolated.invoke(
                    "codex", spec, task, work, prompts / "system.md", log, timeout
                )
            else:
                audit = role == "auditor"
                model = config["audit"]["model"] if audit else config["models"][role]
                effort = config["audit"]["effort"] if audit else config["effort"][role]
                front = f"---\nname: {role}\ndescription: Research {role}\n"
                if audit:
                    front += "excludeDefaultComponents: true\n"
                agent_file = (front + "---\n").encode() + prompt
                save(work / ".agents/agents" / f"{role}.md", agent_file)
                save(prompts / "agent.md", agent_file)
                options = (
                    ["--sandbox", "--mode", "plan"]
                    if audit
                    else ["--add-dir", str(folder.parents[2])]
                )
                args = [
                    "agy",
                    "-p",
                    task,
                    "--agent",
                    role,
                    "--no-server",
                    "--model",
                    model,
                    "--effort",
                    effort,
                    "--output-format",
                    "json",
                    *options,
                ]
                data = json.loads(command(args, work, log, timeout))
                if data.get("status") != "SUCCESS":
                    raise ValueError(f"agent status {data.get('status')}")
                response = data["response"]
            if not response.strip() or contracts.REFUSAL.search(response):
                raise ValueError("empty or refused response")
            if role == "auditor":
                if response.splitlines()[0] not in {
                    "VERDICT: CLEAN",
                    "VERDICT: CONCERNS",
                    "VERDICT: BLOCKING",
                }:
                    raise ValueError("invalid audit verdict")
                contracts.sections(response, AUDIT)
            if role == "writer":
                contracts.sections(response, WRITER)
            save(
                prompts / "receipt.json",
                {"mode": mode, "role": role, "version": version, "sha256": digest(prompt)},
            )
            save(log / "response.md", response)
            return response
        except (ValueError, OSError, KeyError) as exc:
            save(log / "error.txt", str(exc))
            # Never retry a submission with ambiguous scheduler side effects.
            if role == "experimenter" or attempt >= config["runner"]["retries"]:
                raise ValueError(f"{label}: {exc} (inspect {log})") from exc


def job_ids(path):
    records = read(path)["jobs"]
    ids = []
    for job in records:
        jid = job["id"]
        if not isinstance(jid, str) or not re.fullmatch(r"[1-9]\d*(?:_\d+)?", jid):
            raise ValueError("invalid Slurm ID")
        if not {"cluster", "experiment", "seed", "attempt", "output", "submitted_at"} <= job.keys():
            raise ValueError("incomplete job receipt")
        ids.append(jid)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("missing or duplicate jobs")
    return ids


def evidence(repo, folder, state, dest):
    # Make draft/page citations and verified results usable in the new edition.
    # Do not pass reviewers, feedback, operator mappings or planning notes on.
    previous = folder.parent / f"round-{state['round'] - 1:03}"
    snapshot = previous / "snapshot"
    for name, record in read(previous / "inputs.json")["files"].items():
        if name != "submission.pdf" and not name.startswith(("history/", "evidence/")):
            continue
        if name in {"evidence/PLANNING_CONTEXT.md", "evidence/LEDGER.md", "evidence/THESIS.md"}:
            continue
        src = snapshot / name
        if ".." in Path(name).parts or not src.resolve().is_relative_to(snapshot.resolve()):
            raise ValueError("invalid archived input")
        data = src.read_bytes()
        if digest(data) != record["sha256"]:
            raise ValueError(f"snapshot drift: {name}")
        save(dest / name, data)
    for name, text in contracts.writing_packet((folder / "plan.md").read_text()).items():
        save(dest / name, text)
    save(dest / "handoff.md", (folder / "handoff.md").read_bytes())
    rewrite = state["mode"] == "REWRITE_ONLY"
    if rewrite and (folder / "experiments").exists():
        raise ValueError("unexpected experiments in rewrite-only iteration")
    if not rewrite:
        for name in (
            "plan.md",
            "allocation.json",
            "experiments/jobs.json",
            "experiments/results_summary.md",
        ):
            save(dest / name, (folder / name).read_bytes())
    # Keep the audit packet explicit. Raw data, checkpoints and generations stay out.
    packet = folder / "experiments/evidence"
    if packet.exists():
        for path in packet.rglob("*"):
            if path.is_symlink() or (
                path.is_file() and path.suffix not in {".json", ".md", ".csv", ".txt"}
            ):
                raise ValueError(f"unexpected audit input: {path}")
            if path.is_file():
                save(dest / "experiments/evidence" / path.relative_to(packet), path.read_bytes())
    save(
        dest / "changes.diff",
        git(repo, "diff", "--no-ext-diff", state["base"], "--", ".", ":(exclude)autoresearch"),
    )
    untracked = git(
        repo, "ls-files", "--others", "--exclude-standard", "--", ".", ":(exclude)autoresearch"
    ).splitlines()
    save(dest / "untracked.txt", "\n".join(untracked))
    for name in untracked:
        p = repo / name
        if p.is_file() and not p.is_symlink() and p.suffix in {".py", ".yaml", ".sh", ".toml"}:
            save(dest / "new" / name, p.read_bytes())


def hashes(directory):
    return {
        str(p.relative_to(directory)): digest(p.read_bytes())
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def step(action, root, folder, config, state):
    repo = root.parent
    experiments = folder / "experiments"
    jobs = experiments / "jobs.json"
    summary = experiments / "results_summary.md"
    stage = state["stage"]
    if action == "launch" and stage != "launch":
        return stage
    if action != stage:
        raise ValueError(f"next action is {stage}")
    if action in ("launch", "collect"):
        if state.get("in_flight"):
            raise ValueError(
                "reconcile interrupted submission against scheduler receipts before resuming"
            )
        previous = job_ids(jobs) if action == "collect" else []
        if action == "launch" and jobs.exists():
            raise ValueError("unexpected prior launch receipt")
        state["in_flight"] = action
        save(folder / "state.json", state)
        task = (
            f"Perform {action} only. Read allocation.json, handoff.md and plan.md. "
            "Use the mounted research checkout. Save all receipts under experiments/ here. "
            "Each jobs.json jobs entry needs id, cluster, experiment, seed, attempt, output and "
            "submitted_at. Preserve all old entries. Record resubmissions with new IDs. "
            "Put permitted manifests, summaries and per-seed evidence in experiments/evidence/ "
            "as JSON, CSV, text or Markdown. Exclude raw data, secrets, test content and weights."
        )
        label = f"{action}-{len(previous)}"
        response = agent(config, folder, "experimenter", task, folder, label)
        current = job_ids(jobs)
        if any(
            job["cluster"] != read(folder / "allocation.json")["cluster"]
            for job in read(jobs)["jobs"]
        ):
            raise ValueError("job receipt outside allocated cluster")
        if current[: len(previous)] != previous:
            raise ValueError("lost earlier job IDs")
        save(experiments / f"{label}.md", response)
        state["jobs"] = current
        state.pop("in_flight")
        if current != previous:
            return "wait"
        if not summary.read_text().strip():
            raise ValueError("collection produced no results summary")
        return "audit"
    if action == "wait":
        ids = job_ids(jobs)
        if ids != state["jobs"]:
            raise ValueError("job IDs changed since submission")
        log = folder / "logs/wait" / f"poll-{state.get('polls', 0):04}"
        state["polls"] = state.get("polls", 0) + 1
        active = command(
            ["squeue", "--noheader", "--jobs", ",".join(ids), "--format=%i"], folder, log, 30
        )
        return "wait" if active.strip() else "collect"
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ar-audit-") as tmp:
        work = Path(tmp) / "inputs"
        evidence(repo, folder, state, work)
        inputs = hashes(work)
        if action == "audit":
            save(folder / "audit/inputs.json", inputs)
            directory = folder / "logs/audit-inputs"
            shutil.copytree(
                work, directory / f"input-{len(list(directory.glob('input-*'))) + 1:03}"
            )
            task = (
                f"Mode {state['mode']}. Inspect handoff.md, writer_brief.md, "
                "evidence_guide.md if present, evidence/, "
                "submission.pdf, history/ and changes.diff. For EXPERIMENTS also check "
                "the allocation, plan and experiment receipts. Return the full audit. "
                "Flag missing evidence."
            )
            report = agent(config, folder, "auditor", task, work, "audit")
            save(folder / "audit/report.md", report)
            state.update(verdict=report.splitlines()[0], audit_sha256=digest(report.encode()))
            return "blocked" if state["verdict"] == "VERDICT: BLOCKING" else "write"
        audit = folder / "audit/report.md"
        if (
            state.get("verdict") not in {"VERDICT: CLEAN", "VERDICT: CONCERNS"}
            or digest(audit.read_bytes()) != state["audit_sha256"]
            or inputs != read(folder / "audit/inputs.json")
        ):
            raise ValueError("audit missing, blocking or stale")
        source = (repo / config["paper"]["source"]).resolve()
        if (
            not source.is_file()
            or not source.is_relative_to(repo)
            or folder.is_relative_to(source.parent)
            or any(p.is_symlink() for p in source.parent.rglob("*"))
        ):
            raise ValueError("writing requires an isolated manuscript directory without symlinks")
        edition = folder / "paper"
        edition.mkdir(exist_ok=False)
        shutil.copytree(work, edition / "private/inputs")
        shutil.copy(audit, edition / "private/inputs/audit.md")
        shutil.copytree(source.parent, edition / "submission")
        pdf_name = Path(config["paper"]["pdf"]).name
        pdf = edition / "submission" / pdf_name
        pdf.unlink(missing_ok=True)
        extra = (
            "Use only the existing record. "
            if state["mode"] == "REWRITE_ONLY"
            else "Reconsider the brief using the plan and collected results. "
        )
        task = (
            "Work in this new edition. The prior sources are copied into submission/. "
            f"Mode {state['mode']}. In private/inputs/ read writer_brief.md, "
            "evidence_guide.md if present, audit.md, "
            f"submission.pdf, history/ and evidence/. {extra}First save "
            f"private/synthesis.md. Then write and build submission/{pdf_name}. "
            f"Main page limit {config['paper']['main_pages']}. "
            f"Build in submission/ using {config['paper']['build']}."
        )
        response = agent(config, folder, "writer", task, edition, "writer")
        synthesis = edition / "private/synthesis.md"
        if not synthesis.read_text().strip() or not pdf.read_bytes().startswith(b"%PDF-"):
            raise ValueError("missing synthesis or PDF")
        save(edition / "private/writer_report.md", response)
        return "edition_complete"


def run(action, number, root, folder, config):
    repo = root.parent
    if number < 2 or not config["experiments_enabled"] or config["run_scope"] != "full":
        raise ValueError("review-only scope, execution stages disabled")
    if any(
        (repo / name).exists()
        for name in (".runtime/STOP_ALL_EXPERIMENTS.json", "autoresearch/STOP")
    ):
        raise ValueError("experiment stop active")
    previous = folder.parent / f"round-{number - 1:03}"
    if not completed(previous, "strategy", "strategist"):
        raise ValueError("no prior strategy")
    mode = contracts.strategy_mode((previous / "strategy/handoff.md").read_text())
    rewrite = mode == "REWRITE_ONLY"
    if rewrite and action not in ("audit", "write"):
        raise ValueError("REWRITE_ONLY skips jobs, start with audit")
    first_stage = "audit" if rewrite else "launch"
    if not folder.exists() and action != first_stage:
        raise ValueError(f"{first_stage} required")
    folder.mkdir(exist_ok=True)
    with (folder / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "state.json"
        if not path.exists():
            if action != first_stage:
                raise ValueError(f"{first_stage} required")
            if not rewrite:
                allocation = read(repo / ".runtime/authorizations" / f"{folder.name}.json")
                hours = allocation["max_gpu_hours"]
                if (
                    allocation["round"] != number
                    or allocation["authorized"] is not True
                    or allocation["scientifically_ready"] is not True
                    or type(hours) not in (int, float)
                    or not math.isfinite(hours)
                    or hours <= 0
                    or not allocation["cluster"]
                    or not allocation["scope"]
                ):
                    raise ValueError("missing finite allocation or readiness")
                save(folder / "allocation.json", allocation)
            for name in ("handoff.md", "plan.md"):
                save(folder / name, (previous / "strategy" / name).read_bytes())
            state = {
                "round": number,
                "mode": mode,
                "stage": first_stage,
                "started": now(),
                "base": git(repo, "stash", "create") or git(repo, "rev-parse", "HEAD"),
            }
            git(repo, "update-ref", f"refs/autoresearch/{folder.name}", state["base"], "0" * 40)
        else:
            state = read(path)
        if state.get("mode") != mode:
            raise ValueError("strategy mode changed")
        if not rewrite and read(folder / "allocation.json") != read(
            repo / ".runtime/authorizations" / f"{folder.name}.json"
        ):
            raise ValueError("allocation changed")
        if any(
            (folder / name).read_bytes() != (previous / "strategy" / name).read_bytes()
            for name in ("handoff.md", "plan.md")
        ):
            raise ValueError("strategy drift")
        if state["stage"] in ("blocked", "edition_complete"):
            if state["stage"] == "blocked":
                raise ValueError("blocked by integrity audit")
            print(state["stage"])
            return
        state.update(status="running", updated=now())
        save(path, state)
        try:
            state["stage"] = step(action, root, folder, config, state)
            state["status"] = {"blocked": "blocked", "edition_complete": "complete"}.get(
                state["stage"], "pending"
            )
        except Exception:
            state["status"] = "failed"
            raise
        finally:
            state["updated"] = now()
            save(path, state)
        print(state["stage"])
