"""The review-only round, stopping after strategy. No launch or paper commands."""

import fcntl
import json
import random
import shutil
import subprocess
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import contracts
import isolated
from isolated import digest, now, save
from prompt_files import REVIEWERS, preview

TASKS = {
    "acl_reviewer": "Review submission.pdf in /work. Read the full PDF, including the appendix.",
    "history_reviewer": (
        "Form your initial ACL/ARR assessment of /work/submission.pdf first. "
        "Then open each exact file below and compare it with the current paper. "
        "Judge which question matters most, how well the paper answers it and "
        "what a reader should remember. "
        "Use only these PDFs. Read longer PDFs in page ranges. Check the relevant "
        "appendices for consequential differences. The numbered drafts "
        "are in approximate historical order, including parallel alternatives. "
        "In 'Evolution across drafts', give one row per manuscript with the exact "
        "filename (including .pdf) and a page citation from that draft. Include the "
        "literal line HISTORY COVERAGE: COMPLETE only if you could open and assess "
        "every earlier PDF. Otherwise write HISTORY COVERAGE: INCOMPLETE and identify "
        "the missing evidence. Earlier PDFs follow.\n"
    ),
    "strategist": (
        "Read submission.pdf first, then all four files in reports/. "
        "Use the earlier PDFs in history/ and dated advice in feedback/ to identify "
        "the question most worth answering. Check it against prior work and the "
        "campaign record in evidence/. Choose the paper and what a reader should "
        "remember before setting the order of work. Decide whether new evidence "
        "would change that argument. The report IDs are independent across "
        "roles. Cite ACL-1, ACL-2, History-1 and History-2. Return the four delimited "
        "files exactly as specified. This run ends after strategy."
    ),
}


def read(path):
    return json.loads(path.read_text())


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def build_snapshot(repo, root, config, directory):
    """Copy only named inputs. Provenance stays outside all role views."""
    paper, strategy = config["paper"], config["strategy"]
    files = {"submission.pdf": paper["pdf"]}
    for n, src in enumerate(config["history"]["previous_pdfs"], 1):
        files[f"history/draft-{n:02}.pdf"] = src
    for n, src in enumerate(strategy["optional_feedback"], 1):
        files[f"feedback/note-{n:02}.txt"] = src
    notes = [str((root / name).relative_to(repo)) for name in ("LEDGER.md", "THESIS.md")]
    for src in [*strategy["results"], strategy["verification"], *notes]:
        dest = "evidence/" + Path(src).name
        if dest in files:
            raise ValueError(f"duplicate evidence name: {dest}")
        files[dest] = src
    for name, src in strategy.get("named_results", {}).items():
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"invalid evidence name: {name}")
        dest = "evidence/" + name
        if dest in files:
            raise ValueError(f"duplicate evidence name: {dest}")
        files[dest] = src
    records = {}
    for dest, src in files.items():
        path = repo / src
        if not path.resolve().is_relative_to(repo) or path.is_symlink():
            raise ValueError(f"unsafe input {src}")
        data = path.read_bytes()
        original = digest(data)
        if dest == "submission.pdf" and original != paper["pdf_sha256"]:
            raise ValueError("current PDF differs from configured edition")
        if dest.endswith(".pdf") and not data.startswith(b"%PDF-"):
            raise ValueError(f"not a PDF: {src}")
        if dest.startswith("feedback/"):
            if path.suffix == ".pdf":
                data = subprocess.check_output(["pdftotext", "-layout", str(path), "-"])
            data = contracts.IDENTITY.sub("[redacted]", data.decode()).encode()
        if not data.strip():
            raise ValueError(f"empty input {src}")
        save(directory / dest, data)
        records[dest] = dict(source=src, original_sha256=original, sha256=digest(data))
    return records


def assignment():
    """Decouple position within each role from the model and from the other role."""
    mapping = {}
    for role, prefix in zip(REVIEWERS, ("ACL", "History"), strict=True):
        families = ["claude", "gpt"]
        random.SystemRandom().shuffle(families)
        for n, family in enumerate(families, 1):
            mapping[f"{prefix}-{n}"] = f"{family}/{role}"
    return mapping


def freeze(root, folder, config):
    repo = root.parent
    path = folder / "inputs.json"
    if path.exists():
        frozen = read(path)
        archived = (folder / "config.toml").read_bytes()
        if digest(archived) != frozen["config"]:
            raise ValueError("configuration drift since round start")
        prior = tomllib.loads(archived.decode())
        # Experiment-side settings are not used in a frozen review.
        prior["audit"] = config["audit"]
        for key in ("models", "effort"):
            prior[key]["experimenter"] = config[key]["experimenter"]
        if prior != config:
            raise ValueError("review configuration drift since round start")
        assembled = preview(folder / "prompts_used", config, expected=frozen["preview"])
    else:
        assembled = preview(folder / "prompts_used", config)
        base = git(repo, "stash", "create") or git(repo, "rev-parse", "HEAD")
        frozen = dict(
            base=base,
            started=now(),
            preview=assembled.name,
            config=digest((root / "config.toml").read_bytes()),
            reports=assignment(),
        )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ar-freeze-") as tmp:
        scratch = Path(tmp)
        records = build_snapshot(repo, root, config, scratch)
        if "files" in frozen and frozen["files"] != records:
            raise ValueError("round inputs changed since freeze")
        if not path.exists():
            git(repo, "update-ref", f"refs/autoresearch/{folder.name}", frozen["base"], "0" * 40)
            save(folder / "config.toml", (root / "config.toml").read_bytes())
            frozen["files"] = records
            save(path, frozen)
        # A local recovery copy, never mounted into any CLI.
        shutil.copytree(scratch, folder / "snapshot", dirs_exist_ok=True)
    return frozen, assembled


def history_paths(folder):
    paths = [name for name in read(folder / "inputs.json")["files"] if name.startswith("history/")]
    return sorted(paths, key=lambda path: int(Path(path).stem.removeprefix("draft-")))


def validate(text, role, folder, *, receipt=None):
    # Only previously published messages can use older section layouts.
    history = history_paths(folder) if role in ("history_reviewer", "strategist") else ()
    if role == "strategist":
        version = (
            contracts.STRATEGY_FORMAT if receipt is None else receipt.get("strategy_format", 1)
        )
        files = contracts.split_strategy(text, version=version, history=history)
        for label in ("ACL-1", "ACL-2", "History-1", "History-2"):
            if label not in files["plan.md"]:
                raise ValueError(f"missing attribution {label}")
        packet = contracts.writing_packet(files["plan.md"])
        if version >= 2:
            for name, body in packet.items():
                if contracts.PRIVATE_LABEL.search(body):
                    raise ValueError(f"private strategy labels in {name}")
        files.update(packet)
        return files
    version = contracts.HISTORY_FORMAT if receipt is None else receipt.get("history_format", 1)
    contracts.review(text, role, history, version=version)
    return {}


def completed(folder, key, role):
    dest = folder / key
    if not dest.exists():
        return False
    receipt = read(dest / "receipt.json")
    raw = (dest / "response.md").read_bytes()
    if digest(raw) != receipt["sha256"]:
        raise ValueError(f"changed output {key}")
    legacy = role == "strategist" and "strategy_format" not in receipt
    parts = validate(raw.decode(), role, folder, receipt=receipt)
    if legacy and "strategy_mode" not in receipt:
        parts.pop("writer_brief.md")
    for name, body in parts.items():
        if (dest / name).read_text() != body:
            if name == "writer_brief.md":
                raise ValueError("changed strategy mode or writer brief")
            raise ValueError(f"changed output {key}/{name}")
    if role == "strategist" and "strategy_mode" in receipt:
        mode = contracts.strategy_mode((dest / "handoff.md").read_text())
        if mode != receipt["strategy_mode"]:
            raise ValueError("changed strategy mode or writer brief")
    return True


def view(folder, frozen, role, work):
    """The only content visible as task material to a CLI goes in /work."""
    inputs = {}
    for name, record in frozen["files"].items():
        if name != "submission.pdf" and role != "strategist":
            if role != "history_reviewer" or not name.startswith("history/"):
                continue
        data = (folder / "snapshot" / name).read_bytes()
        if digest(data) != record["sha256"]:
            raise ValueError(f"snapshot drift: {name}")
        save(work / name, data)
        inputs[name] = digest(data)
    if role == "strategist":
        for label, key in sorted(frozen["reports"].items()):
            text = (folder / "reviews" / key / "response.md").read_text()
            data = contracts.IDENTITY.sub("[redacted]", text).encode()
            name = f"reports/{label}.md"
            save(work / name, data)
            inputs[name] = digest(data)
    return inputs


def call(folder, frozen, assembled, config, key, role, spec, cli):
    if completed(folder, key, role):
        return
    prompt = (assembled / f"{role}.md").read_bytes()
    task = TASKS[role]
    if role in ("history_reviewer", "strategist"):
        history = history_paths(folder)
        if role == "history_reviewer":
            # A file reader may have no directory listing tool.
            task += "\n".join(f"/work/{path}" for path in history)
        early = ", ".join(contracts.early_drafts(history))
        task += (
            f"\nThe early drafts are {early}. "
            "Cite at least one of these exact filenames in 'Editorial direction'."
        )
    search = role == "strategist" and spec["web_search"] == "live"
    timeout = config["runner"]["timeout_seconds"]
    if role == "strategist":
        timeout = config["runner"].get("strategy_timeout_seconds", timeout)
        task += " Native public literature search is " + ("enabled." if search else "disabled.")
    parent = folder / "logs" / key
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(config["runner"]["retries"] + 1):
        attempt = f"attempt-{len(list(parent.glob('attempt-*'))) + 1:03}"
        log = parent / attempt
        log.mkdir()
        prompt_log = folder / "prompts_used" / key / attempt
        save(prompt_log / "system.md", prompt)
        save(prompt_log / "task.txt", task)
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="ar-call-") as tmp:
            work = Path(tmp) / "work"
            system = Path(tmp) / "instructions"
            save(system, prompt)
            inputs = view(folder, frozen, role, work)
            if role == "strategist":
                for p in sorted((work / "reports").iterdir()):
                    save(prompt_log / "reports" / p.name, p.read_bytes())
            save(prompt_log / "inputs.json", inputs)
            try:
                text = isolated.invoke(
                    cli,
                    spec,
                    task,
                    work,
                    system,
                    log,
                    timeout,
                    literature_search=search,
                )
                save(log / "response.md", text)
                parts = validate(text, role, folder)
                if role == "strategist":
                    mode = contracts.strategy_mode(parts["handoff.md"])
            except (ValueError, OSError, KeyError) as exc:
                error = f"{key} failed: {exc} (see {log})"
                save(log / "error.txt", error)
                print(error, flush=True)
                continue
        dest = folder / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            save(stage / "response.md", text)
            for name, body in parts.items():
                save(stage / name, body)
            receipt = read(log / "call.json")
            receipt.pop("command")
            if role == "strategist":
                receipt["strategy_mode"] = mode
                receipt["strategy_format"] = contracts.STRATEGY_FORMAT
            elif role == "history_reviewer":
                receipt["history_format"] = contracts.HISTORY_FORMAT
            receipt.update(
                sha256=digest(text.encode()),
                attempt=attempt,
                model=spec["model"],
                effort=spec["effort"],
                mode="replace",
                prompt_sha256=digest(prompt),
            )
            save(stage / "receipt.json", receipt)
            stage.rename(dest)
        print(f"{key} complete", flush=True)
        return
    raise ValueError(error)


def run(stage, root, folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config["run_scope"] != "review_only":
            raise ValueError("only review-only runs are implemented")
        if stage == "strategy" and not (folder / "inputs.json").exists():
            raise ValueError("run reviews first")
        isolated.check_versions()
        frozen, assembled = freeze(root, folder, config)
        manifest = read(assembled / "manifest.json")
        state_path = folder / "state.json"

        def update(step, status, detail=""):
            save(
                state_path,
                dict(
                    round=int(folder.name.split("-")[-1]),
                    stage=step,
                    status=status,
                    detail=detail,
                    started=frozen["started"],
                    updated=now(),
                ),
            )

        step = "reviews"
        try:
            if stage in ("round", "reviews"):
                update(step, "running")
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = []
                    for name, spec in manifest["reviews"].items():
                        family, role = name.split("/")
                        cli = "claude" if family == "claude" else "codex"
                        futures.append(
                            pool.submit(
                                call,
                                folder,
                                frozen,
                                assembled,
                                config,
                                "reviews/" + name,
                                role,
                                spec,
                                cli,
                            )
                        )
                    for future in futures:
                        future.result()
            for name in manifest["reviews"]:
                if not completed(folder, "reviews/" + name, name.split("/")[1]):
                    raise ValueError(f"required report missing: {name}")
            if stage == "reviews" and not (folder / "strategy").exists():
                update(step, "complete")
                return
            step = "strategy"
            update(step, "running")
            call(
                folder,
                frozen,
                assembled,
                config,
                "strategy",
                "strategist",
                manifest["strategist"],
                "codex",
            )
            update("gate", "review_only_complete", "Stopped after strategy. No compute or writing.")
        except Exception as exc:
            update(step, "failed", str(exc))
            raise
