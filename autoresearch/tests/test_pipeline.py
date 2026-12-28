"""Exercise both CLI protocols, the actual bwrap mounts, retries and the barrier."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import contracts  # noqa: E402

FAKE = r"""#!/usr/bin/python3
import json, sys, re
from pathlib import Path

name=Path(sys.argv[0]).name
args=sys.argv[1:]
if args == ["--version"]:
    print("2.1.355 (Claude Code)" if name=="claude" else "codex-cli 0.177.4")
    sys.exit()
assert Path.cwd()==Path("/work")
assert not Path("__REPO__").exists()
assert not Path("__SIBLING__").exists()
assert not Path("/home/user/.codex/AGENTS.md").exists()
assert not Path("AGENTS.md").exists()
assert not Path("CLAUDE.md").exists()
assert not Path("/dev/nvidia0").exists()
papers = sorted(str(p) for p in Path.cwd().rglob("*") if p.is_file())
try:
    Path("submission.pdf").write_text("mutation")
    raise AssertionError("writable paper")
except OSError:
    pass
if name == "claude":
    assert args[args.index("--system-prompt-file")+1]=="/system.md"
    assert args[args.index("--effort")+1]=="xhigh"
    assert "--safe-mode" in args and "--restricted" in args and "--tools" in args
else:
    assert 'model_instructions_file="/system.md"' in args
    assert 'model_reasoning_effort="xhigh"' in args
    assert "read-only" in args
prompt=Path("/system.md").read_text()
live = "## Four reports" in prompt and "search is enabled." in args[-1]
if name == "codex":
    search = 'web_search="live"' if live else 'web_search="disabled"'
    assert [a for a in args if a.startswith('web_search=')]==[search]
    if live:
        print(json.dumps({"type":"item.completed","item":{"type":"web_search"}}))
print(json.dumps({"prompt":prompt,"files":papers,"task":args[-1]}),file=sys.stderr)
def sections(titles):
    return "".join("## "+t+"\nEvidence about the claim here is tied to the figure on page three.\n" for t in titles)
def editorial(body):
    assert "The early drafts are draft-01.pdf." in args[-1]
    return body.replace("## Editorial direction\n",
        "## Editorial direction\nReconsider the original question in draft-01.pdf p. 2.\n")
if "## Four reports" in prompt:
    assert name=="codex"
    assert "H100" in prompt and "H200" in prompt
    labels=["ACL-1","History-1","ACL-2","History-2"]
    for label in labels:
        report=Path("reports/"+label+".md").read_text()
        assert "[redacted]" in report
        assert not re.search(r"claude|gpt|codex|openai|opus|astra", report,re.I)
    assert not any("logs" in f or "inputs.json" in f for f in papers)
    assert "[redacted]" in Path("feedback/note-01.txt").read_text()
    assert "H100" in Path("evidence/PLANNING_CONTEXT.md").read_text()
    assert "alternative" in Path("evidence/paired.csv").read_text()
    response=""
    for filename, headings in __STRATEGY__.items():
        body = sections(headings)
        if filename=="handoff.md":
            body=body.replace("## Scope and prerequisites\n",
                "## Scope and prerequisites\nMODE: EXPERIMENTS\n")
        if filename=="plan.md":
            body=editorial(body)
            body=body.replace("## What readers should remember\n",
                "## What readers should remember\nTwo equal scores can hide different mistakes.\n")
            body=body.replace("## Four reports\n","## Four reports\n"+" ".join(labels)+"\n")
            body=body.replace("## Writer brief\n","## Writer brief\nWrite the paper from existing results in draft-01.pdf.\n")
            body+="Trace the claim to evidence/paired.csv.\n"
        else:
            body+="Evidence from the third page supports the central claim. "*5
        response += "BEGIN "+filename+"\n"+body+"\nEND "+filename+"\n"
elif "## ACL assessment" in prompt:
    assert papers==["/work/history/draft-01.pdf","/work/submission.pdf"]
    assert all(p in args[-1] for p in papers)
    assert "H100" in prompt and "H200" in prompt
    response=sections(__HISTORY__).replace("## Evolution across drafts",
        "## Evolution across drafts\ndraft-01.pdf p. 1 introduced a new method.")
    response=editorial(response)
    response+="HISTORY COVERAGE: COMPLETE\n"
else:
    assert papers==["/work/submission.pdf"]
    assert "early drafts" not in args[-1] and "Editorial direction" not in prompt
    assert all(term not in prompt for term in ("research loop", "H100", "H200", "Slurm"))
    response=sections(__ACL__) + "SOUNDNESS: 4\nEXCITEMENT: 3.5\nOVERALL: 4.5\nCONFIDENCE: 4\nETHICS REVIEW: NO\n"
if "## Four reports" not in prompt:
    response += "Reported by "+name+"\n"
if name=="claude":
    print(json.dumps({"result":response, "total_cost_usd":0.01, "is_error":False}))
else:
    Path(args[args.index("-o")+1]).write_text(response)
    print(json.dumps({"type":"turn.completed","usage":{"output_tokens":12}}))
"""


@pytest.fixture
def mock(tmp_path):
    repo = tmp_path / "repo"
    root = repo / "autoresearch"
    root.mkdir(parents=True)
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex/AGENTS.md").write_text("GLOBAL")
    (repo / "AGENTS.md").write_text("SECRET")
    (repo / "CLAUDE.md").write_text("SECRET")
    sibling = tmp_path / "private.md"
    sibling.write_text("OTHER PANEL")
    for file in [*ROOT.glob("*.py"), ROOT / "LEDGER.md", ROOT / "THESIS.md"]:
        shutil.copy(file, root)
    shutil.copytree(ROOT / "prompts", root / "prompts")
    (repo / "paper.pdf").write_bytes(b"%PDF-fixture")
    (repo / "old.pdf").write_bytes(b"%PDF-old")
    (repo / "older.md").write_text("Claude Opus 5.5 considered this. GPT-6.3 agreed.")
    (repo / "audit.md").write_text("PRIVATE AUDIT")
    (repo / "paired.csv").write_text("case,alternative\n13,2\n")
    (root / "PLANNING_CONTEXT.md").write_text("Historical Slurm H100/H200 costs")
    config = (ROOT / "config.example.toml").read_text()
    (root / "config.toml").write_text(
        config.split("[paper]")[0]
        + f'''
[paper]
pdf="paper.pdf"
pdf_sha256="{hashlib.sha256(b"%PDF-fixture").hexdigest()}"
[history]
previous_pdfs=["old.pdf"]
[strategy]
web_search="live"
optional_feedback=["older.md"]
results=["autoresearch/PLANNING_CONTEXT.md","paired.csv"]
verification="audit.md"
[runner]
rounds="rounds"
timeout_seconds=10
retries=1
'''
    )
    for cmd in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "start"],
    ):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    scripts = tmp_path / "bin"
    scripts.mkdir()
    for name in ("claude", "codex"):
        script = scripts / name
        script.write_text(
            FAKE.replace("__REPO__", str(repo))
            .replace("__SIBLING__", str(sibling))
            .replace("__ACL__", repr(contracts.ACL))
            .replace("__HISTORY__", repr(contracts.HISTORY))
            .replace("__STRATEGY__", repr(contracts.STRATEGY))
        )
        script.chmod(0o700)

    def run(stage, check=True):
        proc = subprocess.run(
            [sys.executable, str(root / "ar.py"), stage, "1"],
            cwd=repo,
            env=dict(os.environ, HOME=str(home), PATH=f"{scripts}:/usr/bin:/bin"),
            capture_output=True,
            text=True,
            timeout=45,
        )
        if check:
            assert not proc.returncode, proc.stdout + proc.stderr
        return proc

    return run, root / "rounds/round-001", scripts


def test_end_to_end(mock):
    run, folder, _ = mock
    assert run("strategy", False).returncode
    run("round")
    assert json.loads((folder / "state.json").read_text())["stage"] == "gate"
    assert len(list((folder / "logs").rglob("call.json"))) == 5
    brief = (folder / "strategy/writer_brief.md").read_text()
    assert "draft-01.pdf" in brief and "ACL-1" not in brief and "## Experiments" not in brief
    assert "paired.csv" not in brief
    guide = (folder / "strategy/evidence_guide.md").read_text()
    assert "paired.csv" in guide and "ACL-1" not in guide
    receipt = json.loads((folder / "strategy/receipt.json").read_text())
    assert receipt["strategy_mode"] == "EXPERIMENTS" and receipt["strategy_format"] == 5
    plan = (folder / "strategy/plan.md").read_text()
    assert plan.startswith("## Why this question matters\n")
    opening = contracts.shared_opening(plan)
    assert opening.startswith("Two equal scores can hide different mistakes.")
    gate = (folder / "strategy/gate.md").read_text()
    assert gate.startswith(f"## {contracts.TAKEAWAY}\n{opening}## Strategy summary")
    assert brief.startswith(opening) and opening not in guide
    assert gate.count(opening) == brief.count(opening) == 1
    assert "## Why this question matters" not in brief + guide
    assert "Reconsider the original question" in plan
    assert "Reconsider the original question" not in brief + guide
    assert receipt["web_search"] == "live" and receipt["search_events"] == 1
    for role in ("acl_reviewer", "history_reviewer"):
        echoed = [
            json.loads((folder / f"logs/reviews/{family}/{role}/attempt-001/stderr").read_text())
            for family in ("claude", "gpt")
        ]
        assert echoed[0] == echoed[1]
    for family in ("claude", "gpt"):
        report = folder / "reviews" / family / "history_reviewer"
        assert json.loads((report / "receipt.json").read_text())["history_format"] == 2
    files = list((folder / "strategy").iterdir())
    original = {file: file.stat().st_mtime_ns for file in files}
    run("round")
    assert original == {file: file.stat().st_mtime_ns for file in files}
    assert len(list((folder / "logs").rglob("call.json"))) == 5
    (folder / "reviews/gpt/acl_reviewer/response.md").write_text("changed")
    assert run("round", False).returncode


def test_fail_closed_and_resume(mock):
    run, folder, scripts = mock
    cli = scripts / "claude"
    normal = cli.read_text()
    cli.write_text(normal.replace("OVERALL: 4.5", "OVERALL: 4.3"))
    assert run("round", False).returncode
    assert len(list((folder / "logs").rglob("call.json"))) == 5
    assert not (folder / "strategy").exists()
    assert run("strategy", False).returncode
    cli.write_text(normal)
    run("round")
    assert len(list((folder / "logs").rglob("call.json"))) == 7
    assert (folder / "strategy/plan.md").exists()
    (folder.parents[2] / "old.pdf").write_bytes(b"%PDF-replaced")
    assert "changed since freeze" in run("round", False).stderr


@pytest.mark.parametrize(
    "original, replacement",
    [
        ("HISTORY COVERAGE: COMPLETE", "HISTORY COVERAGE: INCOMPLETE"),
        ("draft-01.pdf p. 1", "an unknown draft"),
        ("in draft-01.pdf p. 2", "in an earlier draft"),
    ],
)
def test_incomplete_history_blocks_strategy(mock, original, replacement):
    run, folder, scripts = mock
    cli = scripts / "claude"
    cli.write_text(cli.read_text().replace(original, replacement))
    assert run("round", False).returncode
    assert not (folder / "reviews/claude/history_reviewer").exists()
    assert not (folder / "logs/strategy").exists()
    assert run("strategy", False).returncode
    assert not (folder / "logs/strategy").exists()


def test_earlier_question_requires_more_than_a_chronology():
    history = [f"history/draft-{i:02}.pdf" for i in range(1, 6)]
    assert contracts.early_drafts(history) == ["draft-01.pdf", "draft-02.pdf", "draft-03.pdf"]
    assert contracts.early_drafts(history[:4]) == ["draft-01.pdf", "draft-02.pdf"]
    assert contracts.early_drafts(history[:1]) == ["draft-01.pdf"]
    report = (ROOT / "prompts/reviewers/history_reviewer.md").read_text()
    report = report.replace(
        "## Evolution across drafts", "## Evolution across drafts\n" + "\n".join(history)
    )
    report += "\nHISTORY COVERAGE: COMPLETE\n"
    for name in ("draft-05.pdf", "draft-99.pdf", "fake-draft-01.pdf"):
        recent = report.replace("## Editorial direction", f"## Editorial direction\n{name} p. 2")
        with pytest.raises(ValueError, match="early PDF"):
            contracts.review(recent, "history_reviewer", history)
    # Rejecting the early proposal is a valid editorial decision.
    contracts.review(
        report.replace(
            "## Editorial direction", "## Editorial direction\nRetire `draft-02.pdf`, p. 3."
        ),
        "history_reviewer",
        history,
    )


def test_strategy_must_consider_an_early_source_in_its_own_argument(mock):
    run, folder, scripts = mock
    run("reviews")
    cli = scripts / "codex"
    cli.write_text(cli.read_text().replace("in draft-01.pdf p. 2", "in draft-99.pdf p. 2"))
    assert "early PDF" in run("strategy", False).stdout
    assert not (folder / "strategy").exists()


@pytest.mark.parametrize("text", ["", "I cannot review this", "BEGIN plan.md\n## Foo\nEND plan.md"])
def test_bad_messages(text):
    with pytest.raises(ValueError):
        contracts.split_strategy(text)
    with pytest.raises(ValueError):
        contracts.review(text, "acl_reviewer")


def test_staged_resume_and_prompt_drift(mock):
    run, folder, _ = mock
    run("reviews")
    assert not (folder / "strategy").exists()
    assert json.loads((folder / "state.json").read_text())["status"] == "complete"
    run("strategy")
    assert len(list((folder / "logs").rglob("call.json"))) == 5
    hashes = [
        json.loads((folder / f"reviews/{family}/acl_reviewer/receipt.json").read_text())
        for family in ("gpt", "claude")
    ]
    assert hashes[0]["prompt_sha256"] == hashes[1]["prompt_sha256"]
    assert hashes[0]["usage"]["output_tokens"] == 12
    assert hashes[1]["cost_usd"] == 0.01
    assert {h["effort"] for h in hashes} == {"xhigh"}
    prompt = folder.parents[1] / "prompts/strategist.md"
    prompt.write_text("Changed after freeze")
    assert "drift" in run("strategy", False).stderr
    assert len(list((folder / "prompts_used").glob("preview-*"))) == 1
    assert len(list((folder / "logs").rglob("call.json"))) == 5


def test_cli_version_change_blocks_start(mock):
    run, folder, scripts = mock
    cli = scripts / "codex"
    cli.write_text(cli.read_text().replace("0.177.4", "0.177.5"))
    assert "repeat M0" in run("round", False).stderr
    assert not (folder / "logs").exists()


def test_invalid_strategy_stops_at_boundary(mock):
    run, folder, scripts = mock
    cli = scripts / "codex"
    cli.write_text(cli.read_text().replace('END "+filename', 'MISSING "+filename'))
    assert run("round", False).returncode
    assert json.loads((folder / "state.json").read_text())["stage"] == "strategy"
    assert len(list((folder / "logs/strategy").rglob("call.json"))) == 2
    assert not (folder / "strategy").exists()


def test_writer_brief_must_match_strategy_on_resume(mock):
    run, folder, _ = mock
    run("round")
    (folder / "strategy/writer_brief.md").write_text("Changed assignment")
    assert "changed strategy mode or writer brief" in run("round", False).stderr
    assert len(list((folder / "logs").rglob("call.json"))) == 5


def test_changed_summary_opening_stops_resume(mock):
    run, folder, _ = mock
    run("round")
    gate = folder / "strategy/gate.md"
    gate.write_text(gate.read_text().replace("Two equal scores", "Two different scores"))
    assert "changed output strategy/gate.md" in run("round", False).stderr
    assert len(list((folder / "logs").rglob("call.json"))) == 5


def test_evidence_guide_checked_on_resume(mock):
    run, folder, _ = mock
    run("round")
    (folder / "strategy/evidence_guide.md").write_text("Different records")
    assert "changed output strategy/evidence_guide.md" in run("round", False).stderr
    assert len(list((folder / "logs").rglob("call.json"))) == 5


def test_strategy_can_run_without_search(mock):
    run, folder, _ = mock
    config = folder.parents[1] / "config.toml"
    config.write_text(config.read_text().replace('web_search="live"', 'web_search="disabled"'))
    run("round")
    receipt = json.loads((folder / "strategy/receipt.json").read_text())
    assert receipt["web_search"] == "disabled" and receipt["search_events"] == 0


def test_evidence_is_frozen_before_strategy(mock):
    run, folder, _ = mock
    run("reviews")
    (folder.parents[2] / "paired.csv").write_text("changed rows")
    assert "changed since freeze" in run("strategy", False).stderr
    assert not (folder / "logs/strategy").exists()


def test_duplicate_result_names_fail_before_calls(mock):
    run, folder, _ = mock
    config = folder.parents[1] / "config.toml"
    config.write_text(config.read_text().replace('"paired.csv"', '"paired.csv","old/paired.csv"'))
    assert "duplicate evidence name" in run("round", False).stderr
    assert not (folder / "logs").exists()


def test_named_results_mount_and_validate(mock):
    run, folder, _ = mock
    repo = folder.parents[2]
    config = folder.parents[1] / "config.toml"
    (repo / "sub").mkdir()
    (repo / "sub/summary.json").write_text('{"ok": true}\n')
    original = config.read_text()
    config.write_text(
        original + '\n[strategy.named_results]\n"../escape.json" = "sub/summary.json"\n'
    )
    assert "invalid evidence name" in run("round", False).stderr
    assert not (folder / "logs").exists()
    config.write_text(
        original + '\n[strategy.named_results]\n"paired.csv" = "sub/summary.json"\n'
    )
    assert "duplicate evidence name" in run("round", False).stderr
    assert not (folder / "logs").exists()
    config.write_text(
        original + '\n[strategy.named_results]\n"study_a.json" = "sub/summary.json"\n'
    )
    run("round")
    assert (folder / "snapshot/evidence/study_a.json").read_text() == '{"ok": true}\n'


def test_legacy_plans_only_accepted_as_archives(mock):
    import pipeline

    run, folder, _ = mock
    run("round")
    strategy = folder / "strategy"
    raw = (strategy / "response.md").read_text()
    old_sections = "## Submission decision\nA prior argument.\n## Four reports\nACL-1 ACL-2 History-1 History-2\n## Program and priorities\nEvidence here.\n## Experiments\nPrior protocol.\n## Writer brief\n"
    old_plan = old_sections + "Review the earlier evidence and write a complete paper. " * 5
    old_raw = "BEGIN plan.md\n" + old_plan.strip() + "\nEND plan.md" + raw.split("END plan.md")[1]
    with pytest.raises(ValueError, match="expected headings"):
        contracts.split_strategy(old_raw)
    (strategy / "plan.md").write_text(old_plan.strip() + "\n")
    (strategy / "response.md").write_text(old_raw)
    (strategy / "gate.md").write_text(contracts.split_strategy(old_raw, version=1)["gate.md"])
    (strategy / "writer_brief.md").write_text(contracts.writer_brief(old_plan))
    (strategy / "evidence_guide.md").unlink()
    receipt = json.loads((strategy / "receipt.json").read_text())
    del receipt["strategy_format"]
    receipt["sha256"] = hashlib.sha256(old_raw.encode()).hexdigest()
    (strategy / "receipt.json").write_text(json.dumps(receipt))
    assert pipeline.completed(folder, "strategy", "strategist")


@pytest.mark.parametrize("version", [2, 3, 4])
def test_earlier_rounds_still_verify_but_new_calls_require_current_sections(mock, version):
    import pipeline

    run, folder, _ = mock
    run("round")
    for key, role in [
        ("reviews/claude/history_reviewer", "history_reviewer"),
        ("strategy", "strategist"),
    ]:
        directory = folder / key
        raw = (directory / "response.md").read_text()
        old = raw
        if role == "strategist":
            start = raw.index("## Submission decision\n")
            prefix = (
                raw[: raw.index(f"## {contracts.TAKEAWAY}\n")]
                if version == 4
                else "BEGIN plan.md\n"
            )
            old = prefix + raw[start:]
        if role == "history_reviewer" or version == 2:
            before, after = old.split("## Editorial direction\n")
            old = before + "## " + after.split("\n## ", 1)[1]
        with pytest.raises(ValueError, match="expected headings"):
            pipeline.validate(old, role, folder)
        receipt = json.loads((directory / "receipt.json").read_text())
        if role == "history_reviewer":
            del receipt["history_format"]
        else:
            receipt["strategy_format"] = version
            files = contracts.split_strategy(old, version=version)
            assert not contracts.shared_opening(files["plan.md"])
            for name in ("plan.md", "gate.md"):
                (directory / name).write_text(files[name])
            (directory / "writer_brief.md").write_text(contracts.writer_brief(files["plan.md"]))
        receipt["sha256"] = hashlib.sha256(old.encode()).hexdigest()
        (directory / "response.md").write_text(old)
        (directory / "receipt.json").write_text(json.dumps(receipt))
        assert pipeline.completed(folder, key, role)


@pytest.mark.parametrize(
    "heading",
    [
        contracts.QUESTION,
        contracts.TAKEAWAY,
        "Candidate papers",
        "Literature check",
        "Evidence guide",
        "Editorial direction",
    ],
)
def test_incomplete_decision_rejected(mock, heading):
    run, folder, scripts = mock
    cli = scripts / "codex"
    run("reviews")
    cli.write_text(cli.read_text().replace(heading, "Missing"))
    assert run("round", False).returncode
    assert not (folder / "strategy").exists()


def test_private_labels_rejected_in_guide(mock):
    run, folder, scripts = mock
    cli = scripts / "codex"
    cli.write_text(cli.read_text().replace("Trace the claim", "History-2 attributes the claim"))
    assert "private strategy labels" in run("round", False).stdout
    assert not (folder / "strategy").exists()


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ("History-2 found that two equal scores", "private strategy labels"),
        ("New conclusion.\\n\\nTwo equal scores", "expected one paragraph"),
    ],
)
def test_invalid_shared_opening_never_reaches_writer(mock, replacement, error):
    run, folder, scripts = mock
    cli = scripts / "codex"
    cli.write_text(cli.read_text().replace("Two equal scores", replacement))
    assert error in run("round", False).stdout
    assert not (folder / "strategy").exists()


@pytest.mark.parametrize(
    ("role", "headings"),
    [("acl_reviewer", contracts.ACL), ("history_reviewer", contracts.HISTORY)],
)
def test_review_prompt_matches_required_sections(role, headings):
    prompt = (ROOT / "prompts/reviewers" / f"{role}.md").read_text()
    contracts.sections(prompt, headings)


def test_strategy_prompt_matches_required_sections():
    prompt = (ROOT / "prompts/strategist.md").read_text()
    files = contracts.split_strategy(prompt[prompt.index("BEGIN plan.md") :])
    assert "existing evidence only" in contracts.writer_brief(files["plan.md"])
    assert "numerators" in contracts.writing_packet(files["plan.md"])["evidence_guide.md"]
    for mode in ("REWRITE_ONLY", "EXPERIMENTS"):
        assert f"MODE: {mode}" in files["handoff.md"]


@pytest.mark.parametrize("mode", ["", "MODE: MAYBE", "MODE: REWRITE_ONLY\\nMODE: EXPERIMENTS"])
def test_missing_or_ambiguous_decision_stops_at_boundary(mock, mode):
    run, folder, scripts = mock
    cli = scripts / "codex"
    cli.write_text(cli.read_text().replace("MODE: EXPERIMENTS", mode))
    assert run("round", False).returncode
    assert not (folder / "strategy").exists()


FAKE_EXECUTION = r"""#!/usr/bin/python3
import json, os, sys
from pathlib import Path
cli=Path(sys.argv[0]).name
args=sys.argv[1:]
def sections(headings):
    return "".join("## "+title+"\nEvidence about the claim here is tied to the figure on page three.\n" for title in headings)
if args==["--version"]:
    print("1.6.4" if cli=="agy" else "codex-cli 0.177.4")
    sys.exit()
if cli=="squeue":
    assert "--jobs" in args
    if os.getenv("BUSY"):
        print("101")
elif cli=="agy":
    role=args[args.index("--agent")+1]
    assert args[args.index("--model")+1]=="gemini-4-neon-xhigh"
    assert args[args.index("--effort")+1]=="xhigh"
    source=Path(".agents/agents/"+role+".md").read_text()
    if role=="auditor":
        assert "excludeDefaultComponents: true" in source
        assert Path("changes.diff").is_file()
        assert Path("writer_brief.md").is_file()
        assert Path("writer_brief.md").read_text().startswith("Two equal scores")
        assert "paired.csv" in Path("evidence_guide.md").read_text()
        assert "alternative" in Path("evidence/paired.csv").read_text()
        assert Path("history/draft-01.pdf").read_bytes()==b"%PDF-old"
        assert Path("evidence/audit.md").read_text()=="PRIVATE AUDIT"
        if "MODE: REWRITE_ONLY" in Path("handoff.md").read_text():
            assert not Path("experiments").exists() and not Path("allocation.json").exists()
        else:
            assert "collected" in Path("experiments/results_summary.md").read_text()
        assert not Path("AGENTS.md").exists()
        response="VERDICT: "+os.getenv("VERDICT","CLEAN")+"\n"+sections(
            ["Evidence inspected","Checks","Consequences","Could not verify"])
    else:
        assert "excludeDefaultComponents" not in source
        assert role=="experimenter"
        target=Path("experiments/jobs.json")
        target.parent.mkdir(exist_ok=True)
        jobs=json.loads(target.read_text())["jobs"] if target.exists() else []
        if not jobs or len(jobs)==1:
            jobs.append(dict(id=str(101+len(jobs)), cluster="test", experiment="E1",
                seed=17,attempt=len(jobs)+1,output="fake",submitted_at="time"))
            target.write_text(json.dumps({"jobs":jobs}))
        else:
            Path("experiments/results_summary.md").write_text("collected")
        response="recorded"
    print(json.dumps(dict(response=response,status="SUCCESS")))
elif cli=="codex":
    assert "workspace-write" in args
    assert 'model_reasoning_effort="xhigh"' in args
    assert any(a.startswith("developer_instructions=") for a in args)
    assert "gpt-6.3-astra" in args
    assert Path("private/inputs/audit.md").read_text().startswith("VERDICT: CLEAN")
    packet=Path("private/inputs")
    assert (packet/"history/draft-01.pdf").read_bytes()==b"%PDF-old"
    assert (packet/"submission.pdf").read_bytes()==b"%PDF-fixture"
    assert not (packet/"feedback").exists() and not (packet/"reports").exists()
    assert not (packet/"evidence/PLANNING_CONTEXT.md").exists()
    brief=(packet/"writer_brief.md").read_text()
    assert brief.startswith("Two equal scores") and "Write the paper" in brief
    assert "ACL-1" not in brief and "## Experiments" not in brief
    assert "paired.csv" in (packet/"evidence_guide.md").read_text()
    assert "alternative" in (packet/"evidence/paired.csv").read_text()
    if "MODE: REWRITE_ONLY" in (packet/"handoff.md").read_text():
        assert not (packet/"plan.md").exists() and not (packet/"experiments").exists()
    Path("private/synthesis.md").write_text("synthesis")
    Path("submission/main.tex").write_text("new edition")
    Path("submission/paper.pdf").write_bytes(b"%PDF-new")
    Path(args[args.index("-o")+1]).write_text(sections(
        ["Synthesis","Edition","Claims and changes","Number provenance","Unresolved"]))
"""


def prepare_iteration(mock, rewrite=False):
    first, old, scripts = mock
    if rewrite:
        cli = scripts / "codex"
        cli.write_text(cli.read_text().replace("MODE: EXPERIMENTS", "MODE: REWRITE_ONLY"))
    first("round")
    repo = old.parents[2]
    folder = old.parent / "round-002"
    root = old.parents[1]
    config = root / "config.toml"
    for name in ("agy", "squeue", "codex"):
        program = scripts / name
        program.write_text(FAKE_EXECUTION)
        program.chmod(0o700)

    def run(*args, check=True, **settings):
        proc = subprocess.run(
            [sys.executable, str(root / "ar.py"), *args, "2"],
            cwd=repo,
            env=dict(
                os.environ,
                HOME=str(scripts.parent / "home"),
                PATH=f"{scripts}:/usr/bin:/bin",
                GIT_AUTHOR_NAME="test",
                GIT_COMMITTER_NAME="test",
                GIT_AUTHOR_EMAIL="test@example.com",
                GIT_COMMITTER_EMAIL="test@example.com",
                **settings,
            ),
            capture_output=True,
            text=True,
            timeout=45,
        )
        if check:
            assert not proc.returncode, proc.stdout + proc.stderr
        return proc

    assert run("experiment", "launch", check=False).returncode
    assert run("audit", check=False).returncode
    assert not folder.exists()
    cfg = config.read_text().replace('run_scope = "review_only"', 'run_scope = "full"')
    cfg = cfg.replace("experiments_enabled = false", "experiments_enabled = true")
    cfg = cfg.replace("[paper]", '[paper]\nsource="edition/main.tex"\nmain_pages=8\nbuild=["fake"]')
    config.write_text(cfg)
    (repo / "edition").mkdir()
    (repo / "edition/main.tex").write_text("original")
    (repo / "edition/paper.pdf").write_bytes(b"%PDF-original")
    return run, folder


@pytest.fixture
def execution_lab(mock):
    run, folder = prepare_iteration(mock)
    repo = folder.parents[2]
    allocation = repo / ".runtime/authorizations/round-002.json"
    allocation.parent.mkdir(parents=True)
    allocation.write_text(
        json.dumps(
            {
                "round": 2,
                "authorized": True,
                "scientifically_ready": True,
                "cluster": "test",
                "max_gpu_hours": 1,
                "scope": "fake",
            }
        )
    )
    stop = repo / ".runtime/STOP_ALL_EXPERIMENTS.json"
    stop.touch()
    assert "stop active" in run("experiment", "launch", check=False).stderr
    stop.unlink()
    assert run("experiment", "launch").stdout.strip() == "wait"
    assert run("experiment", "launch").stdout.strip() == "wait"
    assert run("wait", BUSY="yes").stdout.strip() == "wait"
    assert run("experiment", "collect", check=False).returncode
    assert run("wait").stdout.strip() == "collect"
    assert run("experiment", "collect").stdout.strip() == "wait"
    assert run("wait").stdout.strip() == "collect"
    assert run("experiment", "collect").stdout.strip() == "audit"
    assert run("write", check=False).returncode
    return run, folder


def test_mock_edition_and_resubmission(execution_lab):
    run, folder = execution_lab
    assert run("audit").stdout.strip() == "write"
    assert run("write").stdout.strip() == "edition_complete"
    assert (folder / "paper/submission/main.tex").read_text() == "new edition"
    assert (folder.parents[2] / "edition/main.tex").read_text() == "original"
    assert (folder / "paper/private/synthesis.md").is_file()
    assert len(json.loads((folder / "experiments/jobs.json").read_text())["jobs"]) == 2


def test_rewrite_only_skips_jobs_but_requires_audit(mock):
    run, folder = prepare_iteration(mock, rewrite=True)
    for action in [("experiment", "launch"), ("experiment", "collect"), ("wait",), ("write",)]:
        assert run(*action, check=False).returncode
    assert not folder.exists()
    assert run("audit").stdout.strip() == "write"
    assert run("write").stdout.strip() == "edition_complete"
    assert not (folder / "experiments").exists()
    assert not (folder / "allocation.json").exists()
    assert not (folder / "logs/wait").exists()


def test_rewrite_only_respects_blocking_audit(mock):
    run, folder = prepare_iteration(mock, rewrite=True)
    assert run("audit", VERDICT="BLOCKING").stdout.strip() == "blocked"
    assert run("write", check=False).returncode
    assert not (folder / "paper").exists()


def test_rewrite_checks_prior_drafts(mock):
    run, folder = prepare_iteration(mock, rewrite=True)
    assert run("audit").stdout.strip() == "write"
    (mock[1] / "snapshot/history/draft-01.pdf").write_bytes(b"%PDF-changed")
    assert "snapshot drift" in run("write", check=False).stderr
    assert not (folder / "paper").exists()


def test_blocking_audit_stops_writer(execution_lab):
    run, folder = execution_lab
    assert run("audit", VERDICT="BLOCKING").stdout.strip() == "blocked"
    assert run("write", check=False).returncode
    assert not (folder / "paper").exists()
    assert not (folder / "logs/writer").exists()


def test_changed_evidence_stops_writer(execution_lab):
    run, folder = execution_lab
    run("audit")
    (folder / "experiments/results_summary.md").write_text("altered")
    assert "stale" in run("write", check=False).stderr
    assert not (folder / "paper").exists()


def test_port_blocks_stop_and_missing_source(mock):
    run, folder = prepare_iteration(mock, rewrite=True)
    root = folder.parents[1]
    stop = root / "STOP"
    stop.touch()
    assert "stop active" in run("audit", check=False).stderr
    stop.unlink()
    assert run("audit").stdout.strip() == "write"
    config = root / "config.toml"
    config.write_text(config.read_text().replace('source="edition/main.tex"', 'source=""'))
    assert "isolated manuscript" in run("write", check=False).stderr
    assert not (folder / "paper").exists()
