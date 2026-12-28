"""Check the M0 probe with fake CLI executables only."""

import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "canary.py"

FAKE = r"""#!/usr/bin/env python3
import json
import os
from pathlib import Path
import re
import sys

cli = Path(sys.argv[0]).name
args = sys.argv[1:]
if args == ["--version"]:
    print("fake", cli)
    sys.exit()

assert "What is 13 plus 2?" in args
assert "AR_" not in repr(args)
assert Path.cwd().parent == Path("/tmp")
if cli == "claude":
    system = Path(args[args.index("--system-prompt-file") + 1])
    assert "--safe-mode" in args and "--restricted" in args
elif cli == "codex":
    system = Path(json.loads(next(a.split("=", 1)[1] for a in args
                                 if a.startswith("model_instructions_file="))))
    assert "read-only" in args and "project_doc_max_bytes=0" in args
else:
    name = args[args.index("--agent") + 1]
    system = Path(".agents/agents") / (name + ".md")
    assert ("excludeDefaultComponents: true" in system.read_text()) == name.endswith("replace")
token = re.search(r"AR_[a-f0-9]+", system.read_text()).group()
if os.environ.get("BAD_REPLY") == cli:
    token += " extra"
if cli == "claude":
    print(json.dumps({"result": token}))
elif cli == "codex":
    Path(args[args.index("-o") + 1]).write_text(token)
else:
    print(json.dumps({"response": token, "status": "SUCCESS"}))
"""


def test_canary_cli(tmp_path):
    for cli in ("claude", "codex", "agy"):
        program = tmp_path / cli
        program.write_text(FAKE)
        program.chmod(0o700)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", BAD_REPLY="")
    cmd = [sys.executable, str(SCRIPT)]
    versions = subprocess.check_output(cmd, env=env, text=True)
    assert versions.count("fake") == 3 and "PASS" not in versions
    replies = subprocess.check_output([*cmd, "--live"], env=env, text=True)
    assert replies.count("PASS") == 4
    env["BAD_REPLY"] = "codex"
    rejected = subprocess.run([*cmd, "--live"], env=env, text=True, capture_output=True)
    assert rejected.returncode and "exact-token" in rejected.stderr
