"""Bundle the reproducible public-input part only."""

from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256

HERE = Path(__file__).resolve().parent


def pack(dest):
    data = {
        s + ".py": (HERE / (s + ".py")).read_bytes()
        for s in (
            "ppe",
            "audit_gpqa",
            "match",
            "dependence",
            "test_dependence",
            "row_draws",
            "uniform_bound",
            "winner_counts",
            "balanced_files",
            "winner_build",
            "verify_winner",
            "winner_audit",
            "prompt_bound",
            "test_prompt_bound",
            "test_winner",
        )
    }
    for f, b in data.items():
        compile(b, f, "exec")
    for part in sorted((HERE / "winners").glob("*.json")):
        data["winners/" + part.name] = part.read_bytes()
    assert sum(k.endswith(".json") for k in data) == 31
    data["README.md"] = (HERE / "WINNER.md").read_bytes()
    data["requirements.txt"] = b"numpy>=1.24\nscipy>=1.10\n"
    data["SHA256SUMS"] = "".join(
        f"{sha256(payload).hexdigest()}  {name}\n"
        for name, payload in sorted(data.items())
    ).encode()
    with ZipFile(dest, "w") as archive:
        for k, p in sorted(data.items()):
            for tag in (
                b"/storage/",
                b"/home/",
                b"git@",
                b"agent_replay",
                b"research-acl-",
                b"/scratch/",
            ):
                assert tag not in p
            header = ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
            header.external_attr = 0o100644 << 16
            archive.writestr(header, p, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(sha256(Path(dest).read_bytes()).hexdigest())


if __name__ == "__main__":
    pack(sys.argv[1])
