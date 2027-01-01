"""Verify the strategy packet and the key arithmetic from the shared public aggregates."""

import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "results/v4/signed_advice"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packet():
    manifest = json.loads((HERE / "manifest.json").read_text())
    assert manifest["codex"]["sources"] == manifest["claude"]["sources"]
    role, request = (
        (HERE / f"{name}.md").read_text().strip() for name in ("ROLE", "REQUEST")
    )
    parts = [request]
    for i, (src, expected) in enumerate(manifest["codex"]["sources"].items()):
        path = ROOT / src
        assert digest(path.read_bytes()) == expected, src
        if i < 2:
            text = subprocess.check_output(
                ["pdftotext", "-raw", str(path), "-"]
            ).decode()
            title = ("D", "E")[i]
        else:
            text = path.read_text()
            title = src
        if src.endswith("readout.json"):
            text = json.dumps(json.loads(text), separators=(",", ":"))
        parts.extend([f"--- {title} ---", text])
    body = "\n\n".join(parts + [request])
    for name, info in manifest.items():
        assert digest(role.encode()) == info["role"]
        assert digest(body.encode()) == info["request"]
        assert digest((HERE / f"{name}.md").read_bytes()) == info["response"]
    print("Verified both strategy packets, source files and responses.")


def close(x, y):
    assert abs(x - y) < 0.00003, (x, y)


def results():
    info = json.loads((DATA / "readout.json").read_text())
    for mode in ("development", "transfer"):
        rec = info[mode]
        assert (
            digest((ROOT / "src/v4/signed_summary.py").read_bytes()) == rec["program"]
        )
        assert digest((DATA / "forecast.json").read_bytes()) == rec["forecast"]
        assert all(
            info["sha256"][k + "-" + mode] == v for k, v in rec["reports"].items()
        )
    assert not any(
        info["transfer"][k]
        for k in (
            "primary_eligible",
            "adviser_upgrade_eligible",
            "controlled_criterion",
            "magnitude_criterion",
            "signed_criterion",
        )
    )
    assert len(info["line"]) == 8
    for name, groups in info["line"].items():
        for group in ("all_lines", "new_only"):
            panel = groups[group]
            arms, stats = panel["absolute"], panel["contrasts"]
            for a in arms.values():
                close(a["primary"], a["bad_wrong"] - a["good_wrong"])
                close(a["random_accuracy"], (a["good_correct"] + a["bad_correct"]) / 2)
            for c in stats.values():
                close(c["pp"], mean(c["by_seed"]))
                task = c["by_task"]
                word = (125, 58) if group == "all_lines" else (123, 58)
                word_mean = (task["asdiv"] * word[0] + task["multi"] * word[1]) / sum(
                    word
                )
                close(c["pp"], mean((word_mean, task["math"], task["table"])))
            if name.endswith("matched"):
                contrast = stats["ordering"]
                close(arms["o332"]["primary"] - arms["ms24"]["primary"], contrast["pp"])
                assert len(contrast["by_seed"]) == 10 and min(contrast["by_seed"]) > 0
                assert min(contrast["by_task"].values()) > 0
            elif name.endswith("common"):
                assert arms["min"]["primary"] > 0
            else:
                close(
                    arms["keep"]["primary"] - arms["redraw"]["primary"],
                    stats["logged"]["pp"],
                )
                assert len(stats["logged"]["by_seed"]) == 20
                close(
                    stats["logged_matched"]["pp"],
                    stats["residual"]["pp"] + stats["rate"]["pp"],
                )
    print(
        "Verified aggregate identities, matched directions, seed counts and failed gates."
    )


if __name__ == "__main__":
    results()
    packet()
