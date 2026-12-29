"""Offline packet for review of a paper with the actual supplement sources.

Keep the prompt isolated from all previous reviews and any local identifiers.
Inputs are the anonymous review PDF and the public archives in its paper folder.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from packet import HERE, digest, render


def excerpt(filename, raw, archive):
    """Keep the limiting order, without supplying MB of repetitive integers."""
    x = json.loads(raw)
    if filename == "multipliers.json":
        selected = {}
        for task, groups in x.items():
            cases = json.loads(archive.read(task + "_records.json"))["cases"]
            selected[task] = {}
            for name, values in groups.items():
                case = cases[name]
                k = next(
                    i
                    for i, r in enumerate(case["records"])
                    if r["order"] == case["bound"]["order"]
                )
                assert len(values) == len(case["records"]) == 720
                selected[task][name] = {"index_in_full_file": k, "entry": values[k]}
        return selected
    assert filename.endswith("_records.json")
    for case in x["cases"].values():
        assert len(case["records"]) == 720
        limited = [s for s in case["records"] if s["order"] == case["bound"]["order"]]
        assert len(limited) == 1
        case["records"] = limited
    return x


def describe(z, used):
    items = [f"[[archive {z.name}]]"]
    with ZipFile(z) as archive:
        files = sorted(archive.namelist())
        digests = {k: digest(archive.read(k)) for k in files}
        assert len(files) == len(digests)
        assert {
            r[66:]: r[:64] for r in archive.read("SHA256SUMS").decode().splitlines()
        } == {k: h for k, h in digests.items() if k != "SHA256SUMS"}
        for k in files:
            part = archive.read(k)
            ref = f"{z.name} / {k}"
            items.append(f"[[{ref}]]")
            if digests[k] in used:
                items.append(f"Identical bytes supplied above at {used[digests[k]]}.")
                continue
            used[digests[k]] = ref
            if k.endswith(".npz"):
                from io import BytesIO

                import numpy as np

                with np.load(BytesIO(part), allow_pickle=False) as f:
                    shape = {n: list(f[n].shape) for n in f.files}
                    demo = f["options"][:3].tolist() if "options" in shape else None
                items.append(
                    "Numeric arrays omitted. Shapes and first three option totals if available. "
                    + json.dumps(
                        {"shapes": shape, "example": demo}, separators=(",", ":")
                    )
                )
            elif k == "decisions.json" and z.name == "chooser.zip":
                items.append(json.dumps(json.loads(part), separators=(",", ":")))
            elif k == "panels_grade.json":
                grade = json.loads(part)
                samples = {}
                for key, value in grade["files"].items():
                    family = key.split("-")[0]
                    samples.setdefault(family, {"example": key, **value})
                items.append(
                    "EXCERPT. Array metadata for the first panel of each study. "
                    "Other panel names and shapes are shown with their data files."
                )
                items.append(
                    json.dumps(
                        {
                            "version": grade["version"],
                            "prompts": grade["prompts"],
                            "sample": samples,
                        },
                        separators=(",", ":"),
                    )
                )
            elif k == "panels.json":
                panels = json.loads(part)
                items.append(
                    "Metadata only. Quota decoding rules and exclusion weights omitted."
                )
                items.append(
                    json.dumps(
                        {
                            name: {
                                k: v
                                for k, v in row.items()
                                if k not in ("rules", "exclusions")
                            }
                            for name, row in panels.items()
                        },
                        separators=(",", ":"),
                    )
                )
            elif k.startswith("winners/") and k.endswith(".json"):
                state = json.loads(part)
                for s in state["schedules"]:
                    v = s.pop("counts")
                    s["omitted_counts_rows"] = len(v)
                    s["supplied_first_counts"] = v[0]
                items.append(
                    "EXCERPT. Complete integer quotas omitted after the first row of each schedule. Full file hashes above."
                )
                items.append(json.dumps(state, separators=(",", ":")))
            elif len(part) > 100000 and k.endswith(".json"):
                items.append(
                    "EXCERPT. The complete archive has all 720 orders per case. This display retains "
                    "the record for the limiting order in each case and the corresponding multiplier. "
                    "The archive digest above covers the complete file."
                )
                items.append(
                    json.dumps(excerpt(k, part, archive), separators=(",", ":"))
                )
            else:
                items.append(part.decode("utf-8"))
    return "\n".join(items)


def build(folder, dest):
    paper = folder.name
    src = folder / "build/review" / (paper + ".pdf")
    zs = [folder / "supplement.zip"]
    if paper == "matching":
        zs.extend(
            [folder / "feedback.zip", folder / "winners.zip", folder / "scope.zip"]
        )
    elif paper == "branch":
        zs.append(folder / "lists.zip")
    elif paper == "relay":
        zs = [folder / "workflow.zip"] + [
            folder.parent / "calculation" / (name + ".zip")
            for name in ("channels", "relay", "chooser", "sequences", "joint",
                         "order", "selection", "width")
        ]
    else:
        assert paper == "calculation"
        zs.extend([folder / "selection.zip", folder / "chooser.zip", folder / "sequences.zip", folder / "order.zip", folder / "width.zip", folder / "joint.zip", folder / "relay.zip"])
    packet = dest / "packet"
    render(src, packet)
    name = packet / "submission.txt"
    article = name.read_text(encoding="utf-8")
    standard = (HERE / "REQUEST.md").read_text(encoding="utf-8")
    assert article.startswith(standard)
    used = {}
    body = (
        (HERE / "ARTIFACT_REQUEST.md").read_text(encoding="utf-8")
        + article[len(standard) :]
        + "\n\n[[SUPPLEMENTAL MATERIAL]]\n"
        + "\n\n".join(describe(z, used) for z in zs)
    )
    for bad in [
        "/home/",
        "/storage/",
        "/scratch/",
        "git@",
        "agent_replay",
        "research-acl-",
        "codex-initial.md",
        "followup.md",
    ]:
        assert bad not in body
    assert body.count("[[SUPPLEMENTAL MATERIAL]]") == 1
    name.write_text(body, encoding="utf-8")
    (dest / "replies").mkdir()
    prompt = (HERE / "REVIEWER.md").read_bytes()
    (dest / "system.md").write_bytes(prompt)
    info = {
        "task": paper,
        "pages": body.count("[[page "),
        "sources": {p.name: digest(p.read_bytes()) for p in [src, *zs]},
        "system": digest(prompt),
        "images": digest(
            b"".join(p.read_bytes() for p in sorted(packet.glob("p-*.jpg")))
        ),
        "input": digest(body.encode()),
        "bytes": len(body.encode()),
    }
    (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_folder", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    build(a.paper_folder, a.output)
