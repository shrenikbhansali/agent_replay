"""Paired fits across two domains, two students and five seeds on the registered crossing."""

from itertools import product


def tasks(node, work, out):
    reports = out.parents[2] / "results/v4/moving_boundary"
    runs = out.parent / "moving_boundary"
    program = "python3 -m v4.moving_boundary"
    panels = {"python": ("apps",), "sql": ("bird", "spider")}
    parents = {}
    for mode, family in product(panels, ("qwen3", "o37")):
        key = mode + "_" + family
        parents[key] = []
        yield node(
            "boundary-input-" + key,
            reports / (key + "_inputs.json"),
            18,
            f"{program} enroll {mode} {family}",
            device="cpu",
        )
    for seed, mode, family, arm in product(
        range(153301, 153306),
        panels,
        ("qwen3", "o37"),
        ("Flow", "Llow", "Fhigh", "Lhigh"),
    ):
        key = mode + "_" + family
        name = f"{key}_{arm}_{seed}"
        tag = f"boundary-{name}"
        args = f"{mode} {family} {arm} {seed}"
        yield node(
            tag,
            runs / name / "complete.json",
            58,
            f"{program} run {args}",
            ["boundary-input-" + key],
            "h200" if family == "qwen3" else "h100",
        )
        yield node(
            tag + "-check",
            reports / "checks" / (name + ".json"),
            40,
            f"{program} check {args}",
            [tag],
            "cpu",
        )
        parents[key].append(tag + "-check")
    for mode, family in product(panels, ("qwen3", "o37")):
        for panel in panels[mode]:
            yield node(
                f"boundary-{panel}-{family}-report",
                reports / f"{panel}_{family}.json",
                32,
                f"python3 -m v4.boundary_report {panel} {family}",
                parents[mode + "_" + family] + [f"linkgrid-report-{panel}-{family}"],
                "cpu",
            )
