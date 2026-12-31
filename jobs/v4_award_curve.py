"""Complete the existing two-decision grid without refitting an archived arm."""

from itertools import product

FAMILIES = ("qwen3", "o37")
PANELS = {"python": ("apps",), "sql": ("bird", "spider")}
SEEDS = (153301, 153302, 153303)
LEVELS = (6, 5, 7, 4, 8)


def archived(mode, family, arm, seed):
    # Inventory on 31 December, fixed independently of later file creation.
    if seed == 153301 or arm[-1] in "48":
        return True
    return (
        seed == 153302
        and arm[-1] == "6"
        and (mode, family, arm) != ("python", "o37", "L6")
    )


def tasks(node, work, out):
    root = out.parents[2]
    runs = out.parent / "prefix_link"
    reports = root / "results/v4/prefix_link"
    manifest = "linkgrid-input"
    yield node(
        manifest,
        out / "curve/input.json",
        30,
        "python3 -m v4.link_inventory",
        device="cpu",
    )
    checks = {(m, f): [] for m in PANELS for f in FAMILIES}
    for k, seed, m, f, s in product(LEVELS, SEEDS, PANELS, FAMILIES, "FL"):
        arm = f"{s}{k}"
        if archived(m, f, arm, seed):
            continue
        suffix = f"{m}_{f}_{arm}_{seed}"
        tag = f"linkgrid-{suffix}"
        args = f"{m} {f} {arm} {seed}"
        yield node(
            tag,
            runs / suffix / "complete.json",
            58 if m == "python" else 56,
            "python3 -m v4.prefix_link run " + args,
            [manifest],
            "h200" if f == "qwen3" else "h100",
        )
        yield node(
            tag + "-check",
            reports / "checks" / (suffix + ".json"),
            40,
            "python3 -m v4.prefix_link check " + args,
            [tag],
            "cpu",
        )
        checks[m, f].append(tag + "-check")
    for (m, f), parents in checks.items():
        for t in PANELS[m]:
            yield node(
                f"linkgrid-report-{t}-{f}",
                reports / f"{t}_{f}_3s_grid.json",
                35,
                f"python3 -m v4.report_link {t} {f} --n 3 --grid",
                parents,
                "cpu",
            )
