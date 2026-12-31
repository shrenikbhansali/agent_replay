"""Empirical changes of teacher choice. Original screen decisions stay fixed."""


def tasks(node, work, out):
    home = out / "teacher"
    for j in range(4):
        for key in ("math", "q314", "o332", "code"):
            name = f"replay-{key}-{j}"
            deps = (
                [f"replay-{k}-{j}" for k in ("q314", "o332")]
                if key == "code"
                else ["bank-m"]
                if key == "math"
                else ["extra-r1"]
            )
            yield node(
                name,
                home / f"{key}-{j}.json",
                {"math": 30, "code": 23, "q314": 37, "o332": 50}[key],
                f"python3 -m v4.replay_teacher {key} {j}",
                deps,
                "h100" if key == "q314" else "h200",
            )
