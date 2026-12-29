"""Final-student effects and acceptance counts, cross-checked from public archives."""

from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from hashlib import sha256
import sys
import json
import numpy as np
import matplotlib as mpl

HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1] / "demo/calculation"
SOURCE = HERE.parent / "calculation"
REPORT = HERE.parents[1] / "results/v4"
sys.path.insert(0, str(DEMO))
import channels as ch  # noqa: E402

NAMES = {
    "o37": "OLMo",
    "qwen3": "Qwen",
    "gsm": "GSM8K",
    "svamp": "SVAMP",
    "tab": "TabMWP",
}


def load(name, receipt):
    p = SOURCE / name
    ref = json.loads((REPORT / receipt).read_bytes())
    assert sha256(p.read_bytes()).hexdigest() == ref["archive"]
    with ZipFile(p) as archive:
        assert not archive.testzip() and set(archive.namelist()) == set(ref["hashes"])
        for k, h in ref["hashes"].items():
            assert sha256(archive.read(k)).hexdigest() == h
            if k.endswith((".py", ".md")):
                assert (DEMO / k).read_bytes() == archive.read(k)
        data = {
            m: dict(np.load(BytesIO(archive.read(m + ".npz")), allow_pickle=False))
            for m in ch.MID
        }
    return data, ref


def points(x):
    return f"{x:.1f}".replace("-", "$-$")


def span(e, level="joint"):
    return points(e["mean"]) + " [" + ", ".join(map(points, e[level])) + "]"


def rows(name, x):
    text = "\n".join(" & ".join(map(str, v)) + r" \\" for v in x)
    (HERE / "tables" / (name + ".tex")).write_text(text + "\n")


def panels(data):
    for m in ch.MID:
        for t in ch.TASKS[:3]:
            # Keep both placements paired. Average across problems within a fit.
            x = data[m][t][:, :, :, :, 0, :, :2].mean(3) * 100
            yield m, t, x


def endpoint(x):
    delta = (x[:, :, :, 0] - x[:, :, :, 1]) * np.array([1.0, -1.0])
    t = (delta[:, 0] - delta[:, 1]) / 2
    assert t.shape == (3, 2, 2)
    return dict(Linked=t[:, 0], Independent=t[:, 1])


def fitted(data):
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {"font.size": 8.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42}
    )
    fig, axs = plt.subplots(1, 2, figsize=(6.66, 2.86))
    orig = "#75394b"
    fresh = "#006B6B"
    for j, ax in enumerate(axs):
        ax.set_title(("Accuracy", "Specified mistake")[j], weight="bold", pad=5)
        for i, (m, t, x) in enumerate(panels(data)):
            vals = endpoint(x)
            for b in range(3):
                y = 5 - i + (0.20 - b * 0.20)
                a = float(vals["Linked"][b, j])
                d = float(vals["Independent"][b, j])
                ax.plot([d, a], [y, y], lw=1.1, color="#B3B9C0")
                ax.plot(d, y, "o", ms=3.9, mfc="white", mec=fresh, mew=1.1)
                ax.plot(a, y, "s", ms=3.3, mfc=orig, mec=orig)
        ax.set_yticks(np.arange(5, -1, -1), [NAMES[k] for k in ch.TASKS[:3]] * 2)
        ax.set_ylim(-0.48, 5.48)
        ax.set_xlim(-12, 48)
        ax.set_xticks(range(-10, 41, 10))
        ax.axvline(0, c="#8b939a", lw=0.8, ls=":", zorder=0)
        ax.axhline(2.5, c="#9DA6AB", lw=0.6, zorder=0)
        ax.spines[["top", "left", "right", "bottom"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=2.1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e5e9", lw=0.55)
    for y, label in ((0.75, "Qwen"), (0.25, "OLMo")):
        axs[0].text(
            -0.33,
            y,
            label,
            transform=axs[0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            weight="bold",
        )
    fig.subplots_adjust(left=0.147, right=0.986, top=0.89, bottom=0.181, wspace=0.29)
    axs[0].plot([], [], "s", color=orig, label="Teacher’s order")
    axs[0].plot([], [], "o", mfc="white", mec=fresh, mew=1.1, label="Independent order")
    fig.legend(loc="lower center", ncol=2, frameon=False, borderaxespad=0.06)
    fig.savefig(
        HERE / "figures/fits.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def assess(data):
    values = []
    events = []
    comparisons = []
    cases = []
    summaries = []
    for m, t, x in panels(data):
        v = endpoint(x)
        effects = np.stack((v["Linked"], v["Independent"]), 1)
        values.append(abs(effects))
        summaries.append(
            np.stack(
                [x[..., 0].min(-1), x[..., 0].mean(-1), x[..., 0].max(-1)],
                -1,
            )
        )
        who = [NAMES[m], NAMES["qwen3" if m == "o37" else "o37"], NAMES[t]]
        for j in range(3):
            cases.append(who + [j + 1] + [points(z) for z in effects[j].T.ravel()])
        for u, arm in enumerate(("AB", "BA")):
            first = x[:, u, 0, :, 0]
            second = x[:, u, -1, :, 0]
            event = [
                first.min(1),
                second.min(1),
                first.mean(1),
                second.mean(1),
                first.max(1),
                second.max(1),
            ]
            events.append(who + [arm] + [points(k.mean()) for k in event])
            comparisons.append([(b > a).sum() for a, b in zip(event[::2], event[1::2])])
    v = np.array(values)
    summary = np.array(summaries).mean((0, 1, 2))
    print(
        "Mean absolute T",
        v.mean((0, 1)),
        "smaller",
        (v[:, :, 1] < v[:, :, 0]).sum((0, 1)),
    )
    print("Low, mean, high", summary, "increases", np.sum(comparisons, 0))
    rows("fits", cases)
    rows("placement", events)
    return summary


def verify(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            verify(x[k], y[k])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            verify(a, b)
    else:
        np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-9)


def factorial(raw):
    data, ref = load("channels.zip", "relay_channels/channels.json")
    for m in ch.MID:
        for t in ch.TASKS:
            np.testing.assert_array_equal(raw[m][t], data[m][t][:, :, [0, 3]])
    ch.toy()
    report = ch.analyze(data)
    verify(report, ref["result"])
    print("met", report["counts"])
    contrasts = []
    magnitude = []
    decomposition = []
    positions = []
    for m in ch.MID:
        who = [NAMES[m], NAMES["qwen3" if m == "o37" else "o37"]]
        for t, p in report["panels"][m].items():
            vals = p["estimates"]
            for metric, label in (("acc", "Accuracy"), ("error", "Error")):
                labs = who + [NAMES[t], label]
                row = (
                    labs
                    + [
                        points(vals[n][metric]["mean"])
                        for n in (*ch.ARMS, "tie", "single")
                    ]
                    + [span(vals["difference"][metric])]
                )
                print(*row)
                contrasts.append(row)
                magnitude.append(
                    labs
                    + [
                        points(vals[n][metric]["mean"])
                        for n in ("abs_linked", "abs_fresh")
                    ]
                    + [span(vals["attenuation"][metric])]
                )
                decomposition.append(
                    labs
                    + [span(vals[n][metric]) for n in ("tie", "single", "interaction")]
                    + list(map(points, vals["difference"][metric]["fits"]))
                )
            for h, name in enumerate(("AB", "BA")):
                positions.append(
                    who
                    + [NAMES[t], name]
                    + [
                        span(vals[n + "_gain"][name], "ci95")
                        for n in ("low", "avg", "high")
                    ]
                )
    rows("contrast", contrasts)
    rows("magnitude", magnitude)
    rows("decomposition", decomposition)
    rows("bounds", positions)
    bank = []
    for m in ch.MID:
        for seed, pair in enumerate(report["history"][m]):
            for h, entry in zip(("AB", "BA"), pair):
                cells = [NAMES[m], seed + 1, h]
                for key in ("first", "second"):
                    z = entry[key]
                    cells.append(str(z["passed"]) + "/" + str(z["asked"]))
                for key in ("tie", "single"):
                    cells.extend(
                        [
                            entry[key][k]
                            for k in ("passed", "used", "first", "fresh_first")
                        ]
                    )
                bank.append(cells)
    rows("bank", bank)


if __name__ == "__main__":
    raw, _ = load("relay.zip", "single_chain/release_3.json")
    fitted(raw)
    assess(raw)
    if "--existing" not in sys.argv:
        factorial(raw)
