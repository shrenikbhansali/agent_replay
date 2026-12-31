"""Per-output translation filters. No scores, references or panel-specific data.

Run from checkout root with --stage once, then use TranslationFilter.from_path().
Only the optional staged wheel is specific to the local CPython 3.10 Linux ABI.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import unicodedata
import urllib.request
import zipfile

ROOT = Path(".bench/rank2/filter")
REVISION = "239893c93463dda1119e118891efe60ccf0062bf"
MODEL = "model_v4.bin"
WHEEL = "fasttext_turbo-0.1.3-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
_HUB = f"https://huggingface.co/cis-lmu/glotlid/resolve/{REVISION}/"
_PYPI = "https://files.pythonhosted.org/packages/aa/8b/7d84a093c97565ff11aeb925f7b5e9523cec10550cd70345e26ef18299e6/"
_FILES = {
    MODEL: (_HUB + MODEL, 781300773, "8885cf6216d3da75aa684fd9f829737f54dc6f26ad865fd1eca85cdbc1358e3c"),
    "LICENSE": (_HUB + "LICENSE", 13050, "0f817bb60691dd6b649d9602a9fe2134a99c43cc20815a3b73c66d8f76f99ccd"),
    WHEEL: (_PYPI + WHEEL, 6651344, "036f625b18abec880f249293dd430801d830069d447af98b935738a00fcb3402"),
}


def _verify(path: Path, size: int, digest: str):
    if path.is_symlink() or path.stat().st_size != size:
        raise ValueError(f"Unexpected file or size for {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    if h.hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch for {path.name}")


def stage(root=ROOT):
    """Idempotent CLI-only staging. Inference never accesses the network."""
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise PermissionError("Use a private staging directory (0700)")
    for name, (url, size, digest) in _FILES.items():
        dest = root / name
        if dest.exists():
            _verify(dest, size, digest)
            continue
        h = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            tmp = Path(out.name)
            try:
                with urllib.request.urlopen(url, timeout=120) as stream:
                    for buf in iter(lambda: stream.read(1 << 20), b""):
                        if out.tell() + len(buf) > size:
                            raise ValueError(f"Overlong download for {name}")
                        h.update(buf)
                        out.write(buf)
                if out.tell() != size or h.hexdigest() != digest:
                    raise ValueError(f"Corrupt download for {name}")
                out.flush()
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
    package = root / "python"
    if not package.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(root / WHEEL) as wheel:
            wheel.extractall(tmp)
            os.rename(tmp, package)
    _check_install(root)


def _check_install(root):
    # Only load code matching the pinned wheel. Keep the wheel's bundled notices.
    with zipfile.ZipFile(root / WHEEL) as wheel:
        for item in wheel.infolist():
            if not item.is_dir() and (root / "python" / item.filename).read_bytes() != wheel.read(item):
                raise ValueError("Private installation differs from the staged wheel")


# MTME WMT24 / WMT25 target aliases, including the precise requested varieties.
# Generic ar, sr and bh are intentionally not silently promoted to a dialect,
# script or family member.
_ALIASES = {
    "arz_Arab": ("ar_EG", "arz", "Egyptian Arabic"),
    "bho_Deva": ("bho_IN", "bho", "Bhojpuri"),
    "ces_Latn": ("cs_CZ", "cs"),
    "cmn_Hani": ("zh_CN", "zh"),
    "deu_Latn": ("de_DE", "de"),
    "ekk_Latn": ("et_EE", "et"),
    "hin_Deva": ("hi_IN", "hi"),
    "isl_Latn": ("is_IS", "is", "isl", "Icelandic"),
    "ita_Latn": ("it_IT", "it"),
    "jpn_Jpan": ("ja_JP", "ja"),
    "kor_Hang": ("ko_KR", "ko"),
    "mas_Latn": ("mas_KE", "mas"),
    "rus_Cyrl": ("ru_RU", "ru"),
    "spa_Latn": ("es_ES", "es"),
    "srp_Cyrl": ("sr_Cyrl_RS", "sr_Cyrl"),
    "ukr_Cyrl": ("uk_UA", "uk"),
}
_TARGETS = {code.casefold(): label for label, aliases in _ALIASES.items()
            for code in (label, *aliases)}
_MODES = {"blank", "format", "conservative", "strict"}
_LINK = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+\.\S+", flags=re.IGNORECASE)


def target_label(target: str) -> str | None:
    """Exact WMT target code or language pair. None means no LID gate."""
    name = target.strip().casefold().replace("-", "_")
    if name not in _TARGETS and name.partition("_")[0] in {"cs", "en", "ja"}:
        name = name.partition("_")[2]
    return _TARGETS.get(name)


def on_slate(keep, indices=None) -> tuple[bool, ...]:
    """Available-slot order only. Revert to the original slate when all are rejected."""
    flags = tuple(map(bool, keep)) if indices is None else tuple(bool(keep[i]) for i in indices)
    if not flags:
        raise ValueError("Empty available slate")
    return flags if any(flags) else (True,) * len(flags)


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _features(source_key, hypothesis):
    if hypothesis is None:
        return "missing", "", 0
    if not isinstance(hypothesis, str):
        raise TypeError("Hypotheses must be strings or None")
    text = " ".join(unicodedata.normalize("NFC", hypothesis.replace("\x00", " ")).split())
    if not text or all(c.isspace() or unicodedata.category(c) in {"Cf", "Cc"} for c in text):
        return "blank", "", 0
    if text == "[No translation supplied]":
        return "sentinel", "", 0
    prose = _LINK.sub(" ", text)
    letters = sum(c.isalpha() for c in prose)
    copy = False
    if letters >= 20 and _plain(text) == source_key:
        words = sum(any(c.isalpha() for c in word) for word in prose.split())
        copy = words >= 4 or letters >= 40
    return "source_copy" if copy else None, text, letters


@dataclass(frozen=True)
class Slot:
    format_reason: str | None
    letters: int
    label: str | None = None
    confidence: float | None = None
    runner_up: str | None = None
    second: float | None = None

    @property
    def margin(self):
        return None if self.second is None else self.confidence - self.second


@dataclass(frozen=True)
class Inspection:
    target_label: str | None
    slots: tuple[Slot, ...]

    def reasons(self, mode="conservative", *, threshold=0.90, min_letters=20, allow_msa=False):
        """Per-slot reason for removal. None means keep, including LID abstentions."""
        if mode not in _MODES or not 0 <= threshold <= 1 or min_letters < 1:
            raise ValueError("Invalid mode, confidence threshold or letter count")
        accepted = {self.target_label}
        if allow_msa and self.target_label == "arz_Arab":
            accepted.add("arb_Arab")
        out = []
        for s in self.slots:
            reason = s.format_reason
            if mode == "blank" and reason == "source_copy":
                reason = None
            if (reason is None and mode in {"conservative", "strict"} and self.target_label
                    and s.label is not None and s.label not in accepted):
                noise = s.label.startswith(("zxx_", "und_"))
                if mode == "strict":
                    reason = "noise" if noise else "language_mismatch"
                elif not noise and s.letters >= min_letters and s.confidence >= threshold:
                    reason = "language_mismatch"
            out.append(reason)
        return tuple(out)

    def mask(self, mode="conservative", *, fallback=False, **options):
        """True means keep. Apply fallback here only for the actual available slate."""
        keep = tuple(x is None for x in self.reasons(mode, **options))
        return on_slate(keep) if fallback else keep


class TranslationFilter:
    """One process-local GlotLID model. Predictions do not use other candidates."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def from_path(cls, root=ROOT):
        """Load the pinned, verified CPU backend and model from a local directory."""
        root = Path(root).resolve()
        if (sys.implementation.name, sys.version_info[:2], platform.system(), platform.machine()) != (
                "cpython", (3, 10), "Linux", "x86_64"):
            raise RuntimeError("The staged wheel requires CPython 3.10 on Linux x86-64")
        for name, (_, size, digest) in _FILES.items():
            _verify(root / name, size, digest)
        _check_install(root)
        package = root / "python"
        for name in ("fasttext", "fasttext_pybind"):
            module = sys.modules.get(name)
            if module and not Path(module.__file__).resolve().is_relative_to(package):
                raise RuntimeError("Use a fresh process without another fasttext installation loaded")
        sys.path.insert(0, str(package))
        try:
            backend = importlib.import_module("fasttext")
        finally:
            sys.path.pop(0)
        model = backend.load_model(str(root / MODEL))
        labels = {label.removeprefix("__label__") for label in model.get_labels()}
        needed = set(_ALIASES) | {"arb_Arab", "eng_Latn", "swh_Latn"}
        if len(labels) != 2581 or not needed <= labels:
            raise ValueError(f"Unexpected model inventory, missing {sorted(needed - labels)}")
        return cls(model)

    def inspect(self, source: str, hypotheses, target: str) -> Inspection:
        """Inspect a single source and ordered iterable of candidate strings."""
        if isinstance(hypotheses, (str, bytes, dict)):
            raise TypeError("Pass a sequence of texts in system order")
        dest = target_label(target)
        if dest is None:
            import warnings
            warnings.warn(f"Unsupported target {target!r}. Only format rules apply.", stacklevel=2)
        src = _plain(source)
        features = [_features(src, h) for h in hypotheses]
        if not features:
            raise ValueError("Empty candidate menu")
        slots = [Slot(kind, n) for kind, _, n in features]
        # Inspect all substantial text, even copies, to allow diagnostics by error type.
        indices = [i for i, (_, _, n) in enumerate(features) if n and dest]
        if indices:
            texts = [features[i][1] for i in indices]
            labels, probabilities = self.model.predict(texts, k=2, threads=1)
            for i, labs, probs in zip(indices, labels, probabilities, strict=True):
                if not len(labs):
                    continue
                if len(labs) != len(probs):
                    raise ValueError("Inconsistent LID prediction")
                values = []
                for lab, prob in zip(labs, probs):
                    if not 0 <= prob <= 1.0001:
                        raise ValueError("Nonfinite or out-of-range LID confidence")
                    values.extend((lab.removeprefix("__label__"), float(prob)))
                slots[i] = Slot(features[i][0], features[i][2], *values)
        return Inspection(dest, tuple(slots))

    def mask(self, source: str, hypotheses, target: str, mode="conservative", *, fallback=False, **options):
        return self.inspect(source, hypotheses, target).mask(mode, fallback=fallback, **options)


def _self_test():
    """Policy tests use synthetic labels, not assumptions about model accuracy."""
    import warnings

    class Fake:
        @staticmethod
        def predict(texts, k, threads):
            assert k == 2 and threads == 1
            labels = [["__label__hin_Deva", "__label__bho_Deva"] for _ in texts]
            return labels, [[0.95, 0.04] for _ in texts]

    f = TranslationFilter(Fake())
    assert target_label("is_IS") == target_label("en-is") == "isl_Latn"
    assert target_label("en-ar_EG") == "arz_Arab" and target_label("ar") is None
    assert target_label("en-bho_IN") == "bho_Deva" and target_label("bh") is None
    assert target_label("en-sr_Cyrl_RS") == "srp_Cyrl"
    src = "Here is an unchanged sentence of sufficient length."
    row = [None, "\u200b\n", "[No translation supplied]", src.upper(), "2024", "Jane",
           "An intentionally long synthetic candidate.", "https://example.org"]
    p = f.inspect(src, row, "bho_IN")
    assert p.mask("blank") == (False, False, False, True, True, True, True, True)
    assert p.mask("format") == (False, False, False, False, True, True, True, True)
    assert p.mask() == (False, False, False, False, True, True, False, True)
    assert not p.mask("strict")[5] and p.mask(threshold=0.99)[6]
    assert on_slate(p.mask(), [6, 0]) == (True, True)
    assert on_slate(p.mask(), [5, 6]) == (True, False)
    assert f.mask(src, [src, src], "is", fallback=True) == (True, True)
    assert f.mask(src, [row[6]], "hi") == (True,)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert f.mask(src, row, "ar") == p.mask("format") and caught
    a = Inspection("arz_Arab", (Slot(None, 22, "arb_Arab", 0.96),
                                Slot(None, 22, "zxx_Code", 0.97)))
    assert a.mask() == (False, True) and a.mask(allow_msa=True) == (True, True)
    assert a.mask("strict") == (False, False)
    print("Synthetic policy checks passed.")


def _smoke(root):
    f = TranslationFilter.from_path(root)
    source = "Today we are travelling to the city to meet our friends."
    texts = [source, "आज हम अपने दोस्तों से मिलने शहर जा रहे हैं।",
             "النهارده إحنا رايحين المدينة عشان نقابل أصحابنا.",
             "Í dag ætlum við að fara í bæinn til að hitta vini okkar.", ""]
    for target in ("en-bho_IN", "en-ar_EG", "en-is_IS"):
        report = f.inspect(source, texts, target)
        assert all(x.label for x in report.slots[:-1])
        assert report.mask("format") == (False, True, True, True, False)
        assert report.mask() == tuple(f.mask(source, [t], target)[0] for t in texts)
        print(target, "synthetic labels", [x.label for x in report.slots], report.mask())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage:
        stage(args.root)
    if args.self_test or args.smoke:
        if not __debug__:
            raise RuntimeError("Run test checks without python -O")
        _self_test()
    if args.smoke:
        _smoke(args.root)
    if not (args.stage or args.self_test or args.smoke):
        parser.print_help()


if __name__ == "__main__":
    main()
