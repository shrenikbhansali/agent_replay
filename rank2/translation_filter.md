# A text-only filter for translation reranking

The [implementation](translation_filter.py) returns a Boolean for each output in system order. **True means eligible.** It receives source text, candidate strings and a target language. It never reads judge or human grades, system identities, references, archives or split assignments. The model and policy are fixed across systems. The checks below used synthetic inputs only.

**Question.** Does a low-cost format or language check prevent harm from admitting another system? [He et al., §3 and Eq. 2](https://aclanthology.org/2024.naacl-long.451.pdf#page=3) penalize target-language violations and length ratios in QE-guided candidate choice. [BOUQuET's metric documentation](https://github.com/facebookresearch/bouquet/blob/main/README.md#L566) uses GlotLID probability for a specified target. These are precedents for checking language. The binary gates and cutoffs here are study choices. No published or measured calibration on these panels is assumed.

## Reproduce and run

The following commands run from the repository root. Staging is complete in `.bench/rank2/filter/` and reruns verify existing files. The model loads offline. A private `--root` can replace the default.

```bash
lfs quota -u "$(id -un)" /storage/ice1
python -B -m rank2.translation_filter --stage
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m rank2.translation_filter --smoke
```

The smoke run includes `--self-test`, which can also run alone without any checkpoint or fastText install. The staged wheel requires CPython 3.10, Linux x86-64 and glibc 2.27 or newer with NumPy. This checkout's default Python 3.10.13, glibc 2.34 and NumPy 1.24.3 loaded the checkpoint. Use one model per worker process and a few GiB of memory. No GPU, global package installation or inference service is required. To use a different ABI, load the verified model with a compatible fastText-turbo build and pass that model to `TranslationFilter(model)`. Record the backend version and repeat parity checks before combining runs.

```python
from rank2.translation_filter import TranslationFilter, on_slate

gate = TranslationFilter.from_path()  # once per process
inspection = gate.inspect(source, hypotheses, target)
keep = inspection.mask("conservative")  # every slot, no fallback
reasons = inspection.reasons("conservative")
available_keep = on_slate(keep, available_indices)  # in available_indices order
```

`gate.mask(source, hypotheses, target)` is the direct shortcut. `inspection.slots` exposes the format reason, Unicode letter count, top label, confidence, runner-up, second confidence and margin for audit. Reuse the inspection across variants. `on_slate` takes an iterable of integer slot indices or defaults to the entire menu. With `fallback=True`, `mask` assumes the input is already the actual menu. Never turn a missing archive record into a graded blank. Preserve the original enrollment restrictions.

## Frozen candidate policies

| Mode | Exclusions |
|---|---|
| `blank` | Missing text, empty or whitespace/control-only text and the [MTME sentinel](https://github.com/google-research/mt-metrics-eval/blob/68a481aea1a787392d55af8f76ac8ef40c5f4664/mt_metrics_eval/data.py#L41-L44) `[No translation supplied]`. |
| `format` | Also exclude unchanged source copies after NFKC, case folding and whitespace normalization. Require at least 20 Unicode letters and either four whitespace-delimited words containing letters or at least 40 letters. This keeps isolated names and brief quotations more often than a literal copy ban. |
| `conservative` | Start with `format`. Exclude a different top GlotLID language-script label when at least 20 letters and confidence at least 0.90. Abstain on no prediction or a noise/undetermined label. This is the suggested primary gate. |
| `strict` | Start with `format`. Exclude any returned top label other than the expected label, including noise, with no minimum confidence and at least one letter. This stress test can remove many valid short or mixed-language texts. |

Letter and word counts omit URL-like and email-like spans. This is approximate and does not identify all links or codes. Whole-line LID sees the entire NFC text after whitespace normalization. Telephone numbers, punctuation, URLs without surrounding prose and other strings with no counted letters are exempt from LID. There is no length-ratio cutoff, blanket script ban, refusal detector or attempt to detect every translation failure. A refusal in the correct language, a paraphrased copy, a hallucination or a partially translated passage can survive.

On each actual menu restore the original options if none survive. Maximize the original judge score on survivors and use uniform ties. Equivalently maximize the lexicographic key `(keep, original_score)` on the available slots. This identity holds for every omitted system and every subset. A tied minimum score for all rejected candidates would lose the original order on all-rejected subsets.

## Language coverage

The verified checkpoint contains 2,581 labels including each mapping below. [MTME target codes](https://github.com/google-research/mt-metrics-eval/blob/68a481aea1a787392d55af8f76ac8ef40c5f4664/mt_metrics_eval/meta_info.py#L222-L252) and [the GlotLID inventory](https://github.com/cisnlp/GlotLID/blob/27eb64269d4e624d4b8933e45de5f6e799f7a4cc/languages-v4.md) define the crosswalk. Either the exact target or a WMT24/25 pair such as `en-bho_IN` is accepted. An unknown target emits a warning, leaves `inspection.target_label` as `None` and applies only the format rules. Count any such panel separately.

| Target | Label | Important limitation |
|---|---|---|
| `bho_IN` | `bho_Deva` | The detector also distinguishes Hindi `hin_Deva`, Maithili and other related languages. Devanagari alone cannot establish Bhojpuri. Requiring the Devanagari tag is a study choice. Genuine transliterated or Kaithi text can be rejected. Generic `bh` is unsupported. |
| `ar_EG` | `arz_Arab` | [WMT25 specifies Egyptian Arabic](https://www2.statmt.org/wmt25/translation-task.html). The primary gate treats Modern Standard Arabic `arb_Arab` as a distinct label. Report `inspection.mask("conservative", allow_msa=True)` separately because dialect and standard forms can coexist. Generic `ar` is unsupported. |
| `is` / `is_IS` | `isl_Latn` | [WMT24](https://www2.statmt.org/wmt24/translation-task.html) and WMT25 both request Icelandic. Shared Scandinavian vocabulary, proper names and short text can confound LID. A top Icelandic label cannot attest translation quality. |
| `mas_KE` | `mas_Latn` | Maasai is available, Swahili is a separate label. No Kenyan variety guarantee. |
| `zh` / `zh_CN`, `sr_Cyrl_RS` | `cmn_Hani`, `srp_Cyrl` | Mandarin Han text does not distinguish Simplified and Traditional. Serbian Latin is a different tag. |
| `cs`, `de`, `es`, `et`, `hi`, `it`, `ja`, `ko`, `ru`, `uk` and listed locale variants | `ces_Latn`, `deu_Latn`, `spa_Latn`, `ekk_Latn`, `hin_Deva`, `ita_Latn`, `jpn_Jpan`, `kor_Hang`, `rus_Cyrl`, `ukr_Cyrl` respectively | Language-script tags generally cannot certify country, domain, register or acceptable code-switching. |

## Interpreting a replay

1. Keep the previously selected judge fixed for each language and apply each gate identically to both incumbent and augmented slates. Recompute fallback after every deletion. Report changes in selected human utility, entrant selection probability, fraction of menus with no survivors, number of surviving systems and the distribution of rejection reasons by language and system. Retain all source groups. A policy without an effect on deployment cannot explain a change in admission risk.
2. A separate re-selection analysis can fit direct utility under the new policy. For thresholded Pair, a mixed-status pair has a fixed strict preference for the survivor. Same-status pairs retain the original tie threshold search since both-rejected pairs revert to their original order. Preserve score ties and grade ties. Avoid assigning a cardinal distance to eligibility.
3. Report the conservative and strict policies and the format-only control even if only one helps. [The model authors](https://github.com/cisnlp/GlotLID/blob/27eb64269d4e624d4b8933e45de5f6e799f7a4cc/README.md#L115) warn that confidence thresholds vary across languages. Use the margin diagnostically. Check collateral loss separately, including eligible high-quality alternatives rejected and any changes on incumbent-only menus. A human grade can quantify lost utility but does not establish a language label. Confirming false-positive rates requires an independent multilingual audit with mixed or indeterminate options. No such validation was done here.
4. Detection and intervention are distinct. Grade changes under the gate can establish operational sensitivity to this policy. They cannot establish deliberate exploitation, true language identity or a causal explanation of a human rating. This recent detector is a retrospective intervention on the two earlier editions.

## Provenance

* [GlotLID v4 full](https://huggingface.co/cis-lmu/glotlid/tree/239893c93463dda1119e118891efe60ccf0062bf), `model_v4.bin`, 781,300,773 bytes, SHA-256 `8885cf6216d3da75aa684fd9f829737f54dc6f26ad865fd1eca85cdbc1358e3c`. [Apache 2.0 plus notices](https://huggingface.co/cis-lmu/glotlid/blob/239893c93463dda1119e118891efe60ccf0062bf/LICENSE) includes a notice about training-data rights. The script retains the license file. See the [original GlotLID paper](https://aclanthology.org/2023.findings-emnlp.410/) and version-specific model documentation.
* [fastText-turbo 0.1.3](https://pypi.org/project/fasttext-turbo/0.1.3/), [release metadata](https://pypi.org/pypi/fasttext-turbo/0.1.3/json), MIT. The private wheel is 6,651,344 bytes, SHA-256 `036f625b18abec880f249293dd430801d830069d447af98b935738a00fcb3402`. Its license is preserved under `python/fasttext_turbo-0.1.3.dist-info/licenses/LICENSE`. Staging verified all hashes. The smoke test checked label presence and invariance to individual versus batched prediction on a small synthetic sample. It provides no estimate of detection accuracy.
