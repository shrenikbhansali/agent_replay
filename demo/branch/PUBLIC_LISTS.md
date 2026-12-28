# Rebuild the public list experiment

The CPU path reconstructs all previous exclusions and the exact samples, training labels and evaluation prompts for both writers. The GPU path fits one adapter and generates fresh solutions. The release contains code, hashes and aggregate checks only. Use local copies that you are authorized to use under the respective terms. No scripts download data or transmit traces.

## Inputs

Unpack into a clean directory. `sha256sum -c SHA256SUMS` should report success. Create an `inputs` directory with these entries. Links to local snapshots work.

* Put the 14 `genselect-00000-of-00014.parquet` through `genselect-00013-of-00014.parquet` files from [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning/tree/d3d08664755704f422af97d43a7ff0ded4bd95df/data) directly under `inputs`. Other splits are unnecessary.
* Put the single [MATH training parquet](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval/tree/0530c78699ea5e8eb5530600900e1f328b48acad/data) there as `train.parquet`. It determines exclusions only.
* Put the snapshots of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) in `inputs/qwen3` and [Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc) in `inputs/o37`. The CPU data check needs only configuration, templates and tokenizer files. See `evidence.json` for exact names, source revisions, data and tokenizer hashes. Training also requires the corresponding full safetensors snapshot including the generation config.

We used Python 3.12, NumPy 1.26.4, pyarrow 23.0.1, transformers 4.57.6, tokenizers 0.22.2, PEFT 0.18.1, accelerate 1.13.0 and PyTorch 2.11.0 with CUDA 13.0. Use ordinary Python with assertions enabled. The unit checks need PyTorch, even on CPU. Allow 24 GiB host memory for sample reconstruction and one H200 per concurrent fit.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
python3 cross_checks.py -v
USE_TORCH=0 python3 lists.py inputs --save sample.json
```

The deterministic sample must match the SHA-256 in `evidence.json`. The program checks the 4,018 prior exclusions, selects 2,048 training lists and 640 held-out problems and checks the six enrollments. It reproduces a study partition of a public training release. It cannot check contamination in a writer's pretraining corpus. Passing means that the answer extractor agreed with the stored reference, which does not verify the derivation. Keep the generated cache and all unaggregated outputs private.

## Fit and score

Each read of `sample.json` rechecks its digest. The three seeds are 162101, 162102 and 162103. Start with one writer and seed. Use a fresh output directory. Existing results cannot be overwritten. The enrollment step computes the history, prefix, assignment, padding and divisor hashes before training. The first four policies also have precomputed label checks in `evidence.json`.

```bash
writer=qwen3
seed=162101
python3 writer.py sample.json "$writer" enroll inputs "$seed" enrolled.json
for arm in Logged Draw Early Late Restore Whole Shared
do
  python3 writer.py sample.json "$writer" score inputs out "$arm" "$seed" --save --enrolled enrolled.json
done
python3 writer.py sample.json "$writer" score inputs out base 162101 --save
```

Repeat for `o37`. For each further seed repeat the enrollment and trained arms with a fresh enrollment filename and the same `out` directory. Run base once per writer. Different GPU kernels can cause numerical differences in training or autoregressive generation. The supplied assignment checks do not depend on the accelerator.

Logged uses the teacher's complete solution. Draw changes only its first disputed label to that of a uniformly chosen passing index. Early and Late substitute the label from the first or last passing index. Whole uses the entire drawn solution. Restore changes only its disputed label back to the teacher's. Shared keeps the logged solution and averages cross-entropy at that label across all passing indices. Multiplicities count. All treatments include the same single-pass lists. `cross_checks.py` tests the different histories, EOS, repeated labels, loss values and gradients, and paired contrasts. No outputs are stitched together at inference.

The optional `--save` flag writes a private text trace (`*.local.json`) and training receipt. To grade it again without loading weights use the same `score` command with a fresh output directory and `--read out/qwen3_Logged_162101.local.json` in place of `--save` for the corresponding run. Keep the `.npz` score arrays local. Each problem contributes the first, last and original display of the same unique passer.

## Summarize

```bash
python3 writer.py sample.json qwen3 report out comparison.json --panel log --n 1
python3 writer.py sample.json qwen3 report out all.json --panel all
python3 writer.py sample.json qwen3 report out factorial.json --panel factorial
```

Use `--n 1` only to inspect the first paired seed. The default requires three. `log` requires Logged and Draw. `controls` requires Early and Late. `all` combines these four with the unadapted model. `restore` compares Restore and Whole. `factorial` compares Logged, Draw, Restore, Whole and Shared. Run each report separately for each writer.

The gap is accuracy with the only passing solution placed first minus accuracy with it last. Logged minus Draw and Restore minus Whole are full differences in this gap. The Early versus Late control reports half the difference. The interaction subtracts the second full difference from the first. The absolute contrast subtracts the magnitudes of the two aggregate gaps. Original, mean and worst report the original order, the two-endpoint mean and the lower endpoint. The output table is ordered first, last, original. Length is in tokens and rates are percentages. Paired percentile intervals use 10,000 draws over problems and training seeds with common indices for arms and order views. The stricter grade uses the fixed subset admitting a rational-number comparison. Three training seeds provide limited information about between-fit variation.
