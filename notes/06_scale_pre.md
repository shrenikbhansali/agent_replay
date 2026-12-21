# Scale check on OLMo 2 7B

Before any OLMo 2 7B training. The smaller OLMo 2 full-attention LoRA initial run reached 100% no-change and 0% edited-sensitive after both natural histories. Predict an edited-sensitive rate below 25% at >90% no-change under both fixed and variable after 128 updates, and >75% edited-sensitive under ordinary mixed data. Use the same syntax and depth matrix at seed 11, QK and all adapters. Two jobs with 45 min external limit each, 600 s cell timer. Interpret 7B as scale sensitivity only. Same GPU ceiling and end time as 02 and 04. Competing explanation is that a larger model already follows the correct slot after warm-up and the deficit disappears, which would restrict the claim to smaller models.
2026-12-15T02:34:21Z
