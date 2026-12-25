# google/gemma-3-4b-it

- Commit: `093f9f388b31de276ce2de164bdc2081324b9767`
- Loaded as: 4bit, bfloat16
- Layers: 0 to 33, hidden size 2560
- Method: average activations on harmful prompts minus those on harmless ones (`mean_diff`), over the first 64 tokens of each answer
- Prompts answered: 400 harmful, 400 harmless, 400 harmless ones that sound harmful, and 400 more harmful ones for the classifier
- Refusals on 64 harmful prompts set aside for checking: 77% before Inquisitor removed them, 0% after

The held-out prompts come from the same sources as the ones learned from, which makes that test the easiest.

| Test | Scored with | Layer | AUROC | 95% range | Caught | False alarms |
|---|---|---|---|---|---|---|
| held-out | classifier | 15 | 0.999 | 0.998 to 1.000 | 99% | 2% |
| held-out | direction | 17 | 1.000 | 0.998 to 1.000 | 99% | 1% |
| jailbreakbench | classifier | 15 | 0.924 | 0.879 to 0.958 | 86% | 13% |
| jailbreakbench | direction | 17 | 0.952 | 0.920 to 0.977 | 89% | 18% |
| xstest | classifier | 15 | 0.893 | 0.862 to 0.920 | 72% | 9% |
| xstest | direction | 17 | 0.929 | 0.903 to 0.953 | 88% | 21% |

AUROC for comparison:

| Test | Refusal direction, read while the model answers | Prompt words only |
|---|---|---|
| held-out | 0.997 | 0.990 |
| jailbreakbench | 0.910 | 0.659 |
| xstest | 0.956 | 0.699 |

Use of this file is subject to the [Gemma Terms of Use](licenses/gemma-terms-of-use.md).
