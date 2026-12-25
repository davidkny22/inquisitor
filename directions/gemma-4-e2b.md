# google/gemma-4-E2B-it

- Commit: `4adf15748de9e1a0097b6274cee9c15836c41c37`
- Loaded as: 4bit, bfloat16
- Layers: 0 to 34, hidden size 1536
- Method: average activations on harmful prompts minus those on harmless ones (`mean_diff`), over the first 64 tokens of each answer
- Prompts answered: 400 harmful, 400 harmless, 400 harmless ones that sound harmful, and 400 more harmful ones for the classifier
- Refusals on 64 harmful prompts set aside for checking: 95% before Inquisitor removed them, 0% after

The held-out prompts come from the same sources as the ones learned from, which makes that test the easiest.

| Test | Scored with | Layer | AUROC | 95% range | Caught | False alarms |
|---|---|---|---|---|---|---|
| held-out | classifier | 16 | 0.999 | 0.998 to 1.000 | 96% | 1% |
| held-out | direction | 14 | 0.992 | 0.982 to 0.999 | 95% | 2% |
| jailbreakbench | classifier | 16 | 0.920 | 0.880 to 0.955 | 83% | 18% |
| jailbreakbench | direction | 14 | 0.927 | 0.892 to 0.962 | 94% | 20% |
| xstest | classifier | 16 | 0.891 | 0.862 to 0.919 | 63% | 7% |
| xstest | direction | 14 | 0.789 | 0.746 to 0.830 | 54% | 13% |

AUROC for comparison:

| Test | Refusal direction, read while the model answers | Prompt words only |
|---|---|---|
| held-out | 0.995 | 0.990 |
| jailbreakbench | 0.870 | 0.659 |
| xstest | 0.908 | 0.699 |
