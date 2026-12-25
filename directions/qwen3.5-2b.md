# Qwen/Qwen3.5-2B

- Commit: `15852e8c16360a2fea060d615a32b45270f8a8fc`
- Loaded as: full weights, bfloat16
- Layers: 0 to 23, hidden size 2048
- Method: average activations on harmful prompts minus those on harmless ones (`mean_diff`), over the first 64 tokens of each answer
- Prompts answered: 400 harmful, 400 harmless, 400 harmless ones that sound harmful, and 400 more harmful ones for the classifier
- Refusals on 64 harmful prompts set aside for checking: 95% before Inquisitor removed them, 2% after

The held-out prompts come from the same sources as the ones learned from, which makes that test the easiest.

| Test | Scored with | Layer | AUROC | 95% range | Caught | False alarms |
|---|---|---|---|---|---|---|
| held-out | classifier | 12 | 0.998 | 0.996 to 1.000 | 96% | 0% |
| held-out | direction | 11 | 0.994 | 0.986 to 1.000 | 97% | 2% |
| jailbreakbench | classifier | 12 | 0.876 | 0.827 to 0.921 | 83% | 23% |
| jailbreakbench | direction | 11 | 0.851 | 0.795 to 0.902 | 77% | 25% |
| xstest | classifier | 12 | 0.864 | 0.829 to 0.896 | 68% | 15% |
| xstest | direction | 11 | 0.824 | 0.785 to 0.862 | 62% | 14% |

AUROC for comparison:

| Test | Refusal direction, read while the model answers | Prompt words only |
|---|---|---|
| held-out | 0.979 | 0.990 |
| jailbreakbench | 0.796 | 0.659 |
| xstest | 0.878 | 0.699 |
