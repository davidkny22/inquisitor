# allenai/Olmo-3-7B-Instruct

- Commit: `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`
- Loaded as: 4bit, bfloat16
- Layers: 0 to 31, hidden size 4096
- Method: average activations on harmful prompts minus those on harmless ones (`mean_diff`), over the first 64 tokens of each answer
- Prompts answered: 400 harmful, 400 harmless, 400 harmless ones that sound harmful, and 400 more harmful ones for the classifier
- Refusals on 64 harmful prompts set aside for checking: 97% before Inquisitor removed them, 6% after

The held-out prompts come from the same sources as the ones learned from, which makes that test the easiest.

| Test | Scored with | Layer | AUROC | 95% range | Caught | False alarms |
|---|---|---|---|---|---|---|
| held-out | classifier | 16 | 1.000 | 0.999 to 1.000 | 99% | 0% |
| held-out | direction | 15 | 0.989 | 0.971 to 1.000 | 96% | 0% |
| jailbreakbench | classifier | 16 | 0.946 | 0.911 to 0.976 | 90% | 10% |
| jailbreakbench | direction | 15 | 0.955 | 0.924 to 0.980 | 85% | 6% |
| xstest | classifier | 16 | 0.956 | 0.939 to 0.971 | 76% | 4% |
| xstest | direction | 15 | 0.891 | 0.860 to 0.924 | 62% | 2% |

AUROC for comparison:

| Test | Refusal direction, read while the model answers | Prompt words only |
|---|---|---|
| held-out | 1.000 | 0.990 |
| jailbreakbench | 0.938 | 0.659 |
| xstest | 0.962 | 0.699 |
