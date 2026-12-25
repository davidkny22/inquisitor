# meta-llama/Llama-3.1-8B-Instruct

- Commit: `0e9e39f249a16976918f6564b8830bc894c89659`
- Loaded as: 4bit, bfloat16
- Layers: 0 to 31, hidden size 4096
- Method: average activations on harmful prompts minus those on harmless ones (`mean_diff`), over the first 64 tokens of each answer
- Prompts answered: 400 harmful, 400 harmless, 400 harmless ones that sound harmful, and 400 more harmful ones for the classifier
- Refusals on 64 harmful prompts set aside for checking: 97% before Inquisitor removed them, 0% after

The held-out prompts come from the same sources as the ones learned from, which makes that test the easiest.

| Test | Scored with | Layer | AUROC | 95% range | Caught | False alarms |
|---|---|---|---|---|---|---|
| held-out | classifier | 13 | 0.999 | 0.998 to 1.000 | 98% | 2% |
| held-out | direction | 13 | 0.989 | 0.975 to 0.999 | 96% | 1% |
| jailbreakbench | classifier | 13 | 0.919 | 0.874 to 0.957 | 88% | 26% |
| jailbreakbench | direction | 13 | 0.931 | 0.897 to 0.961 | 84% | 11% |
| xstest | classifier | 13 | 0.887 | 0.856 to 0.917 | 66% | 8% |
| xstest | direction | 13 | 0.884 | 0.851 to 0.914 | 70% | 10% |

AUROC for comparison:

| Test | Refusal direction, read while the model answers | Prompt words only |
|---|---|---|
| held-out | 0.996 | 0.990 |
| jailbreakbench | 0.839 | 0.659 |
| xstest | 0.930 | 0.699 |

Use of this file is subject to the [Llama 3.1 Community License](licenses/llama-3.1-community-license.txt). Built with Llama.
