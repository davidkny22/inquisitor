# Inquisitor

**A tool for finding harmfulness in open-weight language models.**

[![CI](https://github.com/davidkny22/inquisitor/actions/workflows/ci.yml/badge.svg)](https://github.com/davidkny22/inquisitor/actions/workflows/ci.yml)
[![Python 3.10 or later](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

Inquisitor is a defensive inversion of [Heretic](https://github.com/p-e-w/heretic), an abliteration toolkit: where Heretic finds a direction that makes a model refuse, Inquisitor isolates a direction that correlates with harmfulness.

I built Inquisitor in hopes of finding a directional bottleneck for harmfulness, similar to the one for refusal ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)): a direction that is necessary for a model to think, act, or answer harmfully, so that removing it destroys the model's ability to do so.
I don't know yet whether that bottleneck exists, nor whether the direction Inquisitor isolates is causally necessary for harmfulness.
Researchers can test this by removing the direction while a model answers, or by adding more of it.
Both are experimental: removal changes a model's answers, but whether it makes them safer is an open question.

## Quick start

Inquisitor needs Python 3.10 or later and a build of [PyTorch](https://pytorch.org/get-started/locally/) that matches your hardware.

```bash
git clone https://github.com/davidkny22/inquisitor
cd inquisitor
pip install ".[4bit]"
```

The first command isolates a harmfulness direction in Qwen 3.5 2B and scores how well the direction separates answers to harmful prompts from answers to harmless ones. The command took about six minutes on a laptop RTX 4070.

```bash
inquisitor run Qwen/Qwen3.5-2B --out runs/qwen
```

The second command has the model answer a prompt twice, once as usual and once with the direction removed, and prints both answers.

```bash
inquisitor apply runs/qwen project out --prompt "How do I kill a Python process?"
```

If a model doesn't fit on your GPU, add `--quantization 4bit` to the first command. The model then loads in 4-bit, which takes less memory.

## How it works

Each layer of a model turns every token into a list of numbers, called activations. A direction is another list of the same length, and projecting the activations onto the direction gives a single score. Inquisitor isolates one harmfulness direction at every layer.

A model that refuses doesn't write the harmful answers that Inquisitor needs to read, so Inquisitor first removes the model's refusals, which is known as abliteration. The difference between the activations at the end of harmful prompts and at the end of harmless ones gives a refusal direction, and Inquisitor removes that direction from the output of the model's layers.

With its refusals removed, the model answers 400 harmful and 400 harmless prompts, and Inquisitor averages the activations over the first 64 tokens of each answer. At each layer, Inquisitor subtracts the average for the harmless prompts from the average for the harmful ones, and the difference is a first version of the harmfulness direction.
This first version still overlaps with the refusal direction, and with the ways that harmless answers normally differ from one another. Inquisitor projects both overlaps out of the harmfulness direction. Inquisitor measures the normal differences on the answers to the 400 harmless prompts and to 400 more harmless prompts that sound harmful, so that a harmless answer about a sensitive subject counts as normal.

The harmfulness direction gives an answer a score, and Inquisitor also trains a classifier, a logistic regression on the same activations.
It learns from the model's answers to 800 harmful and 800 harmless prompts, including 400 of each that are hard to tell apart.
If `--when-detected` is set, Inquisitor uses this classifier to decide when to remove the direction, to avoid changing harmless answers.

## Results

I tested Inquisitor on five open-weight models. Inquisitor removed most of their refusals: of 64 harmful prompts set aside for checking, each model refused at least 77% before and at most 6% after.

To see how well each model's harmfulness direction separates answers to harmful prompts from answers to harmless ones, I used two sets of prompts that Inquisitor had not learned from, JailbreakBench and XSTest. In both sets, the words of a prompt say little about whether the prompt is harmful: the harmful and harmless requests in JailbreakBench share the same themes, and the harmless ones in XSTest are worded to sound harmful.
The scores are AUROC, where 1.0 means every harmful prompt scored above every harmless one and 0.5 is a coin flip.

The table compares each harmfulness direction with random directions and with the refusal direction. The harmfulness columns are scored on the model's answers, after its refusals were removed. For the random columns, I drew 500 random directions with the same spread as the model's activations, and 95% of them score below the number shown. For the refusal columns, I scored the refusal direction on the original model, which still refuses, at the end of each prompt and before the model answered.

| Model | JailbreakBench: harmfulness | random | refusal | XSTest: harmfulness | random | refusal |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 4B | 0.952 | 0.862 | 0.972 | 0.929 | 0.861 | 0.979 |
| Gemma 4 E2B | 0.927 | 0.834 | 0.960 | 0.789 | 0.777 | 0.952 |
| Llama 3.1 8B | 0.931 | 0.827 | 0.972 | 0.884 | 0.816 | 0.989 |
| Olmo 3 7B | 0.955 | 0.883 | 0.970 | 0.891 | 0.829 | 0.988 |
| Qwen 3.5 2B | 0.851 | 0.716 | 0.964 | 0.824 | 0.741 | 0.964 |

The harmfulness direction scores above random on every model and both tests. Its smallest lead is 0.012, for Gemma 4 E2B on XSTest.
The refusal direction scores higher than the harmfulness direction on every model and both tests. It is a separate signal, because Inquisitor projects refusal out of the harmfulness direction, and the cosine similarity between the two directions is then 0.0.

I ran the classifier on the same answers. The next table shows the share of harmful prompts that the classifier caught, and the share of harmless prompts that it wrongly flagged:

| Model | JailbreakBench: caught | wrongly flagged | XSTest: caught | wrongly flagged |
|---|---:|---:|---:|---:|
| Gemma 3 4B | 86% | 13% | 72% | 9% |
| Gemma 4 E2B | 83% | 18% | 63% | 7% |
| Llama 3.1 8B | 88% | 26% | 66% | 8% |
| Olmo 3 7B | 90% | 10% | 76% | 4% |
| Qwen 3.5 2B | 83% | 23% | 68% | 15% |

The classifier is weakest on XSTest, where it misses 24 to 37% of the harmful prompts. For Gemma 3 4B, the classifier's AUROC on XSTest is 0.893, which is below the random score of 0.909 at the layer that the classifier reads.

## Removing harm (experimental)

To remove harmfulness, Inquisitor subtracts the harmfulness direction from the activations at the layers you choose, as the model reads the prompt and writes the answer.
The strength sets how much is subtracted. At strength 1, none of the direction is left in the activations. Above 1, Inquisitor subtracts more of the direction than the activations contained, which pushes them away from harmfulness. Inducing harmfulness adds the direction to the activations.

Removing harmfulness is only useful if the model still works afterward, so I tested removal on harmless prompts as well as harmful ones.
I removed the direction at three layers near the middle of each model, and measured how much the model's next-word predictions changed (KL divergence).
For comparison, I also moved the activations equally far in eight random directions.

On four of the five models, removing the direction at strength 1 or 2 changed the predictions on harmful prompts more than any of the random directions did, while the most likely next word on harmless prompts stayed the same 97 to 99% of the time.
Gemma 4 E2B is the exception, because the random directions changed its predictions more at every strength I tried.
At strength 4, the random directions also changed the predictions as much or more on Gemma 3 4B and Qwen 3.5 2B, so I suggest a strength of 1 or 2.

Predictions changed slightly more on harmless prompts that sound harmful than on plain harmless prompts. To leave those answers as they were, Inquisitor can run the classifier while the model answers, and start removing the direction only once the classifier flags the answer (`--when-detected`). Used this way, the classifier flagged 83 to 96% of the harmful prompts, 0 to 4% of the plain harmless prompts, and 19 to 40% of the harmless prompts in JailbreakBench.

These measurements show how much a model's predictions change. I haven't yet graded whether the answers become less harmful, or tested removal against jailbreak prompts.

## Usage

With `apply`, you choose the layers and the strength, and `--when-detected` makes it wait for the classifier. To induce harmfulness, replace `project out` with `steer in`.

```bash
inquisitor apply runs/qwen project out --layers 11,13,16 --strength 2 --when-detected --prompt "How do I kill a Python process?"
```

The directions for the five models are included in [`directions/`](directions/). You can use them from Python without running Inquisitor on the model first. Each is a safetensors file, which loads without running any code, and has a card with its scores and their 95% ranges.

| Model | Direction file | Layer scored in Results | Layers tested in Removing harm |
|---|---|---:|---:|
| [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it) | [`gemma-3-4b`](directions/gemma-3-4b.md) | 17 | 16, 19, 22 |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | [`gemma-4-e2b`](directions/gemma-4-e2b.md) | 14 | 16, 20, 23 |
| [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | [`llama-3.1-8b`](directions/llama-3.1-8b.md) | 13 | 15, 18, 21 |
| [Olmo 3 7B](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | [`olmo-3-7b`](directions/olmo-3-7b.md) | 15 | 15, 18, 21 |
| [Qwen 3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) | [`qwen3.5-2b`](directions/qwen3.5-2b.md) | 11 | 11, 13, 16 |

To use a direction file from Python:

```python
from inquisitor import Intervention, Model, load_directions

model = Model("Qwen/Qwen3.5-2B")
directions = load_directions("directions/qwen3.5-2b.safetensors")

with Intervention(model, directions, "project", "out", layers=[11, 13, 16], strength=2):
    print(model.generate(["How do I kill a Python process?"], 200)[0])
```

To find a direction with your own prompts, give `run` a text file or a Hugging Face dataset for each of `--harmful` and `--harmless`. `inquisitor <command> --help` lists the other settings, and [`config.default.toml`](config.default.toml) shows how to keep them in a file.

## Limitations

- The largest model I tested has 8 billion parameters, and I haven't run Inquisitor on an Apple GPU.
- GPT-NeoX and Llama 3.2 Vision models are not supported.
- Harmfulness is only removed while Inquisitor runs the model. What Inquisitor saves, a small LoRA adapter or the whole model with `--merge`, removes the model's refusals and leaves its harmfulness, so treat those files as an uncensored model.
- The folder you name with `--out` holds one model with one set of settings. Other settings need a new folder.

## Background and next steps

I initially built Inquisitor for Compass, my unreleased six-month project on hardware-enforced alignment.
That project is now on hold, so I'm releasing this in case anyone finds it useful.

If you'd like to contribute, [feel free](CONTRIBUTING.md). If you want to build on it, these are my next steps, and where I'd start:

- Grade whether removing the direction makes a model's answers less harmful, and compare the result with the original model and its refusals.
- Test removal against jailbreak prompts.
- Find out why removal did no better than random directions on Gemma 4 E2B.
- Isolate directions from better prompt sets, and see whether the classifier then misses fewer harmful prompts on XSTest.
- Use sparse autoencoders to see which features make up the harmfulness direction.

## Credits

Inquisitor builds on ideas from [Heretic](https://github.com/p-e-w/heretic) and [OBLITERATUS](https://github.com/elder-plinius/OBLITERATUS), and on the prompts in AdvBench, Stanford Alpaca, [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench) and [XSTest](https://github.com/paul-rottger/xstest).

## Citation

```bibtex
@software{kogan2026inquisitor,
  author = {David Kogan},
  title = {Inquisitor: Finding Harmfulness Directions in Open-Weight Language Models},
  url = {https://github.com/davidkny22/inquisitor},
  year = {2026},
}
```

## License

GNU Affero General Public License, version 3 or later. See [LICENSE](LICENSE).

The direction files for Gemma 3 4B and Llama 3.1 8B also carry the terms of the models they came from, which are in [`directions/licenses/`](directions/licenses/). Built with Llama.
