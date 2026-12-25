# Contributing

Bug reports, fixes and experiments are all welcome.
For anything large, open an issue first, so that nobody does the same work twice.

## Agreement

Inquisitor has a short [contributor agreement](CLA.md).
You keep the copyright to your work, and your work is only ever released under an open source license.
You agree once, by ticking the box in your first pull request.

## Setup

```bash
git clone https://github.com/davidkny22/inquisitor
cd inquisitor
uv sync --extra 4bit
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The tests build tiny random models, so they need no downloads and no GPU.

## Pull requests

- Add a test that fails without your change.
- Write comments that say why, where the code does not already show it.
- Do not paste harmful prompts or a model's harmful answers into issues, pull requests or tests. Scores, counts and settings are enough.
