# Minimal OpenAI Swarm Demo

This small demo shows how to query multiple OpenAI models in parallel and aggregate their answers (simple voting or longest-answer fallback).

Prerequisites
- Python 3.9+
- An OpenAI API key set in the environment: `export OPENAI_API_KEY=...`
- Install dependencies: `pip install -r requirements.txt`

Usage

Run the demo from the repository root:

```bash
python swarm_demo.py --prompt "Write a one-sentence summary of climate change." --models "gpt-4o-mini,gpt-3.5-turbo" --strategy vote
```

Notes
- The script uses the environment variable `OPENAI_API_KEY` and does not store keys in code.
- The model names are examples. Use whichever models are available on your account.
- Aggregation is intentionally minimal: exact-text voting (case-insensitive) or selecting the longest response.

If you'd like, I can:
- Add a Jupyter notebook demo (`test.ipynb`) that runs the swarm and displays results inline.
- Add Dockerfile / GitHub Actions for CI.
