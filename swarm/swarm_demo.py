#!/usr/bin/env python3
"""Minimal OpenAI "swarm" demo.

This script queries multiple models in parallel and aggregates their answers.
Set `OPENAI_API_KEY` in your environment before running.
"""
import os
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    # new OpenAI SDK style
    from openai import OpenAI
except Exception:
    # fallback to legacy import
    import openai as _openai
    class OpenAI:
        def __init__(self, api_key=None):
            self._client = _openai
            if api_key:
                self._client.api_key = api_key
        def responses(self, *a, **k):
            return self._client


def query_model(client, model, prompt):
    try:
        # client may be OpenAI() instance with method `responses.create`
        if hasattr(client, "responses") and callable(getattr(client.responses, "create", None)):
            resp = client.responses.create(model=model, input=prompt)
        else:
            # fallback for older openai package
            resp = getattr(client, "Responses", None)
            # this fallback will likely throw; capture below
        # Try common response fields
        if hasattr(resp, "output_text"):
            return resp.output_text.strip()
        # Try structured output
        out = ""
        if hasattr(resp, "output") and resp.output:
            for item in resp.output:
                if isinstance(item, dict):
                    for c in item.get("content", []):
                        out += c.get("text", "")
                else:
                    out += getattr(item, "text", "")
        if out:
            return out.strip()
        # as a last resort, stringify
        return str(resp)
    except Exception as e:
        return f"ERROR: {e}"


def swarm(models, prompt, strategy="vote", max_workers=5):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the OPENAI_API_KEY environment variable before running.")

    client = OpenAI(api_key=api_key)
    results = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(models))) as ex:
        futures = {ex.submit(query_model, client, m.strip(), prompt): m.strip() for m in models}
        for fut in as_completed(futures):
            m = futures[fut]
            try:
                results[m] = fut.result()
            except Exception as e:
                results[m] = f"ERROR: {e}"

    # Aggregation strategies
    if strategy == "vote":
        # Normalize and pick the most common normalized string
        normalized = [r.strip().lower() for r in results.values()]
        counts = collections.Counter(normalized)
        winner_norm, _ = counts.most_common(1)[0]
        # return the original (un-normalized) response that matches
        for m, r in results.items():
            if r.strip().lower() == winner_norm:
                return {"aggregate": r, "by_model": results}
    # fallback: longest response
    longest = max(results.items(), key=lambda kv: len(kv[1] or ""))[1]
    return {"aggregate": longest, "by_model": results}


def main():
    parser = argparse.ArgumentParser(description="Minimal OpenAI swarm demo")
    parser.add_argument("--prompt", "-p", required=True, help="Prompt to send to the swarm")
    parser.add_argument("--models", "-m", default="gpt-4o-mini,gpt-3.5-turbo", help="Comma-separated model names")
    parser.add_argument("--strategy", "-s", default="vote", choices=["vote", "longest"], help="Aggregation strategy")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        raise SystemExit("No models provided")

    result = swarm(models, args.prompt, strategy=args.strategy)

    print("\n=== AGGREGATE RESPONSE ===\n")
    print(result["aggregate"])
    print("\n=== RESPONSES BY MODEL ===\n")
    for m, r in result["by_model"].items():
        print(f"[{m}]\n{r}\n")


if __name__ == "__main__":
    main()
