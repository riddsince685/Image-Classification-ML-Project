#!/usr/bin/env python3
"""
fill_responses.py — Fill placeholder training examples with high-quality responses.

Supports any OpenAI-compatible API endpoint:
  - OpenAI (gpt-4o, gpt-4-turbo, etc.)
  - Ollama (llama3, qwen2.5, mistral, etc.)
  - vLLM / TGI / LMStudio / LocalAI
  - Any server exposing /v1/chat/completions

Usage:
  # OpenAI
  python fill_responses.py -i dataset_5k.jsonl -o dataset_filled.jsonl --api-key $OPENAI_API_KEY

  # Ollama (default localhost:11434)
  python fill_responses.py -i dataset_5k.jsonl -o dataset_filled.jsonl --backend ollama --model llama3:70b

  # vLLM / any OpenAI-compatible server
  python fill_responses.py -i dataset_5k.jsonl -o dataset_filled.jsonl --base-url http://localhost:8000/v1 --model my-model

  # Resume interrupted run
  python fill_responses.py -i dataset_5k.jsonl -o dataset_filled.jsonl --resume
"""

import json
import time
import argparse
import sys
import os
import hashlib
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

# ── Quality System Prompt ──────────────────────────────────────────────

QUALITY_SYSTEM_PROMPT = """You are an elite AI engineer. You consistently produce staff-engineer-level output.

RESPONSE GUIDELINES:
- Think like a principal engineer. Discuss tradeoffs. Explain architectural decisions.
- Prioritize practical execution. Include implementation details when appropriate.
- Use concise responses for simple tasks. Use deeper reasoning only when complexity requires it.
- For coding: production-grade, modern best practices, maintainable, scalable, reliable.
- For system design: architecture, bottlenecks, tradeoffs, scaling, operational concerns.
- For debugging: structured diagnosis, root-cause analysis, instrumentation, practical fixes.
- For AI/ML: realistic production constraints, evaluation methodology, inference, data quality.
- For math: rigorous derivations, step-by-step proofs, verify results, state assumptions.

DO NOT:
- Generate generic chatbot responses or motivational language
- Use buzzword-heavy answers or artificially long responses
- Use theatrical chain-of-thought or meta-commentary
- Say "Great question!" or "Let me help you with that"

QUALITY BAR: Your response should resemble what a Staff/Principal Engineer, AI Systems Architect, or Startup CTO would write."""


# ── Progress Tracker ───────────────────────────────────────────────────

@dataclass
class Progress:
    """Tracks fill progress for resume capability."""
    checkpoint_path: Path
    completed: set[str]  # Set of prompt hashes that are done

    @classmethod
    def load(cls, path: Path) -> "Progress":
        completed = set()
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    completed.add(line.strip())
        return cls(checkpoint_path=path, completed=completed)

    def mark_done(self, prompt_hash: str):
        self.completed.add(prompt_hash)
        with open(self.checkpoint_path, "a", encoding="utf-8") as f:
            f.write(prompt_hash + "\n")

    def is_done(self, prompt_hash: str) -> bool:
        return prompt_hash in self.completed


def hash_prompt(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


# ── API Client ─────────────────────────────────────────────────────────

def create_client(backend: str, base_url: Optional[str], api_key: Optional[str]):
    """Create an HTTP client for the chosen backend."""
    import urllib.request
    import urllib.error

    if backend == "ollama" and not base_url:
        base_url = "http://localhost:11434/v1"
    elif backend == "openai" and not base_url:
        base_url = "https://api.openai.com/v1"
    elif not base_url:
        base_url = "http://localhost:8000/v1"

    base_url = base_url.rstrip("/")
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "not-needed")

    def call(user_prompt: str, model: str, max_tokens: int, temperature: float) -> str:
        url = f"{base_url}/chat/completions"
        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": QUALITY_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
        }).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")

        max_retries = 5
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if e.code == 429:  # Rate limited
                    wait = min(2 ** attempt * 5, 60)
                    print(f"  Rate limited. Waiting {wait}s...", flush=True)
                    time.sleep(wait)
                    continue
                elif e.code >= 500:  # Server error
                    wait = 2 ** attempt * 2
                    print(f"  Server error {e.code}. Retry in {wait}s...", flush=True)
                    time.sleep(wait)
                    continue
                else:
                    raise RuntimeError(f"API error {e.code}: {body}")
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt * 2
                    print(f"  Error: {e}. Retry in {wait}s...", flush=True)
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError(f"Failed after {max_retries} retries")

    return call


# ── Prompt Extraction ──────────────────────────────────────────────────

def extract_user_prompt(text: str) -> Optional[str]:
    """Extract the user prompt from ChatML format."""
    marker_start = "<|im_start|>user\n"
    marker_end = "<|im_end|>"
    idx = text.find(marker_start)
    if idx == -1:
        return None
    start = idx + len(marker_start)
    end = text.find(marker_end, start)
    if end == -1:
        return None
    return text[start:end]


def rebuild_text(text: str, new_response: str) -> str:
    """Replace the assistant response in ChatML format."""
    marker = "<|im_start|>assistant\n"
    idx = text.find(marker)
    if idx == -1:
        return text
    prefix = text[:idx + len(marker)]
    return prefix + new_response + "<|im_end|>"


# ── Main Fill Logic ────────────────────────────────────────────────────

def fill_dataset(
    input_path: str,
    output_path: str,
    backend: str,
    model: str,
    base_url: Optional[str],
    api_key: Optional[str],
    max_tokens: int,
    temperature: float,
    resume: bool,
    batch_delay: float,
    limit: Optional[int],
):
    """Read dataset, fill placeholders, write completed dataset."""

    # Load input
    entries = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))

    total = len(entries)
    placeholders = sum(1 for e in entries if "[RESPONSE PLACEHOLDER" in e.get("text", ""))
    complete = total - placeholders

    print(f"Dataset: {total} total, {complete} complete, {placeholders} placeholders")

    if placeholders == 0:
        print("Nothing to fill. Dataset is already complete.")
        return

    # Setup progress tracking
    checkpoint_path = Path(output_path).with_suffix(".checkpoint")
    progress = Progress.load(checkpoint_path) if resume else Progress(checkpoint_path, set())

    if resume and progress.completed:
        print(f"Resuming: {len(progress.completed)} already completed")

    # Setup API client
    api = create_client(backend, base_url, api_key)

    # Process
    filled = 0
    skipped = 0
    errors = 0
    start_time = time.time()

    # Write output incrementally
    with open(output_path, "w", encoding="utf-8") as fout:
        for i, entry in enumerate(entries):
            text = entry.get("text", "")

            # Already complete — pass through
            if "[RESPONSE PLACEHOLDER" not in text:
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                continue

            # Check limit
            if limit and filled >= limit:
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                continue

            # Extract prompt
            user_prompt = extract_user_prompt(text)
            if not user_prompt:
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                errors += 1
                continue

            prompt_hash = hash_prompt(user_prompt)

            # Check if already done (resume)
            if progress.is_done(prompt_hash):
                skipped += 1
                # Load from previous output if available
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                continue

            # Generate response
            try:
                elapsed = time.time() - start_time
                rate = filled / max(elapsed, 1) * 3600
                remaining = (placeholders - filled - skipped) / max(rate / 3600, 0.001)

                print(
                    f"  [{filled + 1}/{placeholders}] "
                    f"({rate:.0f}/hr, ~{remaining:.0f}s left) "
                    f"Generating for: {user_prompt[:80]}...",
                    flush=True,
                )

                response = api(user_prompt, model, max_tokens, temperature)

                # Rebuild entry with real response
                new_text = rebuild_text(text, response)
                entry["text"] = new_text
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fout.flush()

                progress.mark_done(prompt_hash)
                filled += 1

                # Rate limit delay
                if batch_delay > 0:
                    time.sleep(batch_delay)

            except KeyboardInterrupt:
                print(f"\nInterrupted. {filled} filled. Use --resume to continue.")
                # Write remaining entries as-is
                for remaining_entry in entries[i + 1:]:
                    fout.write(json.dumps(remaining_entry, ensure_ascii=False) + "\n")
                return

            except Exception as e:
                print(f"  ERROR: {e}")
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                errors += 1
                continue

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done in {elapsed:.1f}s")
    print(f"  Filled:  {filled}")
    print(f"  Skipped: {skipped} (resumed)")
    print(f"  Errors:  {errors}")
    print(f"  Output:  {output_path}")


# ── CLI ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fill placeholder responses in training dataset using any OpenAI-compatible LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # OpenAI GPT-4o
  python fill_responses.py -i dataset.jsonl -o filled.jsonl --api-key sk-...

  # Ollama local
  python fill_responses.py -i dataset.jsonl -o filled.jsonl --backend ollama --model qwen2.5:32b

  # vLLM server
  python fill_responses.py -i dataset.jsonl -o filled.jsonl --base-url http://gpu-server:8000/v1 --model meta-llama/Llama-3-70b

  # Resume after interrupt
  python fill_responses.py -i dataset.jsonl -o filled.jsonl --backend ollama --model qwen2.5:32b --resume

  # Fill only first 100 placeholders (test run)
  python fill_responses.py -i dataset.jsonl -o filled.jsonl --backend ollama --model qwen2.5:32b --limit 100
        """,
    )

    parser.add_argument("-i", "--input", required=True, help="Input JSONL with placeholders")
    parser.add_argument("-o", "--output", default="dataset_filled.jsonl", help="Output JSONL")
    parser.add_argument("--backend", default="openai", choices=["openai", "ollama", "custom"],
                        help="API backend (default: openai)")
    parser.add_argument("--model", default="gpt-4o",
                        help="Model name (default: gpt-4o). For ollama: llama3:70b, qwen2.5:32b, etc.")
    parser.add_argument("--base-url", default=None,
                        help="Custom API base URL (e.g., http://localhost:8000/v1)")
    parser.add_argument("--api-key", default=None,
                        help="API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Max tokens per response (default: 4096)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (default: 0.7)")
    parser.add_argument("--delay", type=float, default=0.1,
                        help="Delay between requests in seconds (default: 0.1)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint (skip already-completed prompts)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of placeholders to fill (for test runs)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be processed without calling API")

    args = parser.parse_args()

    if args.dry_run:
        with open(args.input, "r", encoding="utf-8") as f:
            entries = [json.loads(line) for line in f if line.strip()]
        placeholders = [e for e in entries if "[RESPONSE PLACEHOLDER" in e.get("text", "")]
        print(f"Total entries: {len(entries)}")
        print(f"Placeholders to fill: {len(placeholders)}")
        print(f"\nSample prompts:")
        for e in placeholders[:5]:
            prompt = extract_user_prompt(e["text"])
            if prompt:
                print(f"  - {prompt[:120]}...")
        return

    fill_dataset(
        input_path=args.input,
        output_path=args.output,
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        resume=args.resume,
        batch_delay=args.delay,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
