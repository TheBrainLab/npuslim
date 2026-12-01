#!/usr/bin/env python3
"""Regenerate assistant responses with the target model (official DFlash data pipeline)."""

from __future__ import annotations

import argparse
import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator

import aiohttp
from tqdm import tqdm
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate assistant responses for merged official prompts."
    )
    parser.add_argument("--input", type=Path, required=True, help="Prompt JSONL from merge step")
    parser.add_argument("--output", type=Path, required=True, help="Output conversations JSONL")
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="vLLM OpenAI-compatible chat endpoint",
    )
    parser.add_argument("--model", default=None, help="Model id exposed by vLLM")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="Total context budget (prompt + completion). Must match vLLM --max-model-len.",
    )
    parser.add_argument(
        "--min-max-tokens",
        type=int,
        default=64,
        help="Minimum completion budget after prompt truncation.",
    )
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N prompt lines (for multi-node sharding).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many prompts after --offset.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--enable-thinking",
        type=str,
        default="0",
        help="Qwen3 chat_template enable_thinking (0/false=no-think, 1/true=think). "
        "Default 0 for train/eval alignment without <think>.",
    )
    return parser.parse_args()


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _load_seen(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = obj.get("id")
            if record_id is not None:
                seen.add(str(record_id))
    return seen


def _iter_records(
    path: Path, offset: int = 0, limit: int | None = None
) -> Iterator[dict[str, Any]]:
    end = None if limit is None else offset + limit
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < offset:
                continue
            if end is not None and idx >= end:
                break
            yield json.loads(line)


def _count_records(path: Path, offset: int = 0, limit: int | None = None) -> int:
    end = None if limit is None else offset + limit
    total = 0
    with path.open(encoding="utf-8") as f:
        for idx, _ in enumerate(f):
            if idx < offset:
                continue
            if end is not None and idx >= end:
                break
            total += 1
    return total


def _to_conversations(messages: list[dict[str, str]], assistant_text: str) -> list[dict[str, str]]:
    conversations: list[dict[str, str]] = []
    for turn in messages:
        role = turn["role"]
        if role == "system":
            conversations.append({"from": "system", "value": turn["content"]})
        elif role == "user":
            conversations.append({"from": "human", "value": turn["content"]})
        else:
            raise ValueError(f"Unexpected role in prompt messages: {role}")
    conversations.append({"from": "gpt", "value": assistant_text})
    return conversations


def _prompt_token_count(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    enable_thinking: bool,
) -> int:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return len(tokenizer.encode(prompt, add_special_tokens=False))


def _fit_messages_for_context(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    max_model_len: int,
    max_tokens: int,
    min_max_tokens: int,
    enable_thinking: bool,
) -> tuple[list[dict[str, str]], int] | None:
    """Truncate prompt and/or reduce max_tokens so the request fits max_model_len."""
    msgs = deepcopy(messages)
    desired_output = min(max_tokens, max_model_len - 1)
    prompt_budget = max_model_len - desired_output

    prompt_tokens = _prompt_token_count(tokenizer, msgs, enable_thinking)
    if prompt_tokens <= prompt_budget:
        effective_output = min(desired_output, max_model_len - prompt_tokens)
        return msgs, max(effective_output, min_max_tokens)

    system_msgs = [m for m in msgs if m["role"] == "system"]
    user_msgs = [m for m in msgs if m["role"] == "user"]
    if user_msgs:
        msgs = system_msgs[:1] + [user_msgs[-1]]
        prompt_tokens = _prompt_token_count(tokenizer, msgs, enable_thinking)
        if prompt_tokens <= prompt_budget:
            effective_output = min(desired_output, max_model_len - prompt_tokens)
            return msgs, max(effective_output, min_max_tokens)

    last_user_idx = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    encoded = tokenizer.encode(msgs[last_user_idx]["content"], add_special_tokens=False)
    if encoded:
        lo, hi = 0, len(encoded)
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            trial = deepcopy(msgs)
            trial[last_user_idx]["content"] = tokenizer.decode(
                encoded[-mid:], skip_special_tokens=True
            )
            if mid == 0 or _prompt_token_count(tokenizer, trial, enable_thinking) <= prompt_budget:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        msgs[last_user_idx]["content"] = tokenizer.decode(
            encoded[-best:], skip_special_tokens=True
        )

    prompt_tokens = _prompt_token_count(tokenizer, msgs, enable_thinking)
    if prompt_tokens >= max_model_len - min_max_tokens:
        return None

    effective_output = min(desired_output, max_model_len - prompt_tokens)
    if effective_output < min_max_tokens:
        return None
    return msgs, effective_output


async def _detect_model(endpoint: str) -> str:
    models_endpoint = endpoint.replace("/v1/chat/completions", "/v1/models")
    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout) as session, session.get(
        models_endpoint
    ) as response:
        data = await response.json()
        models = data.get("data", [])
        if not models:
            raise ValueError(f"No models found at {models_endpoint}")
        return models[0]["id"]


async def _write_skip(
    skipped_fh,
    write_lock: asyncio.Lock,
    entry: dict[str, Any],
) -> None:
    async with write_lock:
        skipped_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        skipped_fh.flush()


async def main_async() -> None:
    args = parse_args()
    enable_thinking = _as_bool(args.enable_thinking)
    model = args.model or await _detect_model(args.endpoint)
    print(f"Using model: {model}")
    print(f"enable_thinking: {enable_thinking}")
    print(
        f"Context budget: max_model_len={args.max_model_len}, "
        f"max_tokens={args.max_tokens}, min_max_tokens={args.min_max_tokens}"
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    skipped_path = args.output.with_suffix(".skipped.jsonl")
    seen = _load_seen(args.output) if args.resume else set()
    if args.resume:
        seen.update(_load_seen(skipped_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if args.resume and args.output.exists() else "w"
    skipped_mode = "a" if args.resume and skipped_path.exists() else "w"

    offset = max(0, int(args.offset or 0))
    print("Counting input records...")
    total = _count_records(args.input, offset=offset, limit=args.limit)
    print(
        f"Shard: offset={offset} limit={args.limit} -> records_to_scan={total}, "
        f"already_done={len(seen)}, concurrency={args.concurrency}"
    )

    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=90, sock_read=None)
    stats = {"ok": 0, "skipped": 0, "errors": 0}
    # Default aiohttp limit is 100 connections, which caps a DP=8 server at ~12
    # requests per NPU and leaves AICore idle.
    connector = aiohttp.TCPConnector(limit=0)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        with args.output.open(file_mode, encoding="utf-8") as out_fh, skipped_path.open(
            skipped_mode, encoding="utf-8"
        ) as skipped_fh:
            progress = tqdm(total=total)

            async def process(record: dict[str, Any]) -> None:
                record_id = str(record["id"])
                if record_id in seen:
                    progress.update(1)
                    return

                async with semaphore:
                    fitted = await asyncio.to_thread(
                        _fit_messages_for_context,
                        tokenizer,
                        record["messages"],
                        args.max_model_len,
                        args.max_tokens,
                        args.min_max_tokens,
                        enable_thinking,
                    )
                    if fitted is None:
                        await _write_skip(
                            skipped_fh,
                            write_lock,
                            {
                                "id": record_id,
                                "source": record.get("source"),
                                "reason": "prompt_too_long_after_truncation",
                            },
                        )
                        stats["skipped"] += 1
                        progress.update(1)
                        return

                    messages, effective_max_tokens = fitted
                    payload = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": effective_max_tokens,
                        "temperature": 0.7,
                        # Qwen3 / vLLM: disable <think> block in regenerated replies.
                        "chat_template_kwargs": {"enable_thinking": enable_thinking},
                    }
                    async with session.post(args.endpoint, json=payload) as response:
                        body = await response.text()
                        if response.status != 200:
                            await _write_skip(
                                skipped_fh,
                                write_lock,
                                {
                                    "id": record_id,
                                    "source": record.get("source"),
                                    "reason": "api_error",
                                    "status": response.status,
                                    "error": body[:2000],
                                },
                            )
                            stats["errors"] += 1
                            progress.update(1)
                            return
                        data = json.loads(body)

                    if "choices" not in data:
                        await _write_skip(
                            skipped_fh,
                            write_lock,
                            {
                                "id": record_id,
                                "source": record.get("source"),
                                "reason": "missing_choices",
                                "error": body[:2000],
                            },
                        )
                        stats["errors"] += 1
                        progress.update(1)
                        return

                    choice = data["choices"][0]["message"]
                    assistant_text = choice.get("content") or ""
                    # Some vLLM builds put reasoning in a separate field when thinking is on.
                    reasoning = choice.get("reasoning_content") or choice.get("reasoning")
                    if reasoning and enable_thinking and "<think>" not in assistant_text:
                        assistant_text = (
                            f"<think>\n{reasoning}\n</think>\n\n{assistant_text}"
                        )
                    output = {
                        "id": record_id,
                        "source": record.get("source"),
                        "conversations": _to_conversations(messages, assistant_text),
                    }
                    async with write_lock:
                        out_fh.write(json.dumps(output, ensure_ascii=False) + "\n")
                        out_fh.flush()
                    stats["ok"] += 1
                    progress.update(1)

            pending: set[asyncio.Task[None]] = set()
            max_pending = args.concurrency * 4
            for record in _iter_records(args.input, offset=offset, limit=args.limit):
                task = asyncio.create_task(process(record))
                pending.add(task)
                task.add_done_callback(pending.discard)
                if len(pending) >= max_pending:
                    await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)

            if pending:
                await asyncio.gather(*pending)
            progress.close()

    print(f"Wrote regenerated conversations to {args.output}")
    print(
        f"Done: ok={stats['ok']} skipped={stats['skipped']} errors={stats['errors']} "
        f"(skipped log: {skipped_path})"
    )


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
