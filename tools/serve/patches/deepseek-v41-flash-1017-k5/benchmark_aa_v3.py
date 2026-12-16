#!/usr/bin/env python3
"""Run one cold-prefix AA v3 request against a dedicated 1017 K5 service."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


METRIC = re.compile(r"vllm:([a-zA-Z0-9_]+)(\{.*\})?\s+(\S+)")
K = 5
PROMPT_TOKENS = 10033


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_request(payload, expected_sha256):
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, "request SHA-256 mismatch")
    request = json.loads(payload)
    expected = {
        "max_tokens": 65536, "seed": 20271023, "temperature": 0.6, "top_p": 1,
        "top_k": -1, "reasoning_effort": "max",
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": "max"},
        "stream": True, "stream_options": {"include_usage": True},
    }
    for name, value in expected.items():
        require(request.get(name) == value, f"expected AA v3 request field {name}={value!r}")
    require(request.get("model") and request.get("messages"), "model and messages are required")


def metric_series(raw):
    series = {}
    for line in raw.decode().splitlines():
        match = METRIC.fullmatch(line)
        if match:
            name, labels, value = match.groups()
            key = name, labels or ""
            require(key not in series, f"duplicate metric series {key}")
            series[key] = float(value)
    return series


def require_idle(series):
    for name in ("num_requests_running", "num_requests_waiting"):
        values = [value for (metric, _), value in series.items() if metric == name]
        require(values and all(value == 0 for value in values), f"{name} must be present and zero")


def stream_result(lines):
    data = []
    ids = set()
    finish = []
    usage = None
    first = last = done = None
    for raw, elapsed_ns in lines:
        line = raw.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))
            event_at = elapsed_ns
        elif not line and data:
            require(done is None, "SSE event after [DONE]")
            payload = b"\n".join(data)
            data.clear()
            if payload == b"[DONE]":
                done = event_at
                continue
            event = json.loads(payload)
            require(not event.get("error") and event.get("type") != "error", "server SSE error")
            if event.get("id"):
                ids.add(event["id"])
            if event.get("usage") is not None:
                require(usage is None, "duplicate SSE usage")
                usage = event["usage"]
            choices = event.get("choices", [])
            require(len(choices) <= 1, "expected one streamed choice")
            for choice in choices:
                require(choice.get("index", 0) == 0, "unexpected SSE choice index")
                if choice.get("finish_reason") is not None:
                    finish.append(choice["finish_reason"])
                delta = choice.get("delta") or {}
                require(not (delta.get("tool_calls") or delta.get("function_call")), "unexpected tool call")
                if delta.get("reasoning_content") or delta.get("reasoning") or delta.get("content"):
                    if first is None:
                        first = event_at
                    last = event_at
        elif line:
            require(line.startswith((b":", b"event:", b"id:", b"retry:")), "unexpected non-SSE line")
    require(not data and done is not None and len(ids) == 1 and usage is not None
            and first is not None and 0 <= first <= last <= done and last > 0,
            "incomplete SSE response")
    require(finish == ["stop"], f"expected natural stop, got {finish}")
    require(usage["prompt_tokens"] == PROMPT_TOKENS, f"expected {PROMPT_TOKENS} native prompt tokens")
    require(type(usage["completion_tokens"]) is int and usage["completion_tokens"] > 1,
            "invalid native completion count")
    require((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) == 0, "API reports cached tokens")
    return {
        "response_id": ids.pop(), "usage": usage, "finish_reason": finish[0],
        "ttft_seconds": first / 1e9, "last_content_seconds": last / 1e9, "done_seconds": done / 1e9,
    }


def summarize(stream, before, after):
    deltas = defaultdict(dict)
    for (name, labels), initial in before.items():
        if name.startswith(("request_", "spec_decode_", "generation_", "prefix_", "external_prefix_",
                            "num_preemptions")) and name.endswith(("_total", "_sum", "_count")):
            require((name, labels) in after, f"metric disappeared {name} {labels}")

    def delta(name, optional=False):
        if name not in deltas:
            for (metric, labels), value in after.items():
                if metric == name:
                    change = value - before.get((metric, labels), 0)
                    require(math.isfinite(change) and change >= 0, f"bad counter delta {metric} {labels}")
                    deltas[name][labels] = change
        require(optional or deltas[name], f"missing metric {name}")
        return sum(deltas[name].values())

    n = stream["usage"]["completion_tokens"]
    require(delta("request_success_total") == 1 and any(
        'finished_reason="stop"' in labels and value == 1
        for labels, value in deltas["request_success_total"].items()
    ), "metrics did not record exactly one natural completion")
    require(delta("generation_tokens_total") == delta("request_generation_tokens_sum") == n,
            "server generation metrics disagree with native SSE usage")
    for metric in ("request_decode_time_seconds", "request_time_per_output_token_seconds", "request_generation_tokens"):
        require(delta(metric + "_count") == 1, f"{metric} did not observe exactly one request")
    for metric in ("num_preemptions_total", "prefix_cache_hits_total", "external_prefix_cache_hits_total"):
        require(delta(metric, optional=metric.startswith("external_")) == 0, f"unexpected {metric}")
    rounds = delta("spec_decode_num_drafts_total")
    proposed = delta("spec_decode_num_draft_tokens_total")
    accepted = delta("spec_decode_num_accepted_tokens_total")
    require(all(value.is_integer() for value in (rounds, proposed, accepted))
            and rounds > 0 and proposed == K * rounds and 0 <= accepted <= proposed
            and rounds + accepted == n, "K5 token and draft counters do not reconcile")
    decode = delta("request_decode_time_seconds_sum")
    tpot = delta("request_time_per_output_token_seconds_sum")
    require(decode > 0 and math.isclose(tpot, decode / (n - 1), rel_tol=1e-5, abs_tol=1e-9),
            "server decode time/TPOT disagrees with native token count")
    return {
        **stream, "aa_v3_output_tokens_per_second": n / stream["last_content_seconds"],
        "server_decode_seconds": decode, "server_decode_tokens_per_second": (n - 1) / decode,
        "server_ms_per_draft_round_proxy": 1000 * decode / rounds,
        "draft_rounds": int(rounds), "proposed_draft_tokens": int(proposed),
        "accepted_draft_tokens": int(accepted), "aal": accepted / rounds,
        "output_tokens_per_round_including_bonus": n / rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Service origin, without /v1")
    parser.add_argument("--request", required=True, type=Path, help="Frozen AA v3 chat request JSON")
    parser.add_argument("--request-sha256", required=True, help="Expected SHA-256 of the request bytes")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for raw and parsed results")
    args = parser.parse_args()
    opener = build_opener(NoRedirect())
    api_key = os.environ.get("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def open_endpoint(path, data=None):
        request_headers = {**headers, "Content-Type": "application/json"} if data is not None else headers
        return opener.open(Request(args.base_url.rstrip("/") + path, data=data, headers=request_headers))

    def snapshot(filename):
        with open_endpoint("/metrics") as response:
            raw = response.read()
        (args.output_dir / filename).write_bytes(raw)
        series = metric_series(raw)
        require_idle(series)
        return series

    try:
        payload = args.request.read_bytes()
        validate_request(payload, args.request_sha256)
        args.output_dir.mkdir(mode=0o700)
        snapshot("before-reset.prom")
        with open_endpoint("/reset_prefix_cache", b"{}") as response:
            (args.output_dir / "prefix-reset.raw").write_bytes(response.read())
        before = snapshot("before.prom")

        def capture():
            with (args.output_dir / "response.raw").open("xb") as raw, (
                args.output_dir / "lines.jsonl"
            ).open("x") as ledger:
                started = time.perf_counter_ns()
                with open_endpoint("/v1/chat/completions", payload) as response:
                    require(response.status == 200 and response.headers.get_content_type() == "text/event-stream",
                            "expected HTTP 200 SSE response")
                    for ordinal, line in enumerate(response):
                        elapsed_ns = time.perf_counter_ns() - started
                        raw.write(line)
                        ledger.write(json.dumps({"ordinal": ordinal, "elapsed_ns": elapsed_ns,
                                                 "bytes": len(line), "sha256": hashlib.sha256(line).hexdigest()}) + "\n")
                        yield line, elapsed_ns

        stream = stream_result(capture())
        after = snapshot("after.prom")
        result = summarize(stream, before, after)
        result["request_sha256"] = args.request_sha256
        result["response_sha256"] = hashlib.sha256((args.output_dir / "response.raw").read_bytes()).hexdigest()
        report = json.dumps(result, indent=2) + "\n"
        (args.output_dir / "result.json").write_text(report)
        print(report, end="")
    except (OSError, URLError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"AA v3 benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
