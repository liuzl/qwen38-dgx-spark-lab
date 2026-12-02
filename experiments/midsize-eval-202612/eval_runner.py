#!/usr/bin/env python3
"""Unified OpenAI-compatible functional gate + serving-matrix evaluator.

Stdlib-only so it runs identically on Apple Silicon (`yutu`), DGX Spark (`spark`),
A100 (`izia100`), or RunPod without installing extra packages.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_MODELS = HERE / "models.json"
DEFAULT_CASES = HERE / "cases.json"

FILLER_PARAGRAPH = (
    "2026-12-01T00:00:00Z INFO scheduler tick: queue_depth=0 active_reqs=1 "
    "kv_cache_usage=0.142 prefix_hit_rate=0.618 batch_tokens=512 "
    "gpu_temp_c=54 power_w=118.4 mem_used_gib=19.2 status=healthy.\n"
)

PERF_PROFILES: dict[str, list[dict[str, Any]]] = {
    "stage1-yutu": [
        {
            "name": "1k_c1_cold",
            "prompt_repeats": 12,
            "concurrency": 1,
            "shared_prefix": True,
        },
        {
            "name": "1k_c1_warm",
            "prompt_repeats": 12,
            "concurrency": 1,
            "shared_prefix": True,
        },
        {
            "name": "1k_c4",
            "prompt_repeats": 12,
            "concurrency": 4,
            "shared_prefix": False,
        },
        {
            "name": "16k_c1",
            "prompt_repeats": 190,
            "concurrency": 1,
            "shared_prefix": False,
        },
    ],
    "stage2-spark": [
        {
            "name": "1k_c1_cold",
            "prompt_repeats": 12,
            "concurrency": 1,
            "shared_prefix": True,
        },
        {
            "name": "1k_c1_warm",
            "prompt_repeats": 12,
            "concurrency": 1,
            "shared_prefix": True,
        },
        {
            "name": "1k_c4",
            "prompt_repeats": 12,
            "concurrency": 4,
            "shared_prefix": False,
        },
        {
            "name": "1k_c8",
            "prompt_repeats": 12,
            "concurrency": 8,
            "shared_prefix": False,
        },
        {
            "name": "16k_c1",
            "prompt_repeats": 190,
            "concurrency": 1,
            "shared_prefix": False,
        },
    ],
}

PYTHON_EXEC_HARNESS = """
import json, sys
payload = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(payload["code"], "<candidate>", "exec"), ns, ns)
except Exception as exc:
    print(json.dumps({"ok": False, "detail": f"compile/exec error: {exc}"}))
    sys.exit(0)
fn = ns.get(payload["entry"])
if not callable(fn):
    msg = f"function {payload['entry']!r} not defined"
    print(json.dumps({"ok": False, "detail": msg}))
    sys.exit(0)
for idx, test in enumerate(payload["tests"]):
    try:
        got = fn(*test["args"])
    except Exception as exc:
        print(json.dumps({"ok": False, "detail": f"test #{idx} raised {exc}"}))
        sys.exit(0)
    if got != test["expected"]:
        print(
            json.dumps(
                {
                    "ok": False,
                    "detail": f"test #{idx} expected {test['expected']!r}, got {got!r}",
                }
            )
        )
        sys.exit(0)
print(json.dumps({"ok": True, "detail": "ok"}))
"""


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_haystack(spec: dict[str, Any]) -> str:
    repeats = int(spec["repeats"])
    pos = max(0, min(repeats, int(repeats * float(spec["needle_position"]))))
    lines = [f"[line {idx:04d}] {FILLER_PARAGRAPH}" for idx in range(repeats)]
    lines.insert(pos, spec["needle_text"] + "\n")
    return "".join(lines)


def materialize_messages(case: dict[str, Any]) -> list[dict[str, Any]]:
    messages = json.loads(json.dumps(case["messages"]))
    if "needle_filler" in case:
        haystack = build_haystack(case["needle_filler"])
        for msg in messages:
            if isinstance(msg.get("content"), str):
                msg["content"] = msg["content"].replace("{HAYSTACK}", haystack)
    return messages


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    fence = re.match(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```$", cleaned, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return cleaned


def extract_json_object(text: str) -> Any:
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except ValueError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def run_python_check_isolated(
    code: str, entry: str, tests: list[dict[str, Any]], timeout_s: int = 5
) -> tuple[bool, str]:
    payload = json.dumps({"code": code, "entry": entry, "tests": tests})
    with tempfile.TemporaryDirectory(prefix="eval-py-") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", PYTHON_EXEC_HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                cwd=tmpdir,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"execution timed out after {timeout_s}s"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:300]
        return False, f"subprocess exited {proc.returncode}: {err}"
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return False, f"harness parse failed: {exc}"
    return bool(out.get("ok")), str(out.get("detail", "unknown"))


def evaluate_check(
    check: dict[str, Any], content: str, tool_calls: list[dict[str, Any]]
) -> tuple[bool, str]:
    kind = check["type"]
    if kind == "tool_call":
        if not tool_calls:
            return False, "no tool_calls returned"
        call = tool_calls[0]
        fn = call.get("function", {})
        if fn.get("name") != check["name"]:
            return False, f"wrong tool name: {fn.get('name')!r}"
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except ValueError as exc:
            return False, f"invalid tool arguments JSON: {exc}"
        for req in check.get("required_args", []):
            if req not in args:
                return False, f"missing required arg {req!r}"
        for key, needle in check.get("arg_contains", {}).items():
            if needle.lower() not in str(args.get(key, "")).lower():
                return False, f"arg {key!r}={args.get(key)!r} missing {needle!r}"
        return True, "ok"

    if kind == "json_equals":
        try:
            parsed = extract_json_object(content)
        except Exception as exc:
            return False, f"JSON parse failed: {exc}"
        if parsed != check["expected"]:
            return False, f"expected {check['expected']!r}, got {parsed!r}"
        return True, "ok"

    if kind == "regex_all":
        for pat in check["patterns"]:
            if not re.search(pat, content):
                return False, f"pattern not matched: {pat}"
        return True, "ok"

    if kind == "chinese_format":
        text = content.strip()
        if not re.search(r"[\u4e00-\u9fff]{6,}", text):
            return False, "missing Chinese response"
        if len(text) > int(check["max_chars"]):
            return False, f"too long: {len(text)} > {check['max_chars']}"
        if check.get("require_italic") and not re.search(r"\*[^*\n]+\*", text):
            return False, "missing *italic* action"
        if check.get("require_quote") and not re.search(r'(["“][^"”\n]+["”])', text):
            return False, "missing quoted dialogue"
        return True, "ok"

    if kind == "python_exec":
        return run_python_check_isolated(
            strip_code_fences(content), check["entry"], check["tests"]
        )

    return False, f"unknown check type: {kind}"


def stream_chat(
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(stream_payload).encode("utf-8"),
        headers=headers,
    )

    t0 = time.perf_counter()
    ttft_any: float | None = None
    ttft_visible: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None
    chunks = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("timings"):
                    timings = event["timings"]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    reasoning = (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if (text or reasoning or delta.get("tool_calls")) and (
                        ttft_any is None
                    ):
                        ttft_any = time.perf_counter() - t0
                    if text and ttft_visible is None:
                        ttft_visible = time.perf_counter() - t0
                    if text:
                        content_parts.append(text)
                    if reasoning:
                        reasoning_parts.append(reasoning)
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id", ""),
                                "type": tc.get("type", "function"),
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                    if text or reasoning:
                        chunks += 1
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]

        duration_s = time.perf_counter() - t0
        prompt_tokens = usage.get(
            "prompt_tokens", usage.get("input_tokens", timings.get("prompt_n"))
        )
        completion_tokens = usage.get(
            "completion_tokens",
            usage.get("output_tokens", timings.get("predicted_n")),
        )
        decode_s = (
            duration_s - ttft_any
            if ttft_any is not None and duration_s > ttft_any
            else None
        )
        decode_tokens = (
            int(completion_tokens) - 1
            if isinstance(completion_tokens, int) and completion_tokens > 1
            else 0
        )
        decode_tok_s = (
            decode_tokens / decode_s
            if decode_s and decode_s > 0 and decode_tokens > 0
            else None
        )
        return {
            "ok": True,
            "duration_s": round(duration_s, 4),
            "ttft_any_s": round(ttft_any, 4) if ttft_any is not None else None,
            "ttft_visible_s": (
                round(ttft_visible, 4) if ttft_visible is not None else None
            ),
            "decode_tok_s": (
                round(decode_tok_s, 2) if decode_tok_s is not None else None
            ),
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens", timings.get("cache_n")
            ),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens", usage.get("reasoning_tokens")
            ),
            "chunks": chunks,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tool_calls_by_idx[idx] for idx in sorted(tool_calls_by_idx)],
        }
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        return {
            "ok": False,
            "duration_s": round(time.perf_counter() - t0, 4),
            "error": f"HTTP {exc.code}: {exc.reason}",
            "error_body": body,
        }
    except Exception as exc:
        return {
            "ok": False,
            "duration_s": round(time.perf_counter() - t0, 4),
            "error": str(exc),
        }


def thinking_extra(model_cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode == "off":
        return dict(model_cfg.get("thinking_off_extra") or {})
    if mode == "on":
        return dict(model_cfg.get("thinking_on_extra") or {})
    return {}


def has_thinking_leak(thinking_mode: str, resp: dict[str, Any]) -> bool:
    if thinking_mode != "off" or not resp.get("ok"):
        return False
    content = resp.get("content") or ""
    return (
        bool(resp.get("reasoning"))
        or bool(resp.get("reasoning_tokens") or 0)
        or "<|content_thinking|>" in content
        or "<think>" in content
    )


def run_quality_suite(
    cases: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    served_model: str,
    base_url: str,
    api_key: str | None,
    thinking_mode: str,
    timeout: int,
    dry_run: bool,
) -> list[dict[str, Any]]:
    extra = thinking_extra(model_cfg, thinking_mode)
    records: list[dict[str, Any]] = []
    for case in cases:
        payload: dict[str, Any] = {
            "model": served_model,
            "messages": materialize_messages(case),
            "max_tokens": int(case["max_tokens"]),
            "temperature": float(case["temperature"]),
        }
        payload.update(extra)
        if "tools" in case:
            payload["tools"] = case["tools"]
        if "tool_choice" in case:
            payload["tool_choice"] = case["tool_choice"]

        if dry_run:
            records.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "thinking": thinking_mode,
                    "dry_run": True,
                    "payload_bytes": len(json.dumps(payload)),
                }
            )
            continue

        resp = stream_chat(base_url, api_key, payload, timeout)
        leak = has_thinking_leak(thinking_mode, resp)
        if resp["ok"]:
            passed, detail = evaluate_check(
                case["check"], resp["content"], resp["tool_calls"]
            )
        else:
            passed, detail = False, resp.get("error", "request failed")

        rec = {
            "id": case["id"],
            "category": case["category"],
            "thinking": thinking_mode,
            "passed": passed,
            "detail": detail,
            "thinking_leak": leak,
            **resp,
        }
        records.append(rec)
        print(
            json.dumps(
                {
                    "phase": "quality",
                    "id": rec["id"],
                    "thinking": thinking_mode,
                    "passed": passed,
                    "detail": detail,
                    "thinking_leak": leak,
                    "ttft_any_s": rec.get("ttft_any_s"),
                    "decode_tok_s": rec.get("decode_tok_s"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return records


def build_perf_messages(
    prefix_tag: str, prompt_repeats: int, req_idx: int, shared_prefix: bool
) -> list[dict[str, str]]:
    header = (
        f"eval-prefix:{prefix_tag}:shared\n"
        if shared_prefix
        else f"eval-prefix:{prefix_tag}:req-{req_idx}\n"
    )
    body = header + (FILLER_PARAGRAPH * prompt_repeats)
    return [
        {
            "role": "system",
            "content": (
                "Study the operational log corpus below, then follow the final "
                "instruction continuously without stopping early."
            ),
        },
        {
            "role": "user",
            "content": (
                body + "\nGenerate a continuous numbered Python test-data module with "
                "deterministic integer fixtures and assertions. Do not conclude "
                "or summarize; keep emitting code until the token limit."
            ),
        },
    ]


def run_perf_suite(
    track: str,
    model_cfg: dict[str, Any],
    served_model: str,
    base_url: str,
    api_key: str | None,
    thinking_mode: str,
    repetitions: int,
    max_tokens: int,
    timeout: int,
    dry_run: bool,
) -> list[dict[str, Any]]:
    cases = PERF_PROFILES[track]
    extra = thinking_extra(model_cfg, thinking_mode)
    run_nonce = f"{int(time.time())}"
    rows: list[dict[str, Any]] = []

    if not dry_run:
        warmup_payload: dict[str, Any] = {
            "model": served_model,
            "messages": build_perf_messages(
                f"{model_cfg['id']}:{thinking_mode}:{run_nonce}:warmup",
                prompt_repeats=8,
                req_idx=0,
                shared_prefix=False,
            ),
            "max_tokens": 32,
            "temperature": 0.0,
        }
        warmup_payload.update(extra)
        warmup_resp = stream_chat(base_url, api_key, warmup_payload, timeout)
        if not warmup_resp["ok"]:
            raise RuntimeError(f"Perf warmup failed: {warmup_resp.get('error')}")

    for rep in range(repetitions):
        shared_tag = f"{model_cfg['id']}:{thinking_mode}:{run_nonce}:rep{rep}"
        for spec in cases:
            name = spec["name"]
            concurrency = int(spec["concurrency"])
            prompt_repeats = int(spec["prompt_repeats"])
            use_shared_prefix = bool(spec["shared_prefix"])

            if dry_run:
                rows.append(
                    {
                        "case": name,
                        "repetition": rep,
                        "thinking": thinking_mode,
                        "concurrency": concurrency,
                        "prompt_repeats": prompt_repeats,
                        "shared_prefix": use_shared_prefix,
                        "dry_run": True,
                    }
                )
                continue

            def send_one(
                req_idx: int,
                tag: str = shared_tag,
                repeats: int = prompt_repeats,
                shared: bool = use_shared_prefix,
                case_name: str = name,
            ) -> dict[str, Any]:
                prefix_id = tag if shared else f"{tag}:{case_name}"
                messages = build_perf_messages(
                    prefix_id, repeats, req_idx, shared_prefix=shared
                )
                payload: dict[str, Any] = {
                    "model": served_model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                }
                payload.update(extra)
                return stream_chat(base_url, api_key, payload, timeout)

            t0 = time.perf_counter()
            if concurrency == 1:
                results = [send_one(0)]
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=concurrency
                ) as pool:
                    results = list(pool.map(send_one, range(concurrency)))
            wall_s = time.perf_counter() - t0

            failures = [
                r for r in results if not r["ok"] or r.get("completion_tokens") is None
            ]
            length_mismatches = sum(
                1
                for r in results
                if r["ok"] and r.get("completion_tokens") != max_tokens
            )
            thinking_leaks = sum(
                1 for r in results if has_thinking_leak(thinking_mode, r)
            )
            comp_tokens = sum(r.get("completion_tokens") or 0 for r in results)
            ttfts = [
                r["ttft_any_s"] for r in results if r.get("ttft_any_s") is not None
            ]
            decodes = [
                r["decode_tok_s"] for r in results if r.get("decode_tok_s") is not None
            ]
            row = {
                "case": name,
                "repetition": rep,
                "thinking": thinking_mode,
                "concurrency": concurrency,
                "shared_prefix": use_shared_prefix,
                "target_max_tokens": max_tokens,
                "failures": len(failures),
                "length_mismatches": length_mismatches,
                "thinking_leaks": thinking_leaks,
                "wall_s": round(wall_s, 4),
                "total_completion_tokens": comp_tokens,
                "aggregate_output_tok_s": (
                    round(comp_tokens / wall_s, 2) if wall_s > 0 else None
                ),
                "ttft_any_median_s": (
                    round(statistics.median(ttfts), 4) if ttfts else None
                ),
                "decode_tok_s_mean": (
                    round(statistics.mean(decodes), 2) if decodes else None
                ),
                "prompt_tokens": (results[0].get("prompt_tokens") if results else None),
                "cached_tokens": (results[0].get("cached_tokens") if results else None),
                "requests": [
                    {
                        k: r.get(k)
                        for k in (
                            "ok",
                            "duration_s",
                            "ttft_any_s",
                            "decode_tok_s",
                            "prompt_tokens",
                            "completion_tokens",
                            "cached_tokens",
                            "finish_reason",
                            "error",
                        )
                    }
                    for r in results
                ],
            }
            rows.append(row)
            print(
                json.dumps(
                    {
                        "phase": "perf",
                        "case": name,
                        "rep": rep,
                        "thinking": thinking_mode,
                        "failures": len(failures),
                        "length_mismatches": length_mismatches,
                        "thinking_leaks": thinking_leaks,
                        "ttft_any_median_s": row["ttft_any_median_s"],
                        "decode_tok_s_mean": row["decode_tok_s_mean"],
                        "aggregate_output_tok_s": row["aggregate_output_tok_s"],
                    }
                ),
                flush=True,
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-file", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--cases-file", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--model-id", required=True, help="Candidate ID in models.json")
    parser.add_argument(
        "--track",
        choices=sorted(PERF_PROFILES.keys()),
        default="stage1-yutu",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument(
        "--served-model",
        help="Model name passed in API payload (defaults to track repo in models.json)",
    )
    parser.add_argument("--api-key", default=os.environ.get("EVAL_API_KEY"))
    parser.add_argument(
        "--suite",
        choices=("all", "smoke", "quality", "perf"),
        default="all",
    )
    parser.add_argument(
        "--thinking",
        choices=("off", "on", "both"),
        default="off",
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--perf-max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.models_file)
    candidates = {c["id"]: c for c in manifest["candidates"]}
    if args.model_id not in candidates:
        available = ", ".join(sorted(candidates))
        raise SystemExit(
            f"Unknown --model-id {args.model_id!r}. Available: {available}"
        )

    model_cfg = candidates[args.model_id]
    track_key = args.track.replace("-", "_")
    served_model = args.served_model or model_cfg[track_key]["repo"]
    all_cases = load_json(args.cases_file)["cases"]
    selected_cases = all_cases[:2] if args.suite == "smoke" else all_cases
    thinking_modes = ["off", "on"] if args.thinking == "both" else [args.thinking]

    quality_rows: list[dict[str, Any]] = []
    perf_rows: list[dict[str, Any]] = []

    for mode in thinking_modes:
        if args.suite in ("all", "smoke", "quality"):
            quality_rows.extend(
                run_quality_suite(
                    cases=selected_cases,
                    model_cfg=model_cfg,
                    served_model=served_model,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    thinking_mode=mode,
                    timeout=args.timeout,
                    dry_run=args.dry_run,
                )
            )
        if args.suite in ("all", "perf"):
            perf_rows.extend(
                run_perf_suite(
                    track=args.track,
                    model_cfg=model_cfg,
                    served_model=served_model,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    thinking_mode=mode,
                    repetitions=args.repetitions,
                    max_tokens=args.perf_max_tokens,
                    timeout=args.timeout,
                    dry_run=args.dry_run,
                )
            )

    summary = {
        "schema_version": 2,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_id": model_cfg["id"],
        "model_name": model_cfg["name"],
        "served_model": served_model,
        "track": args.track,
        "base_url": args.base_url,
        "suite": args.suite,
        "thinking_modes": thinking_modes,
        "dry_run": args.dry_run,
        "quality": quality_rows,
        "perf": perf_rows,
    }

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / f"{model_cfg['id']}.json"
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_path}")
    elif args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model_id": model_cfg["id"],
                    "served_model": served_model,
                    "quality_cases": len(quality_rows),
                    "perf_cases": len(perf_rows),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
