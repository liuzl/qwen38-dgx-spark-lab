#!/usr/bin/env python3
"""Bounded synthetic task and streaming comparison; no private input data."""

import argparse
import ast
import concurrent.futures
import importlib.util
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen


def api(args, messages, **extra):
    body = dict(
        model=args.model,
        messages=messages,
        temperature=0,
        seed=101,
        max_tokens=1536,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
        cache_prompt=False,
    )
    body.update(extra)
    start = time.perf_counter()
    first = None
    content, reasoning, usage, calls = "", "", {}, {}
    finish = None
    req = Request(
        args.url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=360) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            text = line[5:].strip()
            if text == b"[DONE]":
                break
            row = json.loads(text)
            usage = row.get("usage") or usage
            for choice in row.get("choices", []):
                d = choice.get("delta") or {}
                if first is None and any(
                    d.get(k) for k in ("content", "reasoning_content", "tool_calls")
                ):
                    first = time.perf_counter()
                content += d.get("content") or ""
                reasoning += d.get("reasoning_content") or ""
                finish = choice.get("finish_reason") or finish
                for call in d.get("tool_calls") or []:
                    c = calls.setdefault(
                        call.get("index", 0),
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if call.get("id"):
                        c["id"] = call["id"]
                    for k in ("name", "arguments"):
                        c["function"][k] += (call.get("function") or {}).get(k) or ""
    end = time.perf_counter()
    n = usage.get("completion_tokens", 0)
    return dict(
        content=content,
        reasoning=reasoning,
        tool_calls=list(calls.values()),
        finish_reason=finish,
        usage=usage,
        ttft_s=(first or end) - start,
        total_s=end - start,
        decode_tok_s=(n - 1) / (end - first) if first and n > 1 else None,
    )


def code_grade(text, assertions):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    source = blocks[0] if blocks else text
    tree = ast.parse(source)
    # These tasks require pure Python only. Prevent access to OS, imports,
    # dynamic execution, and dunder introspection before running synthetic code.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("disallowed statement")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("disallowed attribute")
        if isinstance(node, ast.Name) and (
            node.id.startswith("__")
            or node.id
            in {
                "open",
                "exec",
                "eval",
                "compile",
                "getattr",
                "globals",
                "locals",
                "input",
                "breakpoint",
            }
        ):
            raise ValueError("disallowed name")
    result = subprocess.run(
        ["python3", "-I", "-c", source + "\n" + assertions],
        capture_output=True,
        text=True,
        timeout=3,
        cwd="/tmp",
    )
    return result.returncode == 0, result.stderr[-1200:]


TASKS = json.loads(
    (
        Path(__file__).resolve().parents[1] / "benchmarks/corpora/bonsai-mac-tasks.json"
    ).read_text()
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=["all", "quality", "speed"], default="all")
    p.add_argument(
        "--lengths", nargs="+", choices=["1k", "4k", "16k"], default=["1k", "4k", "16k"]
    )
    p.add_argument("--skip-c2", action="store_true")
    args = p.parse_args()
    out = {
        "label": args.label,
        "phase": args.phase,
        "contract": {
            "temperature": 0,
            "thinking": False,
            "prefix_cache": False,
            "quality_max_tokens": 1536,
            "speed_max_tokens": 256,
            "speed_repetitions": 3,
            "note": (
                "whole-stack comparison, synthetic smoke tests, "
                "not a benchmark-suite estimate"
            ),
        },
        "tasks": [],
        "speed": [],
    }
    stop = threading.Event()
    samples = []

    def monitor():
        while not stop.is_set():
            try:
                rss = int(
                    subprocess.check_output(
                        ["ps", "-p", str(args.pid), "-o", "rss="], text=True
                    ).strip()
                )
                samples.append({"time": time.time(), "rss_bytes": rss * 1024})
            except Exception:
                pass
            stop.wait(1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    def save():
        out["rss_peak_bytes"] = max((s["rss_bytes"] for s in samples), default=0)
        out["rss_samples"] = samples
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    try:
        out["warmup"] = api(
            args, [{"role": "user", "content": "Reply with OK."}], max_tokens=8
        )
        save()
        if args.phase in {"all", "quality"}:
            for name, prompt, kind, expected in TASKS:
                r = {"name": name}
                try:
                    r.update(api(args, [{"role": "user", "content": prompt}]))
                    text = r["content"].strip()
                    if kind == "json":
                        r["passed"] = json.loads(text) == expected
                    elif kind == "exact":
                        r["passed"] = text == expected
                    else:
                        r["passed"], r["test_error"] = code_grade(text, expected)
                    r["passed"] = (
                        r["passed"]
                        and r["finish_reason"] != "length"
                        and not r["reasoning"]
                    )
                except Exception as e:
                    r.update(passed=False, error=str(e))
                out["tasks"].append(r)
                save()
                print(
                    args.label,
                    name,
                    r["passed"],
                    round(r.get("total_s", 0), 2),
                    flush=True,
                )
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "get_stock",
                        "description": "Look up current stock by SKU.",
                        "parameters": {
                            "type": "object",
                            "properties": {"sku": {"type": "string"}},
                            "required": ["sku"],
                            "additionalProperties": False,
                        },
                    },
                }
            ]
            for mode in ("required", "auto"):
                msgs = [
                    {
                        "role": "user",
                        "content": (
                            "请调用get_stock查询SKU-314库存，不要猜测。"
                            "查到后只回复JSON，键为sku和available。"
                        ),
                    }
                ]
                r = {"name": "tool_loop_" + mode}
                try:
                    a = api(args, msgs, tools=tools, tool_choice=mode)
                    calls = a["tool_calls"]
                    valid = (
                        len(calls) == 1
                        and calls[0]["function"]["name"] == "get_stock"
                        and json.loads(calls[0]["function"]["arguments"])
                        == {"sku": "SKU-314"}
                    )
                    r.update(first=a, call_valid=valid, passed=False)
                    if valid:
                        msgs += [
                            {
                                "role": "assistant",
                                "content": a["content"] or None,
                                "tool_calls": calls,
                            },
                            {
                                "role": "tool",
                                "tool_call_id": calls[0]["id"],
                                "content": '{"sku":"SKU-314","available":17}',
                            },
                        ]
                        b = api(args, msgs, tools=tools, tool_choice="auto")
                        r["second"] = b
                        r["passed"] = (
                            json.loads(b["content"])
                            == {"sku": "SKU-314", "available": 17}
                            and not b["tool_calls"]
                        )
                except Exception as e:
                    r.update(passed=False, error=str(e))
                out["tasks"].append(r)
                save()
                print(args.label, r["name"], r["passed"], flush=True)
        if args.phase in {"all", "speed"}:
            spec = importlib.util.spec_from_file_location(
                "bench", Path(__file__).with_name("benchmark-openai.py")
            )
            import sys

            bench = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = bench
            spec.loader.exec_module(bench)
            for length, repeats in (("1k", 19), ("4k", 76), ("16k", 307)):
                if length not in args.lengths:
                    continue
                for rep in range(3):
                    case = bench.Case(
                        "bonsai_" + length + "_rep" + str(rep), repeats, 1, 1
                    )
                    r = {"name": length, "repeat": rep}
                    try:
                        r.update(api(args, bench.prompt_for(case, rep), max_tokens=256))
                        r["valid"] = (
                            r["usage"].get("completion_tokens") == 256
                            and r["finish_reason"] == "length"
                            and not r["reasoning"]
                            and not (r["usage"].get("prompt_tokens_details") or {}).get(
                                "cached_tokens", 0
                            )
                        )
                    except Exception as e:
                        r.update(valid=False, error=str(e))
                    out["speed"].append(r)
                    save()
                    print(
                        args.label,
                        length,
                        rep,
                        r.get("valid"),
                        round(r.get("ttft_s", 0), 2),
                        round(r.get("decode_tok_s") or 0, 2),
                        flush=True,
                    )
            if not args.skip_c2:
                case = bench.Case("bonsai_c2", 19, 2, 2)
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    rs = list(
                        pool.map(
                            lambda i: api(
                                args, bench.prompt_for(case, i), max_tokens=256
                            ),
                            range(2),
                        )
                    )
                out["c2"] = {"requests": rs, "wall_s": time.perf_counter() - start}
    finally:
        stop.set()
        thread.join(2)
        save()
    print("DONE", args.output, flush=True)


if __name__ == "__main__":
    main()
