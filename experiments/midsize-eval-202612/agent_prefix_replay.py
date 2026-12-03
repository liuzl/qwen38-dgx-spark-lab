"""Replay a Chinese two-call agent task on a vLLM endpoint (single request)."""

import argparse
import hashlib
import json
import re
import threading
import urllib.request
from contextlib import suppress
from pathlib import Path

from eval_runner import stream_chat


def tool(name, keys):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": {
                "lookup_ticket": "查询工单",
                "submit_route": "提交工单路由",
            }[name],
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in keys},
                "required": keys,
            },
        },
    }


TOOLS = [tool("lookup_ticket", ["ticket"]), tool("submit_route", ["ticket", "queue"])]


def token_count(args, prompt):
    data = json.dumps({"model": args.model, "prompt": prompt}).encode()
    req = urllib.request.Request(
        args.base_url + "/tokenize", data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["count"]


def fit_lines(args, target, line):
    sample = "".join(line(i) for i in range(40))
    count = max(1, round(40 * target / token_count(args, sample)))
    return [line(i) for i in range(count)]


def monitor(base, stop, samples):
    while not stop.is_set():
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=2) as resp:
                metrics = resp.read().decode()
            match = re.search(
                r"^vllm:kv_cache_usage_perc\{[^}]*\} ([\d.eE+-]+)", metrics, re.M
            )
            if match:
                samples.append(float(match[1]))
        except OSError:
            pass
        stop.wait(0.5)


def request(args, messages, expected, scale, phase):
    payload = {
        "model": args.model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if args.reasoning_strength:
        payload["chat_template_kwargs"]["reasoning_strength"] = args.reasoning_strength
    samples = []
    stop = threading.Event()
    poll = threading.Thread(target=monitor, args=(args.base_url, stop, samples))
    poll.start()
    try:
        response = stream_chat(args.base_url, None, payload, 600)
    finally:
        stop.set()
        poll.join()
    calls = response.get("tool_calls", [])
    passed = False
    if len(calls) == 1:
        fn = calls[0].get("function", {})
        with suppress(TypeError, ValueError):
            passed = (fn.get("name"), json.loads(fn.get("arguments", ""))) == expected
    peak = max(samples, default=None)
    response.update(
        phase=phase,
        passed=passed,
        kv_usage_fraction_peak=peak,
        kv_pool_used_bytes_peak=round(peak * scale)
        if peak is not None and scale
        else None,
    )
    return response


def marker(seed, rep, field):
    return hashlib.sha256(f"{seed}:{rep}:{field}".encode()).hexdigest()


def run(args):
    history = fit_lines(
        args,
        args.history_tokens,
        lambda i: (
            f"record {i:05d} scope=archive priority=normal "
            f"state=reviewed owner=team{i % 17}\n"
        ),
    )
    suffix = fit_lines(args, 1024, lambda i: f"历史记录 {i}：已核对，无需处理。\n")
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for rep in range(args.repetitions):
        code = marker(args.seed, rep, "batch")
        ticket = "T-" + marker(args.seed, rep, "ticket")[:7]
        queue = "Q-" + marker(args.seed, rep, "queue")[:7]
        mid = len(history) // 2
        messages = [
            {
                "role": "system",
                "content": (
                    f"任务批次 {code}。你是工单助手。先查询指定工单，"
                    "再根据工具返回的当前队列提交路由。只调用相应工具。"
                ),
            },
            {
                "role": "user",
                "content": "".join(history[:mid])
                + f"\n唯一待办工单为 {ticket}。\n"
                + "".join(history[mid:])
                + "执行唯一待办。",
            },
        ]
        cold = request(
            args,
            messages,
            ("lookup_ticket", {"ticket": ticket}),
            args.pool_bytes,
            "cold",
        )
        if not cold["ok"]:
            raise RuntimeError(str(cold))
        original = (
            cold["tool_calls"][0]
            if cold["passed"]
            else {
                "id": "call_reference",
                "type": "function",
                "function": {
                    "name": "lookup_ticket",
                    "arguments": json.dumps({"ticket": ticket}),
                },
            }
        )
        call = {k: original[k] for k in ("id", "type", "function")}
        messages += [
            {
                "role": "assistant",
                "content": cold.get("content") or None if cold["passed"] else None,
                "tool_calls": [call],
            },
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "".join(suffix) + f"\n当前队列：{queue}。",
            },
        ]
        warm = request(
            args,
            messages,
            ("submit_route", {"ticket": ticket, "queue": queue}),
            args.pool_bytes,
            "followup",
        )
        rows.append(
            {
                "rep": rep,
                "cold": cold,
                "followup": warm,
                "workflow_passed": cold["passed"] and warm["passed"],
                "reference_call_injected": not cold["passed"],
            }
        )
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        for r in (cold, warm):
            print(
                rep,
                {
                    k: r.get(k)
                    for k in (
                        "phase",
                        "ok",
                        "passed",
                        "prompt_tokens",
                        "cached_tokens",
                        "ttft_any_s",
                        "kv_usage_fraction_peak",
                    )
                },
                flush=True,
            )
        if not warm["ok"]:
            raise RuntimeError(str(warm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-tokens", type=int, default=30720)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--reasoning-strength", help="Optional Muse template setting")
    parser.add_argument("--pool-bytes", type=int, help="Verified total KV pool bytes")
    run(parser.parse_args())
