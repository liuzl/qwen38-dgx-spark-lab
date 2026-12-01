#!/usr/bin/env python3
"""Aggregate per-model JSON evaluation results into a Markdown comparison table."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def fmt_num(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def fmt_delta(val: float | None, base: float | None, lower_is_better: bool) -> str:
    if val is None or base is None or base == 0:
        return ""
    pct = ((val - base) / base) * 100.0
    sign = "+" if pct > 0 else ""
    better = (pct < 0) if lower_is_better else (pct > 0)
    marker = "▲" if better else ("▼" if pct != 0 else "=")
    return f" ({sign}{pct:.0f}% {marker})"


def summarize_model_modes(
    doc: dict[str, Any], thinking_filter: str | None = None
) -> list[dict[str, Any]]:
    quality_all = [r for r in doc.get("quality", []) if not r.get("dry_run")]
    perf_all = [r for r in doc.get("perf", []) if not r.get("dry_run")]

    modes = sorted(
        {
            str(r.get("thinking", "off"))
            for r in (*quality_all, *perf_all)
            if thinking_filter is None or r.get("thinking") == thinking_filter
        }
    )
    if not modes:
        fallback = doc.get("thinking_modes") or ["off"]
        modes = [m for m in fallback if thinking_filter is None or m == thinking_filter]

    summaries: list[dict[str, Any]] = []
    for mode in modes:
        quality = [r for r in quality_all if str(r.get("thinking", "off")) == mode]
        perf = [r for r in perf_all if str(r.get("thinking", "off")) == mode]

        total_q = len(quality)
        passed_q = sum(1 for r in quality if r.get("passed"))
        q_leaks = sum(1 for r in quality if r.get("thinking_leak"))

        by_cat: dict[str, list[bool]] = {}
        for row in quality:
            by_cat.setdefault(row["category"], []).append(bool(row.get("passed")))

        by_case: dict[str, list[dict[str, Any]]] = {}
        for row in perf:
            by_case.setdefault(row["case"], []).append(row)

        def case_metric(
            case_name: str,
            key: str,
            cases_map: dict[str, list[dict[str, Any]]] = by_case,
        ) -> float | None:
            vals = [
                float(r[key])
                for r in cases_map.get(case_name, [])
                if r.get(key) is not None and r.get("failures", 0) == 0
            ]
            return median_or_none(vals)

        p_leaks = sum(int(r.get("thinking_leaks") or 0) for r in perf)
        len_mismatches = sum(int(r.get("length_mismatches") or 0) for r in perf)

        summaries.append(
            {
                "model_id": doc["model_id"],
                "model_name": doc.get("model_name", doc["model_id"]),
                "track": doc.get("track", ""),
                "thinking": mode,
                "quality_passed": passed_q,
                "quality_total": total_q,
                "quality_pct": (passed_q / total_q * 100.0) if total_q else None,
                "categories": {
                    cat: f"{sum(vals)}/{len(vals)}"
                    for cat, vals in sorted(by_cat.items())
                },
                "thinking_leaks": q_leaks + p_leaks,
                "length_mismatches": len_mismatches,
                "ttft_1k_cold": case_metric("1k_c1_cold", "ttft_any_median_s"),
                "ttft_1k_warm": case_metric("1k_c1_warm", "ttft_any_median_s"),
                "decode_1k_c1": case_metric("1k_c1_cold", "decode_tok_s_mean"),
                "agg_1k_c4": case_metric("1k_c4", "aggregate_output_tok_s"),
                "agg_1k_c8": case_metric("1k_c8", "aggregate_output_tok_s"),
                "ttft_16k_c1": case_metric("16k_c1", "ttft_any_median_s"),
                "decode_16k_c1": case_metric("16k_c1", "decode_tok_s_mean"),
            }
        )
    return summaries


def render_markdown(rows: list[dict[str, Any]], baseline_id: str) -> str:
    baselines = {r["thinking"]: r for r in rows if r["model_id"] == baseline_id}

    lines = [
        "# Midsize Open-Weight Model Comparison Summary",
        "",
        "## Functional Gate Pass Rates",
        "",
        (
            "| Model | Thinking | Overall | tool_calling | coding "
            "| reasoning | chinese | long_context | Notes |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        overall = (
            f"{r['quality_passed']}/{r['quality_total']} ({r['quality_pct']:.0f}%)"
            if r["quality_total"]
            else "—"
        )
        cats = r["categories"]
        notes: list[str] = []
        if r["thinking_leaks"]:
            notes.append(f"thinking_leak={r['thinking_leaks']}")
        if r["length_mismatches"]:
            notes.append(f"len_mismatch={r['length_mismatches']}")
        note_str = ", ".join(notes) if notes else "—"
        lines.append(
            f"| `{r['model_id']}` | `{r['thinking']}` | {overall} "
            f"| {cats.get('tool_calling', '—')} "
            f"| {cats.get('coding', '—')} "
            f"| {cats.get('reasoning', '—')} "
            f"| {cats.get('chinese', '—')} "
            f"| {cats.get('long_context', '—')} "
            f"| {note_str} |"
        )

    lines.extend(
        [
            "",
            "## Serving Performance (Medians across repetitions)",
            "",
            (
                "| Model | Thinking | 1K Cold TTFT (s) | 1K Warm TTFT (s) "
                "| 1K C1 Decode (tok/s) | 1K C4 Agg (tok/s) "
                "| 1K C8 Agg (tok/s) | 16K TTFT (s) | 16K Decode (tok/s) |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        base = baselines.get(r["thinking"])
        is_base = base is not None and r["model_id"] == base["model_id"]

        def cell(
            key: str,
            digits: int,
            lower_is_better: bool,
            row: dict[str, Any] = r,
            baseline_row: dict[str, Any] | None = base,
            is_baseline: bool = is_base,
        ) -> str:
            val = row[key]
            text = fmt_num(val, digits)
            if baseline_row is not None and not is_baseline and val is not None:
                text += fmt_delta(val, baseline_row[key], lower_is_better)
            return text

        lines.append(
            f"| `{r['model_id']}` | `{r['thinking']}` "
            f"| {cell('ttft_1k_cold', 3, True)} "
            f"| {cell('ttft_1k_warm', 3, True)} "
            f"| {cell('decode_1k_c1', 1, False)} "
            f"| {cell('agg_1k_c4', 1, False)} "
            f"| {cell('agg_1k_c8', 1, False)} "
            f"| {cell('ttft_16k_c1', 3, True)} "
            f"| {cell('decode_16k_c1', 1, False)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--baseline", default="qwen38-27b")
    parser.add_argument(
        "--thinking",
        choices=("off", "on"),
        help="Optional filter for a single thinking mode",
    )
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()

    files = sorted(args.results_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON result files found in {args.results_dir}")

    rows: list[dict[str, Any]] = []
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(summarize_model_modes(doc, thinking_filter=args.thinking))

    rows.sort(
        key=lambda r: (r["thinking"], r["model_id"] != args.baseline, r["model_id"])
    )
    md = render_markdown(rows, args.baseline)

    if args.markdown_out:
        args.markdown_out.write_text(md, encoding="utf-8")
        print(f"Wrote {args.markdown_out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
