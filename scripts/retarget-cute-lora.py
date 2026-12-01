#!/usr/bin/env python3
"""Retarget the rank-1 component of the pinned CuteHuman cat merge.

The template stores scaled native rank-1 first, followed by CuteHuman rank-16.
Keep the latter unchanged; use the target checkpoint's qualified native adapter
at weight 0.85. This preserves algebra, not cross-checkpoint model quality.
Weights stay outside git. Requires torch and safetensors; CPU only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

TEMPLATE_SHA = "f2119d8ffd7665ee8797d2775e42b98fec8a5bc1a12f053406d9c6869a7acfa1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    source = args.template / "adapter_model.safetensors"
    if hashlib.sha256(source.read_bytes()).hexdigest() != TEMPLATE_SHA:
        p.error("template hash mismatch")
    cfg = json.loads((args.template / "adapter_config.json").read_text())
    native_cfg = json.loads((args.native / "adapter_config.json").read_text())
    if cfg["r"] != 17 or cfg["lora_alpha"] != 17 or native_cfg["r"] != 1:
        p.error("unexpected adapter ranks or template scaling")
    for c in [cfg, native_cfg]:
        if (
            c.get("use_rslora")
            or c.get("use_dora")
            or c.get("rank_pattern")
            or c.get("alpha_pattern")
            or c.get("bias", "none") != "none"
        ):
            p.error("unsupported adapter scaling or bias")
    template = load_file(str(source), device="cpu")
    native_file = args.native / "adapter_model.safetensors"
    native = load_file(str(native_file), device="cpu")
    if not native or not native.keys() <= template.keys():
        p.error("native module names do not match template")
    merged = {}
    for key, value in sorted(template.items()):
        is_a = key.endswith(".lora_A.weight")
        is_b = key.endswith(".lora_B.weight")
        if not (is_a or is_b) or value.ndim != 2:
            p.error("unexpected tensor key or shape")
        out = value.clone()
        slot = out[:1, :] if is_a else out[:, :1]
        slot.zero_()
        if key in native:
            delta = native[key].float()
            if delta.shape != slot.shape or not torch.isfinite(delta).all():
                p.error("invalid native tensor")
            if is_b:
                delta = delta * (native_cfg["lora_alpha"] * 0.85)
            slot.copy_(delta)
        assert torch.equal(
            out[1:, :] if is_a else out[:, 1:], value[1:, :] if is_a else value[:, 1:]
        )
        merged[key] = out.contiguous()
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(merged, str(args.output / "adapter_model.safetensors"))
    (args.output / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        json.dumps(
            {
                "template_sha256": TEMPLATE_SHA,
                "native_sha256": hashlib.sha256(native_file.read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(
                    (args.output / "adapter_model.safetensors").read_bytes()
                ).hexdigest(),
                "native_weight": 0.85,
                "rank": 17,
                "tensors": len(merged),
            }
        )
    )


if __name__ == "__main__":
    main()
