#!/usr/bin/env python3

from __future__ import annotations

import argparse
import pathlib
import random
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meltkv.cache import MeltKVCache, nbits_to_dtype
from meltkv.codebooks import (
    KEY_HEADS_PER_GROUP,
    VAL_HEADS_PER_GROUP,
    load_packed_codebooks,
    normalize_layout_bit,
    resolve_M,
    resolve_channel_groups,
    resolve_decode_mode,
    resolve_packed_codebook_path,
)
from meltkv.config import MeltKVConfig, load_config
from meltkv.eval import get_evaluator
from meltkv.models import get_model_hooks
from meltkv.timer import Timer, tprint


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    assert torch.cuda.is_available(), "CUDA is required"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="MeltKV evaluation")
    p.add_argument(
        "-f",
        "--file",
        type=str,
        required=True,
        help="Config json under configs/ (e.g. llama-3.1-8b.json)",
    )
    p.add_argument("-d", "--dataset", type=str, required=True, help="Dataset name")
    p.add_argument(
        "-M",
        type=int,
        default=None,
        help="PQ subspaces (2bit→32, 1bit→16); usually omit",
    )
    p.add_argument("--nbits", type=int, default=None, help="Value cache dtype bits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--half", action="store_true", help="Use float16 weights")
    p.add_argument("--breakdown", action="store_true")
    p.add_argument(
        "-p",
        "--pipeline",
        nargs="+",
        choices=["baseline", "evaluation"],
        default=["evaluation"],
    )
    p.add_argument(
        "--layout",
        choices=["mid", "nomid"],
        default="mid",
        help="Key tiers: mid=low+mid+high (6/8/10), nomid=low+high (6/10)",
    )
    p.add_argument(
        "--bit-setting",
        choices=["1bit", "2bit", "nomid"],
        default="2bit",
        help="Density: 1bit→M=16, 2bit→M=32. Legacy 'nomid' = --layout nomid --bit-setting 2bit",
    )
    p.add_argument(
        "--codebook",
        type=str,
        default=None,
        help="Path to packed codebook .pt",
    )
    p.add_argument("--model-path", type=str, default=None, help="Override HF model path")
    p.add_argument("--datasets-root", type=str, default=None, help="Override datasets root")
    p.add_argument(
        "--no-distort-recent",
        action="store_true",
        help="Do not reconstruct quantized KV during prefill",
    )
    p.add_argument(
        "--decode-mode",
        choices=["off", "auto", "multi", "nomid"],
        default="off",
        help=(
            "Fused CUDA decode: off | auto(from layout×bit) | "
            "multi(low+mid+high) | nomid(low+high)"
        ),
    )
    p.add_argument(
        "--decode-kernel",
        action="store_true",
        help="Alias for --decode-mode auto",
    )
    p.add_argument(
        "--bindings",
        type=str,
        default=None,
        help="Path to bindings*.so (multi or nomid)",
    )
    p.add_argument(
        "--max-residual-length",
        type=int,
        default=512,
        help="FP16 residual window before flushing into packed codes",
    )
    p.add_argument("--prefill-length", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="LongBench: first N samples; N<=0 means full split",
    )
    p.add_argument(
        "--quant-rope",
        choices=["auto", "pre", "post"],
        default="auto",
        help="KV quant relative to RoPE. auto: post if fused decode else pre",
    )
    return p.parse_args()


def main():
    args = parse_args()
    Timer("").start()

    layout, bit_setting = normalize_layout_bit(
        layout=args.layout,
        bit_setting=args.bit_setting,
    )

    decode_mode = args.decode_mode
    if args.decode_kernel and decode_mode == "off":
        decode_mode = "auto"
    decode_mode = resolve_decode_mode(layout, bit_setting, decode_mode)

    config = MeltKVConfig()
    config.device = "cuda"
    config.root = ROOT
    config.config_root = ROOT / "configs"
    config += load_config(config.config_root / "default.json")
    config += load_config(config.config_root / args.file)

    config.layout = layout
    config.bit_setting = bit_setting
    config.M = resolve_M(bit_setting, args.M)
    if args.nbits is not None:
        config.nbits = args.nbits
    config.dataset = args.dataset
    config.pipeline = args.pipeline
    config.seed = args.seed
    config.half = args.half
    config.breakdown = args.breakdown
    config.distort_recent = not args.no_distort_recent
    config.decode_mode = decode_mode
    config.use_decode_kernel = decode_mode != "off"
    config.bindings_path = args.bindings
    config.max_residual_length = int(args.max_residual_length)
    config.prefill_length = int(args.prefill_length)
    config.max_new_tokens = args.max_new_tokens
    config.num_samples = int(args.num_samples)
    if args.quant_rope == "auto":
        config.quant_rope = "post" if decode_mode != "off" else "pre"
    else:
        config.quant_rope = args.quant_rope
    config.scalar_t = torch.float16 if config.half else torch.float32
    config.cache_dtype = nbits_to_dtype(config.nbits)

    if args.model_path:
        config.model_path = pathlib.Path(args.model_path)
    else:
        folder = pathlib.Path(config.folder)
        config.model_path = folder if folder.is_absolute() else (ROOT / "models" / folder)

    if args.datasets_root:
        config.datasets_root = pathlib.Path(args.datasets_root)
    else:
        config.datasets_root = ROOT / "datasets"

    seed_everything(config.seed)

    config.model_config = AutoConfig.from_pretrained(config.model_path)
    if config.model_config.model_type != "llama":
        raise ValueError("This release supports LLaMA family models only.")
    config.context = get_model_hooks(config.model_config.model_type)

    key_hpg, val_hpg = KEY_HEADS_PER_GROUP, VAL_HEADS_PER_GROUP
    config.key_heads_per_group = key_hpg
    config.val_heads_per_group = val_hpg

    tprint(f"Loading model from {config.model_path}")
    tprint(
        f"layout={layout} bit={bit_setting} M={config.M} d={config.d} "
        f"decode_mode={decode_mode} quant_rope={config.quant_rope}"
    )
    with config.context.init_context:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            attn_implementation="sdpa",
        ).to(config.device)
        tokenizer = AutoTokenizer.from_pretrained(config.model_path)
        if config.half:
            model = model.half()

    if "baseline" in config.pipeline:
        tprint("Baseline")
        evaluator = get_evaluator(config.dataset)
        with config.context.baseline_context:
            score = evaluator(model, tokenizer, **config.to_dict())
        tprint(f"Baseline score: {score}")

    if "evaluation" not in config.pipeline:
        tprint("Exit")
        return

    L = config.model_config.num_hidden_layers
    H_kv = config.model_config.num_key_value_heads
    device = config.device

    high_groups, mid_groups, low_groups = resolve_channel_groups(layout, config.M)
    tier_name = "low+high" if layout == "nomid" else "low+mid+high"

    codebook_path = resolve_packed_codebook_path(
        layout,
        bit_setting,
        codebook_path=args.codebook,
        codebook_dir=ROOT / "codebooks",
    )
    tprint(f"Loading packed codebooks: {codebook_path}")
    tprint(
        f"tiers={tier_name} high={len(high_groups)} mid={len(mid_groups)} "
        f"low={len(low_groups)}"
    )
    k_high, k_mid, k_low, v_all, cb_meta = load_packed_codebooks(
        codebook_path,
        device,
        high_groups,
        mid_groups,
        low_groups,
        num_layers=L,
    )
    if cb_meta.get("M") is not None and int(cb_meta["M"]) != int(config.M):
        raise ValueError(
            f"Config M={config.M} does not match packed codebook M={cb_meta['M']}."
        )
    if cb_meta.get("key_heads_per_group") is not None:
        key_hpg = int(cb_meta["key_heads_per_group"])
    if cb_meta.get("val_heads_per_group") is not None:
        val_hpg = int(cb_meta["val_heads_per_group"])
    config.key_heads_per_group = key_hpg
    config.val_heads_per_group = val_hpg
    tprint(f"key_hpg={key_hpg} val_hpg={val_hpg}")
    if H_kv % key_hpg != 0 or H_kv % val_hpg != 0:
        raise ValueError(
            f"num_key_value_heads={H_kv} must be divisible by "
            f"key_hpg={key_hpg} and val_hpg={val_hpg}."
        )
    if len(k_high) != H_kv // key_hpg:
        raise ValueError(
            f"Packed key groups={len(k_high)} != H_kv/key_hpg={H_kv // key_hpg}"
        )
    if len(v_all) != H_kv // val_hpg:
        raise ValueError(
            f"Packed value groups={len(v_all)} != H_kv/val_hpg={H_kv // val_hpg}"
        )

    if decode_mode == "multi" and config.M != 32:
        raise ValueError("Fused --decode-mode multi currently requires M=32 (2bit).")
    if decode_mode == "nomid" and config.M not in (16, 32):
        raise ValueError("Fused --decode-mode nomid supports M=16 or M=32.")

    MeltKVCache.clear_instance()
    cache = MeltKVCache(
        bs=1,
        num_key_value_heads=H_kv,
        nh=config.model_config.num_attention_heads,
        M=config.M,
        layer_num=L,
        dtype=config.cache_dtype,
        nbits=config.nbits,
        d=config.d,
        scalar_t=config.scalar_t,
        device=device,
        max_residual_length=config.max_residual_length,
        bindings_path=config.bindings_path,
        enable_kernel=decode_mode != "off",
        decode_mode=decode_mode,
    )
    cache.set_tiered_codebooks(
        k_high,
        k_mid,
        k_low,
        v_all,
        heads_per_group=key_hpg,
        M=config.M,
        high_groups=high_groups,
        mid_groups=mid_groups,
        low_groups=low_groups,
        key_heads_per_group=key_hpg,
        val_heads_per_group=val_hpg,
    )

    evaluator = get_evaluator(config.dataset)
    torch.cuda.empty_cache()

    with config.context.evaluation_context:
        score = evaluator(
            model,
            tokenizer,
            cache_clear_func=cache.init_cache,
            **config.to_dict(),
        )

    tprint(f"Score: {score}")
    tprint("Exit")


if __name__ == "__main__":
    main()
