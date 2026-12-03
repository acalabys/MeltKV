from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch

DEFAULT_CODEBOOK_DIR = Path(__file__).resolve().parent.parent / "codebooks"

# Compression density → subspace count M (head_dim / M = dsub).
BIT_SETTING_TO_M = {"1bit": 16, "2bit": 32}

# layout × bit → default fused decode mode ("off" = dequant/SDPA or pre-RoPE).
LAYOUT_BIT_TO_DECODE = {
    ("mid", "2bit"): "multi",   # low+mid+high, M=32 fused
    ("mid", "1bit"): "off",     # low+mid+high, M=16 (no multi .so yet)
    ("nomid", "2bit"): "nomid",  # low+high, M=32 fused
    ("nomid", "1bit"): "nomid",  # low+high, M=16 fused
}

KEY_HEADS_PER_GROUP = 2
VAL_HEADS_PER_GROUP = 8


def default_channel_groups(M: int) -> Tuple[List[int], List[int], List[int]]:
    """3-tier low/mid/high (6/8/10) — layout=mid."""
    if M == 32:
        high = [12, 13, 14, 15, 28, 29, 30, 31]
        mid = [4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25, 26, 27]
        low = [0, 1, 2, 3, 16, 17, 18, 19]
    elif M == 16:
        high = [6, 7, 14, 15]
        mid = [2, 3, 4, 5, 10, 11, 12, 13]
        low = [0, 1, 8, 9]
    else:
        raise ValueError(f"Unsupported M={M}; expected 16 or 32")
    return high, mid, low


def nomid_channel_groups(M: int = 32) -> Tuple[List[int], List[int], List[int]]:
    """2-tier low/high (6/10), mid removed — layout=nomid."""
    if M == 32:
        low = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]
        high = [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]
        mid: List[int] = []
    elif M == 16:
        low = [0, 1, 2, 3, 8, 9, 10, 11]
        high = [4, 5, 6, 7, 12, 13, 14, 15]
        mid = []
    else:
        raise ValueError(f"Unsupported nomid M={M}; expected 16 or 32")
    return high, mid, low


def normalize_layout_bit(
    *,
    layout: Optional[str],
    bit_setting: str,
) -> Tuple[str, str]:
    """
    Accept new CLI (--layout mid|nomid, --bit-setting 1bit|2bit) and
    legacy `--bit-setting nomid` (= layout=nomid, bit=2bit).
    """
    if bit_setting == "nomid":
        # Legacy alias overrides layout.
        return "nomid", "2bit"
    if bit_setting not in BIT_SETTING_TO_M:
        raise ValueError("bit_setting must be '1bit', '2bit', or legacy 'nomid'")
    layout = layout or "mid"
    if layout not in ("mid", "nomid"):
        raise ValueError("layout must be 'mid' or 'nomid'")
    return layout, bit_setting


def resolve_M(bit_setting: str, M: Optional[int] = None) -> int:
    expected = BIT_SETTING_TO_M[bit_setting]
    if M is None:
        return expected
    if int(M) != expected:
        raise ValueError(
            f"-M {M} is incompatible with --bit-setting {bit_setting}. "
            f"Use -M {expected}."
        )
    return expected


def resolve_channel_groups(
    layout: str, M: int
) -> Tuple[List[int], List[int], List[int]]:
    if layout == "nomid":
        return nomid_channel_groups(M)
    if layout == "mid":
        return default_channel_groups(M)
    raise ValueError(f"Unknown layout={layout}")


# HF model_type / config model_name → codebook filename prefix
MODEL_CODEBOOK_PREFIX = {
    "llama": "llama3",
    "llama-3.1-8b": "llama3",
    "llama-3-instruct": "llama3instruct",
    "qwen2": "qwen25",
    "qwen2.5-7b": "qwen25",
    "mistral": "mistral",
    "mistral-7b": "mistral",
    "granite": "granite",
    "granite-3.0-8b": "granite",
}


def default_codebook_name(
    layout: str,
    bit_setting: str,
    model_key: Optional[str] = None,
) -> str:
    prefix = "llama3"
    if model_key:
        prefix = MODEL_CODEBOOK_PREFIX.get(model_key, model_key)
    if layout == "mid":
        return f"{prefix}_{bit_setting}.pt"
    if bit_setting == "2bit":
        return f"{prefix}_nomid.pt"
    return f"{prefix}_nomid_{bit_setting}.pt"


def resolve_packed_codebook_path(
    layout: str,
    bit_setting: str,
    codebook_path: Optional[Union[str, Path]] = None,
    codebook_dir: Optional[Union[str, Path]] = None,
    model_key: Optional[str] = None,
) -> Path:
    if codebook_path is not None:
        path = Path(codebook_path)
    else:
        root = Path(codebook_dir) if codebook_dir is not None else DEFAULT_CODEBOOK_DIR
        path = root / default_codebook_name(layout, bit_setting, model_key=model_key)
    if not path.is_file():
        raise FileNotFoundError(
            f"Packed codebook not found: {path}. "
            "Pass --codebook or place files under codebooks/ "
            "(llama3_*, qwen25_*, mistral_*, granite_*)."
        )
    return path


def resolve_decode_mode(
    layout: str,
    bit_setting: str,
    decode_mode: str,
) -> str:
    """Map off|auto|multi|nomid → concrete fused mode or off."""
    if decode_mode == "auto":
        decode_mode = LAYOUT_BIT_TO_DECODE[(layout, bit_setting)]
    if decode_mode == "off":
        return "off"
    if decode_mode == "multi":
        if layout != "mid":
            raise ValueError("--decode-mode multi requires --layout mid (low+mid+high).")
        if bit_setting != "2bit":
            raise ValueError(
                "--decode-mode multi currently supports M=32 / 2bit only "
                "(no multi M=16 binding)."
            )
        return "multi"
    if decode_mode == "nomid":
        if layout != "nomid":
            raise ValueError("--decode-mode nomid requires --layout nomid (low+high).")
        return "nomid"
    raise ValueError(f"Unknown decode_mode={decode_mode}")


def _to_device(t: torch.Tensor, device) -> torch.Tensor:
    return t.to(device, non_blocking=True).contiguous()


def load_packed_codebooks(
    codebook_path: Union[str, Path],
    device,
    high_groups: Sequence[int],
    mid_groups: Sequence[int],
    low_groups: Sequence[int],
    num_layers: Optional[int] = None,
):
    path = Path(codebook_path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or blob.get("format") != "meltkv_codebook_v1":
        raise ValueError(f"Unsupported codebook format in {path}")

    key, value = blob["key"], blob["value"]
    L_pack, Gk = key["high"].shape[:2]
    L = L_pack if num_layers is None else num_layers
    if L > L_pack:
        raise ValueError(f"Requested {L} layers but packed file has {L_pack}")

    for tier, n_expected in (
        ("high", len(high_groups)),
        ("mid", len(mid_groups)),
        ("low", len(low_groups)),
    ):
        if n_expected == 0:
            continue
        n_got = key[tier].shape[2]
        if n_got != n_expected:
            raise ValueError(
                f"Packed key[{tier}] has {n_got} channel groups, expected {n_expected}"
            )

    Gv = value.shape[1]
    k_high = [[] for _ in range(Gk)]
    k_mid = [[] for _ in range(Gk)]
    k_low = [[] for _ in range(Gk)]
    v_all = [[] for _ in range(Gv)]

    empty_mid = len(mid_groups) == 0
    for hg in range(Gk):
        for layer in range(L):
            k_high[hg].append(_to_device(key["high"][layer, hg], device))
            k_low[hg].append(_to_device(key["low"][layer, hg], device))
            if empty_mid:
                k_mid[hg].append(key["high"][layer, hg][:0].to(device).contiguous())
            else:
                k_mid[hg].append(_to_device(key["mid"][layer, hg], device))

    for hg in range(Gv):
        for layer in range(L):
            v_all[hg].append(_to_device(value[layer, hg], device))

    meta = {
        "path": str(path),
        "bit_setting": blob.get("bit_setting"),
        "layout": blob.get("layout"),
        "M": blob.get("M"),
        "nbits": blob.get("nbits"),
        "num_layers": L,
        "key_heads_per_group": blob.get("key_heads_per_group"),
        "val_heads_per_group": blob.get("val_heads_per_group"),
    }
    return k_high, k_mid, k_low, v_all, meta
