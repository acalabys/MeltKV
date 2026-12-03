"""Loader for MeltKV fused flash-decoding CUDA bindings."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch


KERNELS_DIR = Path(__file__).resolve().parent.parent / "kernels"
DEFAULT_MULTI_SO = KERNELS_DIR / "bindings.cpython-312-x86_64-linux-gnu.so"
DEFAULT_NOMID_SO = KERNELS_DIR / "nomid" / "bindings.cpython-312-x86_64-linux-gnu.so"

# multi (low+mid+high) and nomid (low+high) centroid widths
C6, C8, C10 = 64, 256, 1024


def l2Ns(length: int) -> int:
    """Heuristic split count used by the compiled kernel specializations.

    Shipped multi/nomid bindings start at Ns=2 (no Ns=1 specialization).
    """
    if length > 2048:
        return 32
    if length > 256:
        return 16
    if length > 128:
        return 4
    # Ns>=2 always — matches compiled flash_decoding_* symbols.
    return 2


def scalar_type_to_str(scalar_t) -> str:
    if scalar_t == torch.float32:
        return "f32"
    if scalar_t == torch.float16:
        return "f16"
    raise ValueError(f"Unsupported scalar type: {scalar_t}")


def resolve_bindings_path(
    explicit: Optional[str | Path] = None,
    *,
    mode: str = "multi",
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"CUDA bindings not found: {path}")
        return path

    if mode == "nomid":
        candidates = [
            DEFAULT_NOMID_SO,
            *sorted((KERNELS_DIR / "nomid").glob("bindings.cpython-*.so")),
            *sorted((KERNELS_DIR / "nomid").glob("bindings*.so")),
        ]
    else:
        candidates = [
            DEFAULT_MULTI_SO,
            *sorted(KERNELS_DIR.glob("bindings*.so")),
        ]

    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No {mode} bindings*.so under {KERNELS_DIR}. "
        "See kernels/README.md for build instructions."
    )


def load_bindings_module(
    bindings_path: Optional[str | Path] = None,
    *,
    mode: str = "multi",
):
    import sys

    path = resolve_bindings_path(bindings_path, mode=mode)
    # Prebuilt .so exports PyInit_bindings, so the import name must be exactly
    # "bindings" (same as private KernelRegistry). Reload if path changes.
    mod_name = "bindings"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if existing_path and Path(existing_path).resolve() == path.resolve():
            return existing, path
        del sys.modules[mod_name]

    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load bindings from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module, path


class KernelRegistry:
    """Cache compiled flash-decoding entry points."""

    def __init__(
        self,
        *,
        M: int,
        d: int = 128,
        nh: int = 32,
        scalar_t=torch.float16,
        bindings_path: Optional[str | Path] = None,
        mode: str = "multi",
    ):
        if mode not in ("multi", "nomid"):
            raise ValueError("mode must be 'multi' or 'nomid'")
        if M not in (16, 32, 64):
            raise ValueError(f"Unsupported M={M}")
        self.mode = mode
        self.M = int(M)
        self.d = int(d)
        self.nh = int(nh)
        self.scalar_t = scalar_t
        self.bindings, self.bindings_path = load_bindings_module(
            bindings_path, mode=mode
        )
        self._kernels: Dict[Tuple[str, int, int], Callable] = {}
        self._partial_out: Dict[Tuple[int, int], torch.Tensor] = {}
        self._partial_lse: Dict[Tuple[int, int], torch.Tensor] = {}

    def get_multi(
        self,
        *,
        quantized_len: int,
        nh: Optional[int] = None,
        bs: int = 1,
    ) -> Callable:
        if self.mode != "multi":
            raise RuntimeError("get_multi requires KernelRegistry(mode='multi')")
        nh = int(self.nh if nh is None else nh)
        Ns = l2Ns(max(int(quantized_len), 1))
        key = ("multi", Ns, nh)
        if key not in self._kernels:
            self._kernels[key] = self._build_multi(Ns=Ns, nh=nh, bs=bs)
        return self._kernels[key]

    def get_nomid(
        self,
        *,
        quantized_len: int,
        nh: Optional[int] = None,
        bs: int = 1,
        layer_idx: int = 0,
    ) -> Callable:
        """
        Match private get_kernel_multi_nomid:
          flash_decoding_allocated_buffer_{f16}u8_Ns{Ns}Lt{d}d{d}M{M}C64C1024
        Closure extracts codebooks as k_low[0][layer_idx] unless caller already
        passes dense [M,C,dsub] tensors (then wrap is bypassed via raw func).
        """
        if self.mode != "nomid":
            raise RuntimeError("get_nomid requires KernelRegistry(mode='nomid')")
        nh = int(self.nh if nh is None else nh)
        layer_idx = int(layer_idx)
        Ns = l2Ns(max(int(quantized_len), 1))
        # layer_idx is closed over when caller passes [hg][layer] lists
        key = ("nomid", Ns, nh, layer_idx)
        if key not in self._kernels:
            self._kernels[key] = self._build_nomid(
                Ns=Ns, nh=nh, bs=bs, layer_idx=layer_idx
            )
        return self._kernels[key]

    # Alias used by private-style call sites.
    def get_kernel_multi_nomid(self, l=4096, layer_idx=None, nh=None, bs=1):
        return self.get_nomid(
            quantized_len=l,
            nh=nh,
            bs=bs,
            layer_idx=0 if layer_idx is None else int(layer_idx),
        )

    def _partials(self, *, Ns: int, nh: int, bs: int):
        key = (Ns, nh)
        if key not in self._partial_out:
            self._partial_out[key] = torch.empty(
                bs, nh, Ns + 1, self.d, dtype=self.scalar_t, device="cuda"
            )
            self._partial_lse[key] = torch.empty(
                bs, nh, Ns + 1, dtype=self.scalar_t, device="cuda"
            )
        return self._partial_out[key], self._partial_lse[key]

    def _build_multi(self, *, Ns: int, nh: int, bs: int) -> Callable:
        scalar_str = scalar_type_to_str(self.scalar_t)
        fname = (
            f"flash_decoding_allocated_buffer_multi_{scalar_str}u16_"
            f"Ns{Ns}Lt{self.d}d{self.d}M{self.M}C{C6}C{C8}C{C10}"
        )
        func = self._resolve(fname)
        partial_out, partial_lse = self._partials(Ns=Ns, nh=nh, bs=bs)

        def flash_decoding_multi(
            query,
            key_codes,
            key_codes_mid,
            value_codes,
            key_cents6,
            key_cents8,
            key_cents10,
            value_cents,
            key_residuals,
            value_residuals,
            r,
        ):
            return func(
                query,
                key_codes,
                key_codes_mid,
                value_codes,
                key_cents6,
                key_cents8,
                key_cents10,
                value_cents,
                key_residuals,
                value_residuals,
                int(r),
                partial_out,
                partial_lse,
            )

        return flash_decoding_multi

    def _build_nomid(self, *, Ns: int, nh: int, bs: int, layer_idx: int) -> Callable:
        scalar_str = scalar_type_to_str(self.scalar_t)
        # Private name uses u8 tag even though key codes are uint16 packed.
        fname = (
            f"flash_decoding_allocated_buffer_{scalar_str}u8_"
            f"Ns{Ns}Lt{self.d}d{self.d}M{self.M}C{C6}C{C10}"
        )
        func = self._resolve(fname)
        partial_out, partial_lse = self._partials(Ns=Ns, nh=nh, bs=bs)

        def flash_decoding_nomid(
            query,
            key_codes,  # packed uint16 [B,H,T,M/2]
            value_codes,  # uint8 [B,H,T,M]
            key_cents_low,
            key_cents_high,
            value_cents,
            key_residuals,
            value_residuals,
            r,
        ):
            # Accept either dense [M,C,dsub] or private-style [hg][layer] lists.
            if isinstance(key_cents_low, list):
                key_cents_low = key_cents_low[0][layer_idx]
            if isinstance(key_cents_high, list):
                key_cents_high = key_cents_high[0][layer_idx]
            if isinstance(value_cents, list):
                value_cents = value_cents[0][layer_idx]

            key_cents_low = key_cents_low.to(dtype=torch.float16, device="cuda").contiguous()
            key_cents_high = key_cents_high.to(dtype=torch.float16, device="cuda").contiguous()
            value_cents = value_cents.to(dtype=torch.float16, device="cuda").contiguous()

            return func(
                query,
                key_codes,
                value_codes,
                key_cents_low,
                key_cents_high,
                value_cents,
                key_residuals,
                value_residuals,
                int(r),
                partial_out,
                partial_lse,
            )

        return flash_decoding_nomid

    def _resolve(self, fname: str):
        try:
            return getattr(self.bindings, fname)
        except AttributeError as exc:
            available = [n for n in dir(self.bindings) if n.startswith("flash_decoding")]
            raise AttributeError(
                f"{fname} not found in {self.bindings_path}. "
                f"Available sample: {available[:8]}"
            ) from exc
