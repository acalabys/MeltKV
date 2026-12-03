from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from pykeops.torch import LazyTensor

from .kernels import C10, C6, C8, KernelRegistry
from .singleton import Singleton


def densify_centroids(
    C_sparse: torch.Tensor,
    groups: Sequence[int],
    *,
    M: int,
    n_centroids: int,
    dsub: int,
    device,
    dtype,
) -> torch.Tensor:
    """Scatter sparse [G, K, dsub] centroids into dense [M, K, dsub] for the CUDA kernel."""
    out = torch.zeros(M, n_centroids, dsub, device=device, dtype=dtype)
    if len(groups) == 0:
        return out
    idx = torch.as_tensor(list(groups), device=device, dtype=torch.long)
    out.index_copy_(0, idx, C_sparse.to(device=device, dtype=dtype).contiguous())
    return out


def densify_key_codes(
    key_codes_highlow: torch.Tensor,
    key_codes_mid: torch.Tensor,
    high_groups: Sequence[int],
    mid_groups: Sequence[int],
    low_groups: Sequence[int],
    M: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Expand packed sparse codes to dense [B, H, N, M] layout expected by Kernel.cuh.

    Public cache packs high_groups[i] and low_groups[i] into the same uint16.
    The fused kernel stores one uint16 slot per subspace m.
    """
    if len(high_groups) != len(low_groups):
        raise ValueError("high_groups and low_groups must have equal length for packing")
    B, H, N, _ = key_codes_highlow.shape
    device = key_codes_highlow.device
    dense_hl = torch.zeros(B, H, N, M, device=device, dtype=torch.uint16)
    dense_mid = torch.zeros(B, H, N, M, device=device, dtype=torch.uint8)

    packed = key_codes_highlow.to(torch.int32)
    for i, (mh, ml) in enumerate(zip(high_groups, low_groups)):
        p = packed[..., i]
        dense_hl[..., mh] = (p & ~0x3F).to(torch.uint16)
        dense_hl[..., ml] = (p & 0x3F).to(torch.uint16)

    for i, mm in enumerate(mid_groups):
        dense_mid[..., mm] = key_codes_mid[..., i]

    return dense_hl.contiguous(), dense_mid.contiguous()


class MeltKVCache(metaclass=Singleton):
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def has_instance(cls):
        return cls in Singleton._instances or cls._instance is not None

    @classmethod
    def clear_instance(cls):
        cls._instance = None
        Singleton._instances.pop(cls, None)

    def __init__(
        self,
        *,
        bs,
        nh,
        num_key_value_heads,
        M,
        layer_num,
        dtype=torch.uint8,
        nbits=8,
        d=128,
        scalar_t=torch.float32,
        device=None,
        max_residual_length: int = 512,
        bindings_path=None,
        enable_kernel: bool = True,
        decode_mode: str = "multi",
    ):
        self.bs = bs
        self.nh = nh
        self.num_key_value_heads = num_key_value_heads
        self.M = M
        self.layer_num = layer_num
        self.dtype = dtype
        self.nbits = nbits
        self.d = d
        self.scalar_t = scalar_t
        self.device = device or "cuda"
        self.max_residual_length = int(max_residual_length)
        self.enable_kernel = bool(enable_kernel)
        self.bindings_path = bindings_path
        if decode_mode not in ("off", "multi", "nomid"):
            raise ValueError("decode_mode must be 'off', 'multi', or 'nomid'")
        self.decode_mode = decode_mode

        self.key_heads_per_group = 2
        self.val_heads_per_group = 8
        self.heads_per_group = 2

        self.k_high = None
        self.k_mid = None
        self.k_low = None
        self.v_all = None
        self.high_groups: List[int] = []
        self.mid_groups: List[int] = []
        self.low_groups: List[int] = []

        self.registry: Optional[KernelRegistry] = None
        if self.enable_kernel:
            if decode_mode not in ("multi", "nomid"):
                raise ValueError("enable_kernel=True requires decode_mode 'multi' or 'nomid'")
            self.registry = KernelRegistry(
                M=M,
                d=d,
                nh=nh,
                scalar_t=scalar_t if scalar_t == torch.float16 else torch.float16,
                bindings_path=bindings_path,
                mode=decode_mode,
            )

        self.init_cache()

    def init_cache(self):
        self.key_cache_highlow = [None for _ in range(self.layer_num)]
        self.key_cache_mid = [None for _ in range(self.layer_num)]
        self.value_cache = [None for _ in range(self.layer_num)]
        self.seen_tokens = [0 for _ in range(self.layer_num)]
        self.residualed_tokens = [0 for _ in range(self.layer_num)]
        self.key_residual_cache = [
            torch.zeros(
                (self.bs, self.num_key_value_heads, self.max_residual_length, self.d),
                dtype=self.scalar_t,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]
        self.value_residual_cache = [
            torch.zeros(
                (self.bs, self.num_key_value_heads, self.max_residual_length, self.d),
                dtype=self.scalar_t,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]
        # Pre-RoPE LongBench path: store already-RoPE'd reconstructed KV for decode.
        self.key_cache_dequantized = [
            torch.zeros(
                (self.bs, self.num_key_value_heads, 0, self.d),
                dtype=self.scalar_t,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]
        self.value_cache_dequantized = [
            torch.zeros(
                (self.bs, self.num_key_value_heads, 0, self.d),
                dtype=self.scalar_t,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]

    def cat_codes_dequantized(self, key_states, value_states, layer_idx):
        if self.key_cache_dequantized[layer_idx] is None:
            self.key_cache_dequantized[layer_idx] = key_states.new_empty(
                (key_states.size(0), key_states.size(1), 0, key_states.size(3))
            )
        if self.value_cache_dequantized[layer_idx] is None:
            self.value_cache_dequantized[layer_idx] = value_states.new_empty(
                (value_states.size(0), value_states.size(1), 0, value_states.size(3))
            )
        self.key_cache_dequantized[layer_idx] = torch.cat(
            [self.key_cache_dequantized[layer_idx], key_states], dim=2
        )
        self.value_cache_dequantized[layer_idx] = torch.cat(
            [self.value_cache_dequantized[layer_idx], value_states], dim=2
        )
        self.seen_tokens[layer_idx] = int(self.key_cache_dequantized[layer_idx].size(2))
        self.residualed_tokens[layer_idx] = 0

    def set_tiered_codebooks(
        self,
        k_high,
        k_mid,
        k_low,
        v_all,
        heads_per_group,
        M,
        high_groups: Optional[Sequence[int]] = None,
        mid_groups: Optional[Sequence[int]] = None,
        low_groups: Optional[Sequence[int]] = None,
        key_heads_per_group=None,
        val_heads_per_group=None,
        **kwargs,
    ):
        if high_groups is None or low_groups is None:
            raise ValueError("high_groups and low_groups are required.")
        if mid_groups is None:
            mid_groups = []
        if len(high_groups) != len(low_groups):
            raise ValueError(
                f"high/low group lengths must match for packing "
                f"({len(high_groups)} vs {len(low_groups)})"
            )

        self.M = M
        self.key_heads_per_group = int(
            key_heads_per_group if key_heads_per_group is not None else heads_per_group
        )
        self.val_heads_per_group = int(
            val_heads_per_group if val_heads_per_group is not None else 8
        )
        self.heads_per_group = self.key_heads_per_group
        self.high_groups = list(high_groups)
        self.mid_groups = list(mid_groups)
        self.low_groups = list(low_groups)

        # nomid private path expects dense [M,C,dsub] tables so Interface.cu can
        # index_select absolute m, and so decoding_mixed_nomid can pass lists
        # through get_kernel_multi_nomid exactly like the original code.
        if len(self.mid_groups) == 0 and self.decode_mode == "nomid":
            dsub = self.d // self.M
            device = self.device
            dtype = torch.float16
            dens_high, dens_low = [], []
            for hg in range(len(k_high)):
                dens_high.append([])
                dens_low.append([])
                for layer in range(len(k_high[hg])):
                    dens_high[hg].append(
                        densify_centroids(
                            k_high[hg][layer],
                            self.high_groups,
                            M=self.M,
                            n_centroids=C10,
                            dsub=dsub,
                            device=device,
                            dtype=dtype,
                        )
                    )
                    dens_low[hg].append(
                        densify_centroids(
                            k_low[hg][layer],
                            self.low_groups,
                            M=self.M,
                            n_centroids=C6,
                            dsub=dsub,
                            device=device,
                            dtype=dtype,
                        )
                    )
            self.k_high = dens_high
            self.k_low = dens_low
            self.k_mid = k_mid
            self.v_all = v_all
        else:
            self.k_high = k_high
            self.k_mid = k_mid
            self.k_low = k_low
            self.v_all = v_all

    @staticmethod
    def encode_tier_subset(X, C_full, groups, *, target_dtype=torch.uint8):
        B, H, N, D = X.shape
        idx = torch.tensor(groups, device=X.device, dtype=torch.long)
        G = idx.numel()
        if G == 0:
            return torch.zeros(B, H, N, 0, device=X.device, dtype=target_dtype)

        d_m = C_full.size(-1)
        M_total = D // d_m
        Xg = X.view(B, H, N, M_total, d_m).index_select(3, idx)

        if C_full.dim() == 3:
            Cg = C_full if C_full.size(0) == G else C_full.index_select(0, idx)
            Cg = Cg.unsqueeze(0).expand(H, -1, -1, -1)
        else:
            Cg = C_full if C_full.size(1) == G else C_full.index_select(1, idx)

        Xflat = Xg.permute(0, 1, 3, 2, 4).reshape(B * H * G, N, d_m).contiguous().float()
        Cflat = Cg.reshape(H * G, -1, d_m).repeat(B, 1, 1).contiguous().float()

        x_i = LazyTensor(Xflat[:, :, None, :])
        c_j = LazyTensor(Cflat[:, None, :, :])
        indices = ((x_i - c_j) ** 2).sum(-1).argmin(dim=2)
        return indices.view(B, H, G, N).permute(0, 1, 3, 2).contiguous().to(target_dtype)

    @staticmethod
    def decode_tier_subset(codes_g, C_full, groups, out_dtype=None, M_total=None, D_total=None):
        B, H, N, G = codes_g.shape
        device = codes_g.device
        idx = torch.tensor(groups, device=device, dtype=torch.long)
        d_m = C_full.size(-1)

        if idx.numel() == 0:
            if M_total is None:
                M_total = 0 if D_total is None else D_total // d_m
            dtype = out_dtype or torch.float16
            return torch.zeros(B, H, N, M_total * d_m, device=device, dtype=dtype)

        if D_total is not None:
            M_total = D_total // d_m
        elif M_total is None:
            M_total = int(idx.max().item()) + 1

        if C_full.dim() == 3:
            Cg = C_full if C_full.size(0) == G else C_full.index_select(0, idx)
            Cg = Cg.unsqueeze(0).expand(H, -1, -1, -1)
        else:
            Cg = C_full if C_full.size(1) == G else C_full.index_select(1, idx)

        codes = codes_g.long().unsqueeze(-1).expand(-1, -1, -1, -1, d_m)
        C_exp = Cg.unsqueeze(0).unsqueeze(2).expand(B, H, N, -1, -1, -1)
        gathered = torch.gather(C_exp, 4, codes.unsqueeze(-2)).squeeze(4)

        dtype = gathered.dtype if out_dtype is None else out_dtype
        Xfull = torch.zeros(B, H, N, M_total, d_m, device=device, dtype=dtype)
        Xfull.index_copy_(3, idx, gathered.to(dtype))
        return Xfull.view(B, H, N, M_total * d_m)

    def store_prefill_codes(self, layer_idx, key_codes_highlow, key_codes_mid, value_codes):
        self.key_cache_highlow[layer_idx] = key_codes_highlow
        self.key_cache_mid[layer_idx] = key_codes_mid
        self.value_cache[layer_idx] = value_codes
        self.seen_tokens[layer_idx] = key_codes_highlow.size(2)
        self.residualed_tokens[layer_idx] = 0

    def append_codes(self, layer_idx, key_codes_highlow, key_codes_mid, value_codes):
        if self.key_cache_highlow[layer_idx] is None:
            self.store_prefill_codes(layer_idx, key_codes_highlow, key_codes_mid, value_codes)
            return
        self.key_cache_highlow[layer_idx] = torch.cat(
            [self.key_cache_highlow[layer_idx], key_codes_highlow], dim=2
        )
        if key_codes_mid is not None and key_codes_mid.numel() > 0:
            if self.key_cache_mid[layer_idx] is None or self.key_cache_mid[layer_idx].numel() == 0:
                self.key_cache_mid[layer_idx] = key_codes_mid
            else:
                self.key_cache_mid[layer_idx] = torch.cat(
                    [self.key_cache_mid[layer_idx], key_codes_mid], dim=2
                )
        self.value_cache[layer_idx] = torch.cat(
            [self.value_cache[layer_idx], value_codes], dim=2
        )
        self.seen_tokens[layer_idx] = self.key_cache_highlow[layer_idx].size(2)

    def _encode_kv_chunk(self, key_states, value_states, layer_idx):
        """Encode a KV chunk into sparse packed codes (same layout as quantize())."""
        B, H, Tk, D = key_states.shape
        assert D % self.M == 0
        key_hpg = self.key_heads_per_group
        val_hpg = self.val_heads_per_group
        num_groups_k = H // key_hpg
        num_groups_v = H // val_hpg

        key_codes_highlow_list = []
        key_codes_mid_list = []
        for hg in range(num_groups_k):
            h0, h1 = hg * key_hpg, (hg + 1) * key_hpg
            key_g = key_states[:, h0:h1]
            key_codes_high = self.encode_tier_subset(
                key_g, self.k_high[hg][layer_idx], self.high_groups, target_dtype=torch.uint16
            )
            key_codes_low = self.encode_tier_subset(
                key_g, self.k_low[hg][layer_idx], self.low_groups, target_dtype=torch.uint8
            )
            key_codes_highlow = (
                (key_codes_high.to(torch.int32) << 6) | (key_codes_low.to(torch.int32) & 0x3F)
            ).to(torch.uint16)
            key_codes_highlow_list.append(key_codes_highlow)
            if self.mid_groups:
                key_codes_mid_list.append(
                    self.encode_tier_subset(
                        key_g,
                        self.k_mid[hg][layer_idx],
                        self.mid_groups,
                        target_dtype=torch.uint8,
                    )
                )

        value_codes_list = []
        for hg in range(num_groups_v):
            h0, h1 = hg * val_hpg, (hg + 1) * val_hpg
            value_codes_list.append(
                pq_encode(
                    value_states[:, h0:h1],
                    self.v_all[hg][layer_idx],
                    target_dtype=self.dtype,
                )
            )

        mid = (
            torch.cat(key_codes_mid_list, dim=1)
            if key_codes_mid_list
            else torch.zeros(B, H, Tk, 0, device=key_states.device, dtype=torch.uint8)
        )
        return (
            torch.cat(key_codes_highlow_list, dim=1),
            mid,
            torch.cat(value_codes_list, dim=1),
        )

    def _flush_residual(self, layer_idx):
        r = int(self.residualed_tokens[layer_idx])
        if r <= 0:
            return
        key_chunk = self.key_residual_cache[layer_idx][:, :, :r, :]
        value_chunk = self.value_residual_cache[layer_idx][:, :, :r, :]
        hl, mid, val = self._encode_kv_chunk(key_chunk, value_chunk, layer_idx)
        self.append_codes(layer_idx, hl, mid, val)
        self.residualed_tokens[layer_idx] = 0

    def _dense_codebooks_for_group(self, layer_idx, group_k: int, group_v: int):
        device = self.device
        dtype = torch.float16
        dsub = self.d // self.M
        k_low = densify_centroids(
            self.k_low[group_k][layer_idx],
            self.low_groups,
            M=self.M,
            n_centroids=C6,
            dsub=dsub,
            device=device,
            dtype=dtype,
        )
        k_mid = densify_centroids(
            self.k_mid[group_k][layer_idx],
            self.mid_groups,
            M=self.M,
            n_centroids=C8,
            dsub=dsub,
            device=device,
            dtype=dtype,
        )
        k_high = densify_centroids(
            self.k_high[group_k][layer_idx],
            self.high_groups,
            M=self.M,
            n_centroids=C10,
            dsub=dsub,
            device=device,
            dtype=dtype,
        )
        v = self.v_all[group_v][layer_idx].to(device=device, dtype=dtype).contiguous()
        if v.dim() != 3 or v.size(0) != self.M:
            raise ValueError(
                f"value codebook must be dense [M,K,dsub], got {tuple(v.shape)}"
            )
        return k_low, k_mid, k_high, v

    def decoding_mixed(
        self,
        query_states,
        key_states,
        value_states,
        layer_idx,
    ):
        """
        Token-by-token fused decoding with low/mid/high codebooks.

        Prefill must have already filled sparse packed caches via quantize().
        New tokens stay in a short FP16 residual window, then are flushed.
        """
        if self.registry is None:
            raise RuntimeError("Kernel registry is disabled; construct MeltKVCache(enable_kernel=True).")
        if self.M != 32:
            raise NotImplementedError(
                "Fused low/mid/high kernel channel map is specialized for M=32 (2-bit). "
                "Use dequant+SDPA for M=16/1-bit, or rebuild Kernel.cuh for M=16 groups."
            )
        if self.key_cache_highlow[layer_idx] is None:
            raise RuntimeError("Prefill codes missing; call quantize() before decoding_mixed().")

        r = int(self.residualed_tokens[layer_idx])
        n = key_states.size(2)
        if r + n > self.max_residual_length:
            self._flush_residual(layer_idx)
            r = 0

        self.key_residual_cache[layer_idx][:, :, r : r + n, :] = key_states
        self.value_residual_cache[layer_idx][:, :, r : r + n, :] = value_states
        self.residualed_tokens[layer_idx] = r + n
        self.seen_tokens[layer_idx] = int(self.seen_tokens[layer_idx]) + n

        quantized_len = int(self.seen_tokens[layer_idx]) - int(self.residualed_tokens[layer_idx])
        r_tok = int(self.residualed_tokens[layer_idx])

        dense_hl, dense_mid = densify_key_codes(
            self.key_cache_highlow[layer_idx],
            self.key_cache_mid[layer_idx],
            self.high_groups,
            self.mid_groups,
            self.low_groups,
            self.M,
        )
        value_codes = self.value_cache[layer_idx].to(torch.uint8).contiguous()

        num_q_heads = query_states.size(1)
        num_kv_heads = key_states.size(1)
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        rep = num_q_heads // num_kv_heads
        key_hpg = self.key_heads_per_group
        val_hpg = self.val_heads_per_group

        outs = []
        for qh in range(num_q_heads):
            kvh = qh // rep
            group_k = kvh // key_hpg
            group_v = kvh // val_hpg
            k6, k8, k10, v = self._dense_codebooks_for_group(layer_idx, group_k, group_v)
            kernel = self.registry.get_multi(quantized_len=max(quantized_len, 1), nh=1, bs=1)
            outs.append(
                kernel(
                    query_states[:, qh : qh + 1].contiguous(),
                    dense_hl[:, kvh : kvh + 1].contiguous(),
                    dense_mid[:, kvh : kvh + 1].contiguous(),
                    value_codes[:, kvh : kvh + 1].contiguous(),
                    k6,
                    k8,
                    k10,
                    v,
                    self.key_residual_cache[layer_idx][:, kvh : kvh + 1].contiguous(),
                    self.value_residual_cache[layer_idx][:, kvh : kvh + 1].contiguous(),
                    r_tok,
                )
            )
        return torch.cat(outs, dim=1)

    def decoding_mixed_nomid(self, query_states, key_states, value_states, layer_idx):
        """
        Two-tier decoding path (6bit + 10bit) without profiling or traffic logging.
        Matches the private DynamicPQCache.decoding_mixed_nomid call pattern.
        """
        if self.registry is None or self.decode_mode != "nomid":
            raise RuntimeError("decoding_mixed_nomid requires decode_mode='nomid'")
        if self.key_cache_highlow[layer_idx] is None:
            raise RuntimeError("Prefill codes missing; call quantize() before decoding.")
        if self.mid_groups:
            raise RuntimeError("nomid decode expects mid_groups=[]")

        r = int(self.residualed_tokens[layer_idx])
        n = key_states.size(2)

        if r + n > self.max_residual_length:
            self._flush_residual(layer_idx)
            r = 0

        self.key_residual_cache[layer_idx][:, :, r : r + n, :] = key_states
        self.value_residual_cache[layer_idx][:, :, r : r + n, :] = value_states

        self.residualed_tokens[layer_idx] = r + n
        self.seen_tokens[layer_idx] = int(self.seen_tokens[layer_idx]) + n

        quantized_len = int(self.seen_tokens[layer_idx]) - int(self.residualed_tokens[layer_idx])
        kernel = self.registry.get_kernel_multi_nomid(
            l=max(quantized_len, 1),
            layer_idx=layer_idx,
            nh=query_states.size(1),
        )

        return kernel(
            query_states,
            self.key_cache_highlow[layer_idx].to(torch.uint16),
            self.value_cache[layer_idx].to(torch.uint8),
            self.k_low,
            self.k_high,
            self.v_all,
            self.key_residual_cache[layer_idx],
            self.value_residual_cache[layer_idx],
            self.residualed_tokens[layer_idx],
        )

    def dequantize_cached(self, query_states, key_states, value_states, layer_idx):
        key_codes_highlow = self.key_cache_highlow[layer_idx]
        key_codes_mid = self.key_cache_mid[layer_idx]
        value_codes = self.value_cache[layer_idx]
        if key_codes_highlow is None:
            return key_states, value_states

        B, H, Tk, _ = key_codes_highlow.shape
        key_hpg = self.key_heads_per_group
        val_hpg = self.val_heads_per_group
        num_groups_k = H // key_hpg
        num_groups_v = H // val_hpg

        key_codes_high = (key_codes_highlow.to(torch.int32) >> 6) & 0x3FF
        key_codes_low = key_codes_highlow.to(torch.int32) & 0x3F

        key_decoded_groups = []
        for hg in range(num_groups_k):
            h0, h1 = hg * key_hpg, (hg + 1) * key_hpg
            dec_high = self.decode_tier_subset(
                key_codes_high[:, h0:h1],
                self.k_high[hg][layer_idx],
                self.high_groups,
                out_dtype=torch.float16,
                M_total=self.M,
            )
            if self.mid_groups and key_codes_mid is not None and key_codes_mid.numel() > 0:
                dec_mid = self.decode_tier_subset(
                    key_codes_mid[:, h0:h1],
                    self.k_mid[hg][layer_idx],
                    self.mid_groups,
                    out_dtype=torch.float16,
                    M_total=self.M,
                )
            else:
                dec_mid = torch.zeros_like(dec_high)
            dec_low = self.decode_tier_subset(
                key_codes_low[:, h0:h1],
                self.k_low[hg][layer_idx],
                self.low_groups,
                out_dtype=torch.float16,
                M_total=self.M,
            )
            key_decoded_groups.append(dec_high + dec_mid + dec_low)
        key_out = torch.cat(key_decoded_groups, dim=1)

        value_decoded_groups = []
        for hg in range(num_groups_v):
            h0, h1 = hg * val_hpg, (hg + 1) * val_hpg
            value_decoded_groups.append(
                pq_decode(value_codes[:, h0:h1], self.v_all[hg][layer_idx]).to(torch.float16)
            )
        value_out = torch.cat(value_decoded_groups, dim=1)
        return key_out, value_out

    def prefill_prerope(
        self,
        query_states,
        key_states,
        value_states,
        layer_idx,
        *,
        cos,
        sin,
        distort_recent: bool = False,
        topk: int = 1,
    ):
        """
        Private-style pre-RoPE LongBench prefill:
          1) PQ-encode keys/values before RoPE (first `topk` tokens stay FP16)
          2) Reconstruct, apply RoPE, store in dequantized cache for decode
          3) Prefill attention uses full-precision RoPE'd K/V (not distorted)
        """
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

        B, H, Tk, D = key_states.shape
        assert D % self.M == 0

        if topk == 0:
            key_fp16 = key_states.new_zeros((B, H, 0, D))
            value_fp16 = value_states.new_zeros((B, H, 0, D))
            key_quant, value_quant = key_states, value_states
        else:
            key_fp16 = key_states[:, :, :topk, :]
            value_fp16 = value_states[:, :, :topk, :]
            key_quant = key_states[:, :, topk:, :]
            value_quant = value_states[:, :, topk:, :]

        key_hpg = self.key_heads_per_group
        val_hpg = self.val_heads_per_group
        decoded_key = torch.empty_like(key_states)
        decoded_value = torch.empty_like(value_states)
        hl_list, mid_list, v_list = [], [], []

        for hg in range(H // key_hpg):
            h0, h1 = hg * key_hpg, (hg + 1) * key_hpg
            key_g = key_quant[:, h0:h1]
            codes_high = self.encode_tier_subset(
                key_g, self.k_high[hg][layer_idx], self.high_groups, target_dtype=torch.uint16
            )
            codes_low = self.encode_tier_subset(
                key_g, self.k_low[hg][layer_idx], self.low_groups, target_dtype=torch.uint8
            )
            if self.mid_groups:
                codes_mid = self.encode_tier_subset(
                    key_g, self.k_mid[hg][layer_idx], self.mid_groups, target_dtype=torch.uint8
                )
                dec_mid = self.decode_tier_subset(
                    codes_mid, self.k_mid[hg][layer_idx], self.mid_groups,
                    out_dtype=key_g.dtype, M_total=self.M, D_total=D,
                )
                mid_list.append(codes_mid)
            else:
                dec_mid = 0
            dec_high = self.decode_tier_subset(
                codes_high, self.k_high[hg][layer_idx], self.high_groups,
                out_dtype=key_g.dtype, M_total=self.M, D_total=D,
            )
            dec_low = self.decode_tier_subset(
                codes_low, self.k_low[hg][layer_idx], self.low_groups,
                out_dtype=key_g.dtype, M_total=self.M, D_total=D,
            )
            key_dec = dec_high + dec_mid + dec_low
            decoded_key[:, h0:h1, :topk, :] = key_fp16[:, h0:h1]
            decoded_key[:, h0:h1, topk:, :] = key_dec
            hl_list.append(
                ((codes_high.to(torch.int32) << 6) | (codes_low.to(torch.int32) & 0x3F)).to(
                    torch.uint16
                )
            )

        for hg in range(H // val_hpg):
            h0, h1 = hg * val_hpg, (hg + 1) * val_hpg
            value_g = value_quant[:, h0:h1]
            v_codes = pq_encode(value_g, self.v_all[hg][layer_idx], target_dtype=self.dtype)
            value_dec = pq_decode(v_codes, self.v_all[hg][layer_idx]).to(value_g.dtype)
            decoded_value[:, h0:h1, :topk, :] = value_fp16[:, h0:h1]
            decoded_value[:, h0:h1, topk:, :] = value_dec
            v_list.append(v_codes)

        mid = (
            torch.cat(mid_list, dim=1)
            if mid_list
            else torch.zeros(B, H, max(Tk - topk, 0), 0, device=key_states.device, dtype=torch.uint8)
        )
        self.store_prefill_codes(
            layer_idx, torch.cat(hl_list, dim=1), mid, torch.cat(v_list, dim=1)
        )

        _, decoded_key_rope = apply_rotary_pos_emb(query_states, decoded_key, cos, sin)
        query_rope, key_rope = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        self.cat_codes_dequantized(
            decoded_key_rope.to(self.scalar_t),
            decoded_value.to(self.scalar_t),
            layer_idx,
        )

        # Prefill attention: full-precision RoPE'd tensors (private path).
        attn_k = key_rope if not distort_recent else decoded_key_rope
        attn_v = value_states if not distort_recent else decoded_value
        nrep = query_rope.size(1) // attn_k.size(1)
        return sdpa(
            query_rope,
            repeat_kv(attn_k.to(query_rope.dtype), nrep),
            repeat_kv(attn_v.to(query_rope.dtype), nrep),
            is_causal=True,
        )

    def decoding_prerope(self, query_states, key_states, value_states, layer_idx):
        """
        Pre-RoPE LongBench decode: query/key already RoPE'd.
        Attend over stored RoPE'd reconstructed KV + FP residual window.
        """
        from transformers.models.llama.modeling_llama import repeat_kv

        r = int(self.residualed_tokens[layer_idx])
        n = key_states.size(2)
        if r + n > self.max_residual_length:
            # Flush residual into dequantized cache as FP (no re-quant at decode).
            k_flush = self.key_residual_cache[layer_idx][:, :, :r, :]
            v_flush = self.value_residual_cache[layer_idx][:, :, :r, :]
            self.cat_codes_dequantized(k_flush, v_flush, layer_idx)
            # cat_codes_dequantized resets residualed_tokens and updates seen.
            r = 0

        self.key_residual_cache[layer_idx][:, :, r : r + n, :] = key_states
        self.value_residual_cache[layer_idx][:, :, r : r + n, :] = value_states
        self.residualed_tokens[layer_idx] = r + n
        self.seen_tokens[layer_idx] = int(self.seen_tokens[layer_idx]) + n

        decoded_keys = self.key_cache_dequantized[layer_idx]
        decoded_values = self.value_cache_dequantized[layer_idx]
        if decoded_keys is None or decoded_keys.size(2) == 0:
            raise RuntimeError("prefill_prerope must run before decoding_prerope")

        bs, nh, _, d = query_states.shape
        nrep = nh // decoded_keys.size(1)
        decoded_keys = repeat_kv(decoded_keys, nrep)
        decoded_values = repeat_kv(decoded_values, nrep)

        scale = 1.0 / (d ** 0.5)
        eps = 1e-6
        q = query_states.float()
        S = torch.matmul(q, decoded_keys.float().transpose(-1, -2)) * scale
        rlen = int(self.residualed_tokens[layer_idx])
        if rlen > 0:
            k_res = repeat_kv(self.key_residual_cache[layer_idx][:, :, :rlen, :], nrep).float()
            v_res = repeat_kv(self.value_residual_cache[layer_idx][:, :, :rlen, :], nrep).float()
            S = torch.cat([S, torch.matmul(q, k_res.transpose(-1, -2)) * scale], dim=-1)
            V = torch.cat([decoded_values.float(), v_res], dim=2)
        else:
            V = decoded_values.float()

        rowmax = S.max(dim=-1, keepdim=True).values
        S_exp = torch.exp(S - rowmax)
        out = torch.matmul(S_exp, V) / (S_exp.sum(dim=-1, keepdim=True) + eps)
        return out.to(query_states.dtype)

    def quantize(
        self,
        query_states,
        key_states,
        value_states,
        layer_idx,
        distort_recent: bool = True,
        tau=None,
    ):
        B, H, Tk, D = key_states.shape
        assert D % self.M == 0, f"D({D}) must be multiple of M({self.M})"
        device = key_states.device

        # Keep first token in FP16 for PPL fidelity; fused decode/LongBench uses topk=0
        # so packed cache length matches sequence length for prepare_inputs_for_generation.
        topk = 0 if self.enable_kernel else 1
        key_fp16 = key_states[:, :, :topk, :]
        value_fp16 = value_states[:, :, :topk, :]
        key_quant = key_states[:, :, topk:, :]
        value_quant = value_states[:, :, topk:, :]

        key_hpg = self.key_heads_per_group
        val_hpg = self.val_heads_per_group
        num_groups_k = H // key_hpg
        num_groups_v = H // val_hpg

        key_codes_highlow_list = []
        key_codes_mid_list = []
        for hg in range(num_groups_k):
            h0, h1 = hg * key_hpg, (hg + 1) * key_hpg
            key_g = key_quant[:, h0:h1]
            key_codes_high = self.encode_tier_subset(
                key_g, self.k_high[hg][layer_idx], self.high_groups, target_dtype=torch.uint16
            )
            key_codes_low = self.encode_tier_subset(
                key_g, self.k_low[hg][layer_idx], self.low_groups, target_dtype=torch.uint8
            )
            key_codes_highlow = (
                (key_codes_high.to(torch.int32) << 6) | (key_codes_low.to(torch.int32) & 0x3F)
            ).to(torch.uint16)
            key_codes_highlow_list.append(key_codes_highlow)
            if self.mid_groups:
                key_codes_mid_list.append(
                    self.encode_tier_subset(
                        key_g,
                        self.k_mid[hg][layer_idx],
                        self.mid_groups,
                        target_dtype=torch.uint8,
                    )
                )

        value_codes_list = []
        for hg in range(num_groups_v):
            h0, h1 = hg * val_hpg, (hg + 1) * val_hpg
            value_codes_list.append(
                pq_encode(value_quant[:, h0:h1], self.v_all[hg][layer_idx], target_dtype=self.dtype)
            )

        mid = (
            torch.cat(key_codes_mid_list, dim=1)
            if key_codes_mid_list
            else torch.zeros(B, H, max(Tk - topk, 0), 0, device=device, dtype=torch.uint8)
        )
        self.store_prefill_codes(
            layer_idx,
            torch.cat(key_codes_highlow_list, dim=1),
            mid,
            torch.cat(value_codes_list, dim=1),
        )

        if not distort_recent:
            key_out = torch.empty_like(key_states)
            value_out = torch.empty_like(value_states)
            key_out[:, :, :topk] = key_fp16
            key_out[:, :, topk:] = key_quant
            value_out[:, :, :topk] = value_fp16
            value_out[:, :, topk:] = value_quant
            return key_out, value_out

        key_quant_dec, value_quant_dec = self.dequantize_cached(
            query_states, key_quant, value_quant, layer_idx
        )
        if key_quant_dec.dim() == 3:
            key_quant_dec = key_quant_dec.unsqueeze(0)
        if value_quant_dec.dim() == 3:
            value_quant_dec = value_quant_dec.unsqueeze(0)

        key_out = torch.empty_like(key_states)
        value_out = torch.empty_like(value_states)
        key_out[:, :, :topk] = key_fp16
        key_out[:, :, topk:] = key_quant_dec[:, :, : Tk - topk]
        value_out[:, :, :topk] = value_fp16
        value_out[:, :, topk:] = value_quant_dec[:, :, : Tk - topk]
        return key_out, value_out


def pq_encode(X, C, target_dtype=torch.uint8):
    bs, num_heads, n, d = X.shape
    if C.dim() == 3:
        M, c, d_m = C.shape
        C = C.unsqueeze(0).unsqueeze(0).expand(bs, num_heads, -1, -1, -1)
    else:
        bs, num_heads, M, c, d_m = C.shape

    d_m = d // M
    X = X.reshape(bs, num_heads, n, M, d_m)
    X = X.permute(0, 1, 3, 2, 4).reshape(bs * num_heads * M, n, d_m).contiguous().float()
    C = C.reshape(bs * num_heads * M, -1, d_m).contiguous().float()

    x_i = LazyTensor(X[:, :, None, :])
    c_j = LazyTensor(C[:, None, :, :])
    indices = ((x_i - c_j) ** 2).sum(-1).argmin(dim=2)
    return indices.view(bs, num_heads, M, n).permute(0, 1, 3, 2).contiguous().to(target_dtype)


def pq_decode(codes, C):
    bs, num_heads, n, M = codes.shape
    if C.dim() == 3:
        M, c, d_m = C.shape
        C = C.unsqueeze(0).unsqueeze(0).expand(bs, num_heads, -1, -1, -1)
    else:
        bs, num_heads, M, c, d_m = C.shape

    codes = codes.to(torch.long, non_blocking=True).unsqueeze(-1).expand(-1, -1, -1, -1, d_m)
    C_expanded = C.unsqueeze(2).expand(-1, -1, n, -1, -1, -1)
    decoded = torch.gather(C_expanded, 4, codes.unsqueeze(-2)).squeeze(4)
    return decoded.reshape(bs, num_heads, n, M * d_m)


def nbits_to_dtype(nbits):
    if nbits <= 8:
        return torch.uint8
    if nbits <= 16:
        return torch.uint16
    if nbits <= 32:
        return torch.uint32
    if nbits <= 64:
        return torch.uint64
    raise ValueError("nbits must be <= 64")
