"""Shared MeltKV attention injection for LLaMA-like HF models."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from ..cache import MeltKVCache
from ..config import MeltKVConfig
from ..inject import ContextList, MethodInjector
from .hooks import ModelHooks


def _project_qkv(attn, hidden_states: torch.Tensor):
    bsz, q_len, _ = hidden_states.size()
    query_states = attn.q_proj(hidden_states)
    key_states = attn.k_proj(hidden_states)
    value_states = attn.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
    key_states = key_states.view(
        bsz, q_len, attn.num_key_value_heads, attn.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        bsz, q_len, attn.num_key_value_heads, attn.head_dim
    ).transpose(1, 2)
    return query_states, key_states, value_states, bsz, q_len


def build_model_hooks(
    *,
    attention_cls,
    causal_lm_cls,
    apply_rotary_pos_emb: Callable,
    repeat_kv: Callable,
    logger=None,
) -> ModelHooks:
    """Build baseline/eval injectors for a transformers attention class family."""

    # Capture before MethodInjector replaces the class attribute.
    _orig_attention_forward = attention_cls.forward

    def _apply_rope(attn, query_states, key_states, value_states, position_ids, position_embeddings):
        if position_embeddings is None:
            cos, sin = attn.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        return query_states, key_states, cos, sin

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        use_cache=True,
        **kwargs,
    ):
        past_length = 0
        max_cache_length = None
        if MeltKVCache.has_instance():
            cache = MeltKVCache()
            past_length = int(cache.seen_tokens[0])
            cache_length = past_length

            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]

            if (
                max_cache_length is not None
                and attention_mask is not None
                and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if MeltKVCache.has_instance():
                position_ids = position_ids[:, -input_ids.shape[1] :]

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids.contiguous()}

        input_length = (
            position_ids.shape[-1] if position_ids is not None else input_ids.shape[-1]
        )
        if cache_position is None:
            cache_position = torch.arange(
                past_length, past_length + input_length, device=input_ids.device
            )
        elif use_cache:
            cache_position = cache_position[-input_length:]

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    def baseline_attention_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            return _orig_attention_forward(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        query_states, key_states, value_states, bsz, q_len = _project_qkv(self, hidden_states)
        query_states, key_states, cos, sin = _apply_rope(
            self, query_states, key_states, value_states, position_ids, position_embeddings
        )

        if past_key_value is not None:
            key_states, value_states = past_key_value.update(
                key_states,
                value_states,
                self.layer_idx,
                {"sin": sin, "cos": cos, "cache_position": cache_position},
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            if query_states.device.type == "cuda":
                query_states = query_states.contiguous()
                key_states = key_states.contiguous()
                value_states = value_states.contiguous()

        attn_output = sdpa(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=causal_mask is None and q_len > 1,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_output), None, past_key_value

    def meltkv_attention_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            if logger is not None:
                logger.warning_once(
                    "output_attentions=True is not supported with MeltKV; falling back."
                )
            return _orig_attention_forward(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        query_states, key_states, value_states, bsz, q_len = _project_qkv(self, hidden_states)
        assert MeltKVCache.has_instance(), "MeltKVCache must be created before evaluation."
        cache = MeltKVCache()
        cfg = MeltKVConfig()
        distort_recent = bool(getattr(cfg, "distort_recent", True))
        decode_mode = str(getattr(cfg, "decode_mode", "off"))
        quant_rope = str(getattr(cfg, "quant_rope", "pre"))

        if decode_mode in ("multi", "nomid"):
            query_states, key_states, _, _ = _apply_rope(
                self, query_states, key_states, value_states, position_ids, position_embeddings
            )
            if q_len == 1:
                if decode_mode == "nomid":
                    attn_out = cache.decoding_mixed_nomid(
                        query_states, key_states, value_states, layer_idx=self.layer_idx
                    )
                else:
                    attn_out = cache.decoding_mixed(
                        query_states, key_states, value_states, layer_idx=self.layer_idx
                    )
            else:
                key_states, value_states = cache.quantize(
                    query_states,
                    key_states,
                    value_states,
                    layer_idx=self.layer_idx,
                    distort_recent=distort_recent,
                )
                nrep = query_states.size(1) // key_states.size(1)
                key_states = repeat_kv(key_states, nrep)
                value_states = repeat_kv(value_states, nrep)
                attn_out = sdpa(query_states, key_states, value_states, is_causal=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
            return self.o_proj(attn_out), None, past_key_value

        if quant_rope == "pre":
            if position_embeddings is None:
                cos, sin = self.rotary_emb(value_states, position_ids)
            else:
                cos, sin = position_embeddings
            if q_len > 1:
                attn_out = cache.prefill_prerope(
                    query_states,
                    key_states,
                    value_states,
                    layer_idx=self.layer_idx,
                    cos=cos,
                    sin=sin,
                    distort_recent=False,
                    topk=1,
                )
            else:
                query_states, key_states = apply_rotary_pos_emb(
                    query_states, key_states, cos, sin
                )
                attn_out = cache.decoding_prerope(
                    query_states, key_states, value_states, layer_idx=self.layer_idx
                )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
            return self.o_proj(attn_out), None, past_key_value

        if q_len == 1:
            raise RuntimeError(
                "Token-by-token decoding requires --decode-mode multi|nomid "
                "or --quant-rope pre."
            )

        key_states, value_states = cache.quantize(
            query_states,
            key_states,
            value_states,
            layer_idx=self.layer_idx,
            distort_recent=distort_recent,
        )
        query_states, key_states, _, _ = _apply_rope(
            self, query_states, key_states, value_states, position_ids, position_embeddings
        )
        nrep = query_states.size(1) // key_states.size(1)
        key_states = repeat_kv(key_states, nrep)
        value_states = repeat_kv(value_states, nrep)
        attn_out = sdpa(query_states, key_states, value_states, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(attn_out), None, past_key_value

    return ModelHooks(
        init_context=ContextList([]),
        baseline_context=ContextList(
            [MethodInjector(attention_cls, "forward", baseline_attention_forward)]
        ),
        evaluation_context=ContextList(
            [
                MethodInjector(
                    causal_lm_cls, "prepare_inputs_for_generation", prepare_inputs_for_generation
                ),
                MethodInjector(attention_cls, "forward", meltkv_attention_forward),
            ]
        ),
    )
