from transformers.models.mistral.modeling_mistral import (
    MistralForCausalLM,
    MistralSdpaAttention,
    apply_rotary_pos_emb,
    logger,
    repeat_kv,
)

from .common import build_model_hooks

model_hooks = build_model_hooks(
    attention_cls=MistralSdpaAttention,
    causal_lm_cls=MistralForCausalLM,
    apply_rotary_pos_emb=apply_rotary_pos_emb,
    repeat_kv=repeat_kv,
    logger=logger,
)
