from transformers.models.llama.modeling_llama import (
    LlamaForCausalLM,
    LlamaSdpaAttention,
    apply_rotary_pos_emb,
    logger,
    repeat_kv,
)

from .common import build_model_hooks

model_hooks = build_model_hooks(
    attention_cls=LlamaSdpaAttention,
    causal_lm_cls=LlamaForCausalLM,
    apply_rotary_pos_emb=apply_rotary_pos_emb,
    repeat_kv=repeat_kv,
    logger=logger,
)
