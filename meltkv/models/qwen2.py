from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM,
    Qwen2SdpaAttention,
    apply_rotary_pos_emb,
    logger,
    repeat_kv,
)

from .common import build_model_hooks

model_hooks = build_model_hooks(
    attention_cls=Qwen2SdpaAttention,
    causal_lm_cls=Qwen2ForCausalLM,
    apply_rotary_pos_emb=apply_rotary_pos_emb,
    repeat_kv=repeat_kv,
    logger=logger,
)
