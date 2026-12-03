from transformers.models.granite.modeling_granite import (
    GraniteAttention,
    GraniteForCausalLM,
    apply_rotary_pos_emb,
    logger,
    repeat_kv,
)

try:
    from transformers.models.granite.modeling_granite import GraniteSdpaAttention
except (ImportError, AttributeError):  # pragma: no cover
    GraniteSdpaAttention = None

from .common import build_model_hooks

_attention_cls = GraniteSdpaAttention if GraniteSdpaAttention is not None else GraniteAttention

model_hooks = build_model_hooks(
    attention_cls=_attention_cls,
    causal_lm_cls=GraniteForCausalLM,
    apply_rotary_pos_emb=apply_rotary_pos_emb,
    repeat_kv=repeat_kv,
    logger=logger,
)
