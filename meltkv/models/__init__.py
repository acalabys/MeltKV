import importlib

from .hooks import ModelHooks

_REGISTRY = {}

# HF config.model_type → local module name
_MODEL_MODULES = {
    "llama": "llama",
    "qwen2": "qwen2",
    "mistral": "mistral",
    "granite": "granite",
}


def get_model_hooks(model_type: str) -> ModelHooks:
    if model_type in _REGISTRY:
        return _REGISTRY[model_type]
    mod_name = _MODEL_MODULES.get(model_type)
    if mod_name is None:
        supported = ", ".join(sorted(_MODEL_MODULES))
        raise ImportError(
            f"MeltKV public release supports [{supported}] (got '{model_type}')."
        )
    module = importlib.import_module(f".{mod_name}", package=__package__)
    hooks = getattr(module, "model_hooks")
    _REGISTRY[model_type] = hooks
    return hooks
