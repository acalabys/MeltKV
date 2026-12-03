PPL_DATASETS = [
    "wikitext-2-raw-v1",
    "wikitext-103-v1",
    "ptb_text_only",
    "wikitext-103-raw-v1",
]

from .longbench import LONGBENCH_DATASETS


def get_evaluator(dataset: str):
    if dataset in PPL_DATASETS:
        from .perplexity import run_perplexity
        return run_perplexity
    if dataset in LONGBENCH_DATASETS:
        from .longbench import run_longbench
        return run_longbench
    raise ValueError(
        f"Unknown dataset '{dataset}'. "
        f"Supported PPL: {PPL_DATASETS}. "
        f"Supported LongBench: {LONGBENCH_DATASETS}."
    )
