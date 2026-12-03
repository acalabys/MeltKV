"""Minimal LongBench runner for MeltKV (baseline / pre-RoPE / fused decode)."""

from __future__ import annotations

import difflib
import re
import string
from collections import Counter

import datasets
import torch
from tqdm import tqdm

from ..timer import tprint


def _normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def qa_f1_score(prediction, ground_truth, **kwargs):
    pred = _normalize_answer(prediction).split()
    gold = _normalize_answer(ground_truth).split()
    common = Counter(pred) & Counter(gold)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred) if pred else 0.0
    recall = num_same / len(gold) if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def classification_score(prediction, ground_truth, **kwargs):
    """LongBench TREC / LSHT classification metric."""
    em_match_list = []
    all_classes = kwargs.get("all_classes") or []
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in list(em_match_list):
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    if em_match_list:
        if ground_truth in em_match_list:
            return 1.0 / len(em_match_list)
        return 0.0
    best_match = None
    highest_similarity = 0.0
    for string in all_classes:
        similarity = difflib.SequenceMatcher(None, string, prediction).ratio()
        if similarity > highest_similarity:
            highest_similarity = similarity
            best_match = string
    return float(best_match == ground_truth)


DATASET2PROMPT = {
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer "
        "and do not output any other words. The following are some examples.\n\n"
        "{context}\n\n{input}"
    ),
    "trec": (
        "Please determine the type of the question below. Here are some examples "
        "of questions.\n\n{context}\n{input}"
    ),
    "multi_news": (
        "You are given several news passages. Write a one-page summary of all news. "
        "\n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:"
    ),
}

DATASET2MAXLEN = {
    "triviaqa": 32,
    "trec": 64,
    "multi_news": 512,
}

DATASET2METRIC = {
    "triviaqa": qa_f1_score,
    "trec": classification_score,
    "multi_news": qa_f1_score,
}

LONGBENCH_DATASETS = sorted(DATASET2PROMPT.keys())


def run_longbench(
    model,
    tokenizer,
    *,
    dataset,
    datasets_root,
    device="cuda",
    split="test",
    cache_clear_func=None,
    prefill_length=8192,
    max_new_tokens=None,
    num_samples=None,
    **kwargs,
):
    if dataset not in DATASET2PROMPT:
        raise ValueError(
            f"LongBench dataset '{dataset}' not in this minimal runner. "
            f"Supported: {LONGBENCH_DATASETS}"
        )

    dataset_path = datasets_root / dataset
    data = datasets.load_from_disk(str(dataset_path))[split]
    prompt_format = DATASET2PROMPT[dataset]
    max_new = int(max_new_tokens or DATASET2MAXLEN[dataset])
    metric = DATASET2METRIC[dataset]
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    model.eval()
    scores = []
    n_total = len(data) if num_samples is None or int(num_samples) <= 0 else int(num_samples)
    tprint(
        f"LongBench {dataset}: samples={n_total}, "
        f"prefill_length={prefill_length}, max_new_tokens={max_new}"
    )

    for i, json_obj in enumerate(tqdm(data)):
        if num_samples is not None and int(num_samples) > 0 and i >= int(num_samples):
            break
        if cache_clear_func is not None:
            cache_clear_func()

        prompt = prompt_format.format(**json_obj)
        tokenized = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if prefill_length is not None and len(tokenized) > prefill_length:
            half = int(prefill_length / 2)
            prompt = tokenizer.decode(tokenized[:half], skip_special_tokens=True) + tokenizer.decode(
                tokenized[-half:], skip_special_tokens=True
            )

        inputs = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                max_new_tokens=max_new,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=pad_token_id,
            )[0]
        pred = tokenizer.decode(
            output[inputs.input_ids.shape[-1] :], skip_special_tokens=True
        )
        # LongBench official postprocess for few-shot classification/QA sets.
        if dataset in ("trec", "triviaqa", "samsum", "lsht"):
            pred = pred.lstrip("\n").split("\n")[0]

        # TREC uses `answers` list + `all_classes`.
        answers = json_obj.get("answers", [json_obj.get("answer", "")])
        if isinstance(answers, str):
            answers = [answers]
        metric_kwargs = {}
        if "all_classes" in json_obj:
            metric_kwargs["all_classes"] = json_obj["all_classes"]
        score = (
            max(metric(pred, a, **metric_kwargs) for a in answers) if answers else 0.0
        )
        scores.append(score)
        if i < 5 or (i + 1) % 20 == 0:
            tprint(f"[{i}] score={score:.4f} pred={pred[:80]!r}")

    mean = sum(scores) / max(len(scores), 1)
    tprint(f"LongBench {dataset} mean score={mean:.4f} over {len(scores)} samples")
    return mean
