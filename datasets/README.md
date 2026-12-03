# Datasets

Place evaluation data under this directory (or pass `--datasets-root`).

Expected layout:

```text
datasets/
  wikitext-2-raw-v1/   # HuggingFace `load_from_disk` or compatible dump
  trec/                # LongBench TREC
  triviaqa/            # LongBench TriviaQA
```

These folders are gitignored; only this README is tracked.
