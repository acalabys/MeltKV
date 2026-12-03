# MeltKV

**MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs**

Accepted to appear in ICCAD 2026.

> Built upon [MILLION](https://github.com/ZongwuWang/MILLION) (DAC'25).

**Language:** C++/CUDA (fused kernels) + Python

## Overview

Long-context LLMs make KV caches dominate memory and latency. Existing vector quantization (VQ) methods compress KV caches to sub-4-bit levels, but often overlook memory alignment and decoding speed.

**MeltKV** is a memory–latency co-optimized KV cache quantization framework. It adaptively assigns bit-widths to grouped key channels and packs indices into standard data types (`uint8` / `uint16`), removing redundant bits. Head-wise codebook sharing further reduces codebook size while preserving accuracy.

At comparable perplexity, MeltKV achieves **48.1% lower memory** and **52.9% lower latency** than state-of-the-art VQ methods, while supporting compression down to **1 bit**.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="MeltKV overview">
</p>

## Layout × bit matrix

Two orthogonal knobs:

- **`--layout`**: key-tier geometry
  - `mid` — **low + mid + high** (6 / 8 / 10)
  - `nomid` — **low + high** only (6 / 10)
- **`--bit-setting`**: compression density → subspace count `M`
  - `1bit` → `M=16`
  - `2bit` → `M=32`

| `--layout` | `--bit-setting` | Key tiers | M | Codebook | Default fused decode |
|------------|-----------------|-----------|---|----------|----------------------|
| `mid` | `2bit` | low+mid+high | 32 | `llama3_2bit.pt` | `multi` |
| `mid` | `1bit` | low+mid+high | 16 | `llama3_1bit.pt` | `off` (no multi M=16 `.so`) |
| `nomid` | `2bit` | low+high | 32 | `llama3_nomid.pt` | `nomid` |
| `nomid` | `1bit` | low+high | 16 | `llama3_nomid_1bit.pt` | `nomid` |

- Default PPL / LongBench accuracy path: `--decode-mode off` (dequant + SDPA, usually `--quant-rope pre`).
- Fused GPU kernels: `--decode-mode multi|nomid|auto` (skip FP16 KV materialization).
- Legacy: `--bit-setting nomid` ≡ `--layout nomid --bit-setting 2bit`.

## Results

WikiText-2 perplexity on **LLaMA-3-8B** (context length 8192):

| Method | PPL ↓ |
|--------|------:|
| Baseline | 5.54 |
| MeltKV 2-bit | 6.09 |
| MeltKV 1-bit | 9.89 |

## Setup

```bash
conda create -n meltkv python=3.12
conda activate meltkv
pip install -r requirements.txt
```

Set the HuggingFace LLaMA path in `configs/llama-3.1-8b.json` (`folder`), or pass `--model-path`. Place evaluation datasets under `datasets/`.

### Codebooks

Shipped under `codebooks/`:

| File | Layout × bit |
|------|--------------|
| `llama3_2bit.pt` | mid × 2bit |
| `llama3_1bit.pt` | mid × 1bit |
| `llama3_nomid.pt` | nomid × 2bit |
| `llama3_nomid_1bit.pt` | nomid × 1bit |

> Codebook training follows Coupled Quantization (CQ) [Zhang et al., 2024].

### CUDA kernels (optional)

| Mode | Binding | Tiers | M |
|------|---------|-------|---|
| `multi` | `kernels/bindings*.so` | 6+8+10 | 32 only |
| `nomid` | `kernels/nomid/bindings*.so` | 6+10 | 16 and 32 |

```bash
cd kernels && python setup.py install
cd kernels/nomid && python setup.py install
```

## Usage

LongBench runs (`-d trec`, `triviaqa`, …) accept `--num-samples N`: evaluate the first `N` samples. Use `N <= 0` (e.g. `--num-samples -1`) for the full split.

```bash
# Baseline (FP16)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 --half -p baseline

# mid × 2bit (low+mid+high, M=32)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  --layout mid --bit-setting 2bit --half -p evaluation

# mid × 1bit (low+mid+high, M=16)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  --layout mid --bit-setting 1bit --half -p evaluation

# nomid × 2bit (low+high, M=32)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  --layout nomid --bit-setting 2bit --half -p evaluation

# nomid × 1bit (low+high, M=16)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  --layout nomid --bit-setting 1bit --half -p evaluation

# Fused multi (mid × 2bit only); --num-samples 4 = first 4 LongBench samples
python evaluate.py -f llama-3.1-8b.json -d trec \
  --layout mid --bit-setting 2bit --decode-mode multi --half \
  -p evaluation --prefill-length 8192 --num-samples 4

# Fused nomid (1bit and 2bit)
python evaluate.py -f llama-3.1-8b.json -d trec \
  --layout nomid --bit-setting 2bit --decode-mode nomid --half \
  -p evaluation --prefill-length 8192 --num-samples 4

# Full LongBench split
# ... same flags ... --num-samples -1
```

## Citation

```bibtex
@inproceedings{MeltKV26,
  title={MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs},
  author={Jiyun Han, Seongjoon Cho and Seungkyu Choi},
  booktitle={ICCAD},
  year={2026}
}
```

```bibtex
@inproceedings{wang2025million,
  title={MILLION: Mastering Long-Context LLM Inference Via Outlier-Immunized KV Product Quantization},
  author={Wang, Zongwu and Xu, Peng and Liu, Fangxin and Hu, Yiwei and Sun, Qingxiao and Li, Gezi and Li, Cheng and Wang, Xuan and Jiang, Li and Guan, Haibin},
  booktitle={DAC},
  year={2025}
}
```

## License

GPL-3.0 (see `LICENSE`), following MILLION.
